//! Isolated, droppable `IMIJSET\x02` -> `IMIJSET\x03` container rewriter.
//!
//! `Reader` only opens `IMIJSET\x03` archives and fails closed on retired v1/v2
//! footers. All v2 parsing lives exclusively in this module so v2 migration
//! support stays decoupled from the core reader/writer and can be removed cleanly.

use crate::wire::{
    Bounds, CicpBounds, Cursor, FilenameBounds, MAGIC_V3, MAX_PAGE, NONE, Node, PACKED_PAGE, SLOT,
    TOMBSTONE_LEAF_KIND, TRAILER_V3, add, bad, children, entries, hash_err,
};
use crate::{SetError, SetResult, Snapshot, Writer, check_stop};
use how_far::{Stop, Unstoppable};
use imij::planes::ReadAt;
use imij::{Digest, HashAlgorithm, HashProvider};
use std::io::{self, ErrorKind, Write};
use std::sync::Arc;

const MAGIC_V2: &[u8; 8] = b"IMIJSET\x02";
const FOOTER_V2: usize = 136;
const MAX_V2_SEGMENTS: usize = 1024;
const COPY_CHUNK: usize = 64 * 1024;

fn source_error(error: imij::Error) -> io::Error {
    io::Error::other(format!("v2 archive source read failed: {error}"))
}

fn slot_matches_v2(slot: &[u8], digest: Digest) -> bool {
    let width = digest.algorithm().width().min(SLOT);
    slot.len() == SLOT
        && slot[width..].iter().all(|&byte| byte == 0)
        && digest.matches_prefix(&slot[..width])
}

struct V2Segment {
    end: u64,
    previous: u64,
    root_offset: u64,
    root_len: u64,
    root_slot: [u8; SLOT],
    entries: u64,
    level: u8,
    generation: u64,
    algo: HashAlgorithm,
}

impl V2Segment {
    fn before(&self) -> u64 {
        self.end - FOOTER_V2 as u64
    }

    fn parse(bytes: &[u8], at: u64, provider: Option<&dyn HashProvider>) -> io::Result<Self> {
        if bytes.len() != FOOTER_V2 || !bytes.starts_with(MAGIC_V2) {
            return Err(bad("v2 archive footer magic/version"));
        }
        let mut c = Cursor(&bytes[8..]);
        let end = c.fixed()?;
        let previous = c.fixed()?;
        let root_offset = c.fixed()?;
        let root_len = c.fixed()?;
        let root_slot: [u8; SLOT] = c.take(SLOT)?.try_into().unwrap();
        let entries = c.fixed()?;
        let level = c.fixed()?;
        let generation = c.fixed()?;
        let id = c.take(8)?;
        let Some(algo) = HashAlgorithm::from_wire(id[0]) else {
            return Err(io::Error::new(
                ErrorKind::Unsupported,
                format!(
                    "v2 archive digest algorithm ID {} is not supported by this build",
                    id[0]
                ),
            ));
        };
        if id[1..] != [0; 7] {
            return Err(bad("v2 archive footer reserved bytes"));
        }
        let width = algo.width().min(SLOT);
        if root_slot[width..].iter().any(|&b| b != 0) {
            return Err(bad("v2 archive footer root digest padding"));
        }
        let footer_slot = c.take(SLOT)?;
        c.end()?;

        let computed = algo
            .try_digest(&bytes[..FOOTER_V2 - SLOT], provider)
            .map_err(hash_err)?;
        let checked = slot_matches_v2(footer_slot, computed);
        if end != add(at, FOOTER_V2 as u64)?
            || level > 15
            || generation == 0
            || (generation == 1) != (previous == NONE)
            || (previous != NONE && (previous >= at || previous < FOOTER_V2 as u64))
            || root_len < 4
            || root_len > MAX_PAGE as u64
            || add(root_offset, root_len)? > at
            || !checked
        {
            return Err(bad("v2 archive footer bounds/checksum"));
        }
        Ok(Self {
            end,
            previous,
            root_offset,
            root_len,
            root_slot,
            entries,
            level: level as u8,
            generation,
            algo,
        })
    }
}

enum V2PageHash {
    RootSlot([u8; SLOT]),
    ChildFull(Digest),
}

struct V2Node {
    offset: u64,
    len: u64,
    hash: V2PageHash,
    max: Option<u64>,
    bounds: Option<Bounds>,
    cicp_bounds: Option<CicpBounds>,
    filename_bounds: Option<FilenameBounds>,
}

impl From<Node> for V2Node {
    fn from(node: Node) -> Self {
        Self {
            offset: node.offset,
            len: node.len,
            hash: V2PageHash::ChildFull(node.hash),
            max: node.max,
            bounds: node.bounds,
            cicp_bounds: node.cicp_bounds,
            filename_bounds: node.filename_bounds,
        }
    }
}

fn read_v2_chain<S: ReadAt>(
    source: &mut S,
    provider: Option<&dyn HashProvider>,
    stop: &dyn Stop,
) -> SetResult<Vec<V2Segment>> {
    check_stop(stop)?;
    let len = crate::trace_io(|| source.len().map_err(source_error))?;
    if len >= TRAILER_V3 as u64 {
        let mut trailer = [0u8; TRAILER_V3];
        crate::trace_io(|| {
            source
                .read_exact_at(len - TRAILER_V3 as u64, &mut trailer)
                .map_err(source_error)
        })?;
        if &trailer[..8] == MAGIC_V3 {
            return Err(whereat::at!(SetError::Io(io::Error::new(
                ErrorKind::InvalidInput,
                "archive is already v3 (IMIJSET\\x03)",
            ))));
        }
    }
    if len < FOOTER_V2 as u64 {
        return Err(whereat::at!(SetError::Io(bad(
            "v2 archive has no committed footer"
        ))));
    }

    let mut segments: Vec<V2Segment> = Vec::new();
    let mut current_end = len;
    loop {
        check_stop(stop)?;
        if segments.len() >= MAX_V2_SEGMENTS {
            return Err(whereat::at!(SetError::Io(bad(
                "v2 archive exceeds rewrite segment limit"
            ))));
        }
        let at = current_end - FOOTER_V2 as u64;
        let mut footer = [0u8; FOOTER_V2];
        crate::trace_io(|| source.read_exact_at(at, &mut footer).map_err(source_error))?;
        let segment = crate::trace_io(|| V2Segment::parse(&footer, at, provider))?;
        if let Some(newer) = segments.last()
            && (segment.end != newer.previous
                || segment.generation.checked_add(1) != Some(newer.generation))
        {
            return Err(whereat::at!(SetError::Io(bad(
                "v2 archive generation chain"
            ))));
        }
        let prev = segment.previous;
        segments
            .try_reserve(1)
            .map_err(|_| whereat::at!(SetError::Io(io::Error::other("allocation failed"))))?;
        segments.push(segment);
        if prev == NONE {
            break;
        }
        current_end = prev;
    }
    if segments.last().is_none_or(|first| first.generation != 1) {
        return Err(whereat::at!(SetError::Io(bad(
            "first v2 archive generation must be one"
        ))));
    }
    segments.reverse();
    Ok(segments)
}

fn read_and_validate_v2_page<S: ReadAt>(
    source: &mut S,
    unpacker: &mut imij::byte_pack::MinlzUnpacker,
    segment: &V2Segment,
    node: &V2Node,
    level: u8,
    provider: Option<&dyn HashProvider>,
) -> io::Result<V2Page> {
    if node.len < 4 || node.len > MAX_PAGE as u64 || add(node.offset, node.len)? > segment.before()
    {
        return Err(bad("v2 index page bounds"));
    }
    let len = node.len as usize;
    let mut raw = Vec::new();
    raw.try_reserve_exact(len).map_err(io::Error::other)?;
    raw.resize(len, 0);
    source
        .read_exact_at(node.offset, &mut raw)
        .map_err(source_error)?;

    let computed = segment.algo.try_digest(&raw, provider).map_err(hash_err)?;
    let hash_ok = match &node.hash {
        V2PageHash::RootSlot(slot) => slot_matches_v2(slot, computed),
        V2PageHash::ChildFull(expected) => *expected == computed,
    };
    if !hash_ok {
        return Err(bad("v2 index page checksum mismatch"));
    }

    let expanded;
    let decoded = if raw[0] == PACKED_PAGE {
        expanded = unpacker
            .unpack(&raw[1..], MAX_PAGE)
            .map_err(|error| io::Error::new(ErrorKind::InvalidData, error))?;
        &expanded[..]
    } else {
        &raw[..]
    };
    if decoded.is_empty() || decoded[0] == TOMBSTONE_LEAF_KIND {
        return Err(bad("v2 index page kind invalid"));
    }

    let (actual_max, bounds, cicp_bounds, filename_bounds, page) = if level == 0 {
        let rows = entries(decoded, node.offset, segment.algo)?;
        (
            rows.last().map(|e| e.key),
            Bounds::from_entries(&rows),
            CicpBounds::from_entries(&rows),
            FilenameBounds::from_entries(&rows),
            V2Page::Leaf(rows),
        )
    } else {
        let kids = children(decoded, level, node.offset, segment.algo)?;
        (
            kids.last().and_then(|n| n.max),
            Bounds::from_nodes(&kids),
            CicpBounds::from_nodes(&kids),
            FilenameBounds::from_nodes(&kids),
            V2Page::Branch(kids),
        )
    };

    if node.max.is_some() && node.max != actual_max {
        return Err(bad("v2 index child maximum differs from contents"));
    }
    if node.bounds.is_some() && node.bounds != bounds {
        return Err(bad("v2 index child dimension bounds differ from contents"));
    }
    if node.cicp_bounds.is_some() && node.cicp_bounds != cicp_bounds {
        return Err(bad("v2 index child CICP bounds differ from contents"));
    }
    if node.filename_bounds.is_some() && node.filename_bounds != filename_bounds {
        return Err(bad("v2 index child filename bounds differ from contents"));
    }
    Ok(page)
}

enum V2Page {
    Leaf(Vec<crate::Entry>),
    Branch(Vec<Node>),
}

fn rewrite_v2_segment<S: ReadAt, W: Write>(
    source: &mut S,
    segment: &V2Segment,
    writer: &mut Writer<W>,
    unpacker: &mut imij::byte_pack::MinlzUnpacker,
    provider: Option<&dyn HashProvider>,
    stop: &dyn Stop,
) -> SetResult<()> {
    let root = V2Node {
        offset: segment.root_offset,
        len: segment.root_len,
        hash: V2PageHash::RootSlot(segment.root_slot),
        max: None,
        bounds: None,
        cicp_bounds: None,
        filename_bounds: None,
    };
    let mut stack = vec![(root, segment.level)];
    let mut last_key: Option<u64> = None;
    let mut prior_end: u64 = 0;
    let mut seen: u64 = 0;
    let mut buf = [0u8; COPY_CHUNK];

    while let Some((node, level)) = stack.pop() {
        check_stop(stop)?;
        let page = crate::trace_io(|| {
            read_and_validate_v2_page(source, unpacker, segment, &node, level, provider)
        })?;
        match page {
            V2Page::Branch(kids) => {
                for child in kids.into_iter().rev() {
                    stack.push((V2Node::from(child), level - 1));
                }
            }
            V2Page::Leaf(rows) => {
                for entry in rows {
                    check_stop(stop)?;
                    crate::trace_io(|| {
                        if last_key.is_some_and(|k| k >= entry.key) {
                            return Err(bad("v2 segment key order"));
                        }
                        if entry.offset < prior_end {
                            return Err(bad("v2 segment blob order/overlap"));
                        }
                        let end = add(entry.offset, entry.length)?;
                        if end > segment.before() {
                            return Err(bad("v2 entry outside segment"));
                        }
                        prior_end = end;
                        last_key = Some(entry.key);
                        seen = add(seen, 1)?;
                        if seen > segment.entries {
                            return Err(bad("v2 segment entry count"));
                        }
                        Ok(())
                    })?;

                    let mut cancelled = false;
                    let blob_res = writer.insert_blob_stream(
                        entry.key(),
                        entry.head_size(),
                        &entry.fields,
                        |out| {
                            let mut pos = 0u64;
                            while pos < entry.length {
                                if stop.check().is_err() {
                                    cancelled = true;
                                    return Err(io::Error::new(
                                        ErrorKind::Interrupted,
                                        "cancelled",
                                    ));
                                }
                                let n = (entry.length - pos).min(buf.len() as u64) as usize;
                                let off = add(entry.offset, pos)?;
                                source
                                    .read_exact_at(off, &mut buf[..n])
                                    .map_err(source_error)?;
                                out.write_all(&buf[..n])?;
                                pos += n as u64;
                            }
                            Ok(())
                        },
                    );
                    if cancelled {
                        return Err(whereat::at!(SetError::Cancelled));
                    }
                    let written = blob_res?;
                    if written.length != entry.length || written.checksum != entry.checksum {
                        return Err(whereat::at!(SetError::Io(bad(
                            "v2 entry checksum mismatch"
                        ))));
                    }
                }
            }
        }
    }

    if seen != segment.entries {
        return Err(whereat::at!(SetError::Io(bad("v2 segment entry count"))));
    }
    Ok(())
}

/// Rewrite a legacy `IMIJSET\x02` archive into a hash-chained `IMIJSET\x03` archive.
///
/// Validates every v2 footer, every v2 index page (including kind-8 packed pages),
/// and every blob digest while streaming blobs unchanged into `sink`. Preserves
/// every generation, key, `head_size`, [`crate::Summary`], [`crate::EntryMetadata`],
/// and per-generation [`HashAlgorithm`] (so sequence-index and attachment bindings
/// remain valid). Uses bounded memory (one leaf, tree depth, and a 64 KiB copy buffer).
///
/// For archives using DI-only digest algorithms (`SHA-256`, `SHA-384`, `SHA-512`)
/// or cooperative cancellation, use [`rewrite_v2_to_v3_with_stop`].
///
/// **Crash/error safety:** an error or cancellation after generation 1 may leave
/// partial or earlier-generation output in `sink`. Stage into a temporary file
/// and atomically rename into place only after `Ok` is returned.
pub fn rewrite_v2_to_v3<S: ReadAt, W: Write>(source: S, sink: W) -> SetResult<(W, Snapshot)> {
    rewrite_v2_to_v3_with_stop(source, sink, None, &Unstoppable)
}

/// Like [`rewrite_v2_to_v3`], supplying an optional external [`HashProvider`]
/// and cooperative [`Stop`] cancellation token (checked per generation, page,
/// entry, and 64 KiB blob chunk).
pub fn rewrite_v2_to_v3_with_stop<S: ReadAt, W: Write>(
    mut source: S,
    mut sink: W,
    provider: Option<Arc<dyn HashProvider>>,
    stop: &dyn Stop,
) -> SetResult<(W, Snapshot)> {
    let segments = read_v2_chain(&mut source, provider.as_deref(), stop)?;
    let mut unpacker = imij::byte_pack::MinlzUnpacker::new();
    let mut committed: Option<Snapshot> = None;

    for segment in &segments {
        check_stop(stop)?;
        let writer = match &committed {
            None => Writer::new(sink),
            Some(previous) => Writer::append(sink, previous, previous.end())?,
        };
        let mut writer = writer.with_hash_algorithm(segment.algo)?;
        if let Some(p) = provider.clone() {
            writer = writer.with_hash_provider(p)?;
        }
        rewrite_v2_segment(
            &mut source,
            segment,
            &mut writer,
            &mut unpacker,
            provider.as_deref(),
            stop,
        )?;
        let (out, snap) = writer.finish()?;
        sink = out;
        committed = Some(snap);
    }

    let final_snap = crate::trace_io(|| committed.ok_or_else(|| bad("empty v2 generation chain")))?;
    Ok((sink, final_snap))
}
