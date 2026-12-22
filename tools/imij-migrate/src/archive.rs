use crate::{Result, image, require};
use imij::planes::{ReadAt, SeekReader};
use imij_set::{EntryMetadata, Reader, SequenceIndexRef, Summary, Writer};
use legacy_imij::planes::{ReadAt as _, SeekReader as LegacySeekReader};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

const IMI: &[u8; 8] = b"\x89IMI\r\n\x1a\n";
const INDEX: &str = "imij.sequence-index";
const MAX_IMAGE_BYTES: usize = 1 << 30;
type Legacy = legacy_set::Reader<LegacySeekReader<File>>;
type Current = Reader<SeekReader<File>>;

#[derive(Default)]
pub struct Receipt {
    pub entries: u64,
    pub image_blobs: u64,
    pub frames: u64,
    pub pixel_bytes: u64,
    pub opaque: u64,
    pub indexes: u64,
}

struct Binding {
    image: u64,
    length: u64,
    digest: legacy_imij::Digest,
}

struct Stage(PathBuf);

impl Stage {
    fn image(&self, key: u64) -> PathBuf {
        self.0.join(key.to_string())
    }
}

impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn bound_index(meta: &legacy_set::EntryMetadata, image: u64) -> Result<Option<(u64, Binding)>> {
    let (key, length, digest) = if let Some(legacy_set::Value::Bytes(bytes)) =
        meta.attributes.get(INDEX)
        && bytes.len() == 25
        && bytes[0] == 1
    {
        // Original binding: version, sidecar key, length, and LE XXH3-64.
        let key = u64::from_le_bytes(bytes[1..9].try_into()?);
        let length = u64::from_le_bytes(bytes[9..17].try_into()?);
        let digest =
            legacy_imij::Digest::from_bytes(legacy_imij::HashAlgorithm::Xxh3_64, &bytes[17..])
                .ok_or_else(|| io::Error::other("invalid historical sequence index digest"))?;
        (key, length, digest)
    } else if let Some(index) = legacy_set::SequenceIndexRef::from_metadata(meta)? {
        (index.key(), index.encoded_len(), index.checksum())
    } else {
        return Ok(None);
    };
    Ok(Some((
        key,
        Binding {
            image,
            length,
            digest,
        },
    )))
}

fn plan(reader: &mut Legacy) -> Result<BTreeMap<u64, Binding>> {
    use legacy_imij::HashAlgorithm::{Xxh3_64, Xxh3_128};
    require(
        matches!(reader.snapshot().algorithm(), Xxh3_64 | Xxh3_128),
        "expected a historical XXH3 archive",
    )?;
    let mut indexes = BTreeMap::new();
    let mut listing = reader.listing()?;
    while let Some(entry) = listing.next(reader)? {
        require(
            matches!(entry.checksum().algorithm(), Xxh3_64 | Xxh3_128),
            "expected a historical XXH3 entry",
        )?;
        if let Some((key, binding)) = bound_index(entry.metadata(), entry.key())?
            && indexes.insert(key, binding).is_some()
        {
            return Err(whereat::at!(io::Error::other(format!(
                "sidecar {key} has multiple owners"
            )))
            .into());
        }
    }
    Ok(indexes)
}

fn metadata(entry: &legacy_set::Entry) -> Result<EntryMetadata> {
    let mut meta = entry.metadata().clone();
    meta.attributes.remove(INDEX);
    Ok(EntryMetadata::from_bytes(&meta.to_bytes()?)?)
}

fn summary(old: legacy_set::Summary) -> Summary {
    let mut new = Summary::default();
    new.width = old.width;
    new.height = old.height;
    new.channels = old.channels;
    new.sample = old.sample;
    new.coding = old.coding;
    new.features = old.features;
    new.cicp = old.cicp.map(image::cicp);
    new.image_count = old.image_count;
    new
}

fn is_image(reader: &mut Legacy, entry: &legacy_set::Entry) -> Result<bool> {
    if entry.len() < IMI.len() as u64 {
        return Ok(false);
    }
    let mut magic = [0; IMI.len()];
    reader.entry_source(entry)?.read_exact_at(0, &mut magic)?;
    Ok(&magic == IMI)
}

fn convert(
    reader: &mut Legacy,
    entry: &legacy_set::Entry,
    config: &imij::ImiEncoderConfig,
    threads: usize,
) -> Result<Vec<u8>> {
    let bytes = reader.read_entry_bounded(entry, MAX_IMAGE_BYTES)?;
    image::transcode(&bytes, config, threads, 0).map_err(|err| {
        whereat::at!(io::Error::other(format!(
            "encode entry {}: {err}",
            entry.key()
        )))
        .into()
    })
}

pub fn migrate(
    input: &Path,
    output: &Path,
    config: &imij::ImiEncoderConfig,
    threads: usize,
) -> Result<Receipt> {
    let mut old = Legacy::open(LegacySeekReader::new(File::open(input)?))?;
    require(output.symlink_metadata().is_err(), "output already exists")?;
    let directory = output.with_file_name(format!(".imij-migrate-{}", std::process::id()));
    fs::create_dir(&directory)?;
    let stage = Stage(directory);
    let staged_archive = stage.0.join("archive");
    let file = BufWriter::new(File::create(&staged_archive)?);
    let mut writer = Writer::new(file);
    let indexes = plan(&mut old)?;
    let mut rebuilt = BTreeMap::new();

    // Sequence sidecars need the digest and offsets of newly encoded images.
    // Write them in their own segment so arbitrary source key order works.
    for (&key, binding) in &indexes {
        let sidecar = old
            .get(key)?
            .ok_or_else(|| io::Error::other(format!("missing sidecar {key}")))?;
        require(
            sidecar.len() == binding.length && sidecar.checksum() == binding.digest,
            format!("sidecar {key} binding differs"),
        )?;
        require(
            sidecar.metadata().is_empty()
                && sidecar.head_size() == 0
                && summary(sidecar.summary()) == Summary::default(),
            format!("sidecar {key} has independent metadata"),
        )?;
        old.copy_to(&sidecar, &mut io::sink())?;
        let entry = old
            .get(binding.image)?
            .ok_or_else(|| io::Error::other("missing sidecar owner"))?;
        let encoded = convert(&mut old, &entry, config, threads)?;
        let index = writer.insert_sequence_index(key, &encoded, &imij::Limits::default())?;
        fs::write(stage.image(binding.image), encoded)?;
        rebuilt.insert(binding.image, index);
    }
    if !indexes.is_empty() {
        let (file, snapshot) = writer.finish()?;
        writer = Writer::append(file, &snapshot, snapshot.end())?;
    }

    let mut listing = old.listing()?;
    while let Some(entry) = listing.next(&mut old)? {
        let key = entry.key();
        if indexes.contains_key(&key) {
            continue;
        }
        let mut meta = metadata(&entry)?;
        if let Some(index) = rebuilt.get(&key) {
            index.write_metadata(&mut meta)?;
        }
        if is_image(&mut old, &entry)? {
            let encoded = if rebuilt.contains_key(&key) {
                let path = stage.image(key);
                let bytes = fs::read(&path)?;
                fs::remove_file(path)?;
                bytes
            } else {
                convert(&mut old, &entry, config, threads)?
            };
            let header = imij::header(&encoded)?;
            let mut summary = Summary::default();
            summary.width = header.info.width();
            summary.height = header.info.height();
            summary.channels = header.info.channels() as u8;
            summary.sample = header.info.sample() as u8;
            summary.coding = header.coding as u8;
            summary.features = header.features.bits();
            summary.cicp = Some(header.info.cicp());
            summary.image_count = Some(imij::FrameDecoder::new(&encoded)?.frame_count() as u64);
            writer.insert_with_metadata(
                key,
                encoded.len() as u64,
                0,
                summary,
                &meta,
                &mut encoded.as_slice(),
            )?;
        } else {
            require(
                !rebuilt.contains_key(&key),
                format!("sidecar owner {key} is opaque"),
            )?;
            writer.insert_stream_with_metadata(
                key,
                entry.head_size(),
                summary(entry.summary()),
                &meta,
                |mut out| old.copy_to(&entry, &mut out),
            )?;
        }
    }

    let (mut file, _) = writer.finish()?;
    file.flush()?;
    file.get_ref().sync_all()?;
    drop(file);

    let mut new = Current::open(SeekReader::new(File::open(&staged_archive)?))?;
    let receipt = verify_archive(&mut old, &mut new, &indexes, &rebuilt, threads)?;
    fs::hard_link(&staged_archive, output)?;
    let parent = output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    File::open(parent)?.sync_all()?;
    Ok(receipt)
}

fn verify_archive(
    old: &mut Legacy,
    new: &mut Current,
    indexes: &BTreeMap<u64, Binding>,
    rebuilt: &BTreeMap<u64, SequenceIndexRef>,
    threads: usize,
) -> Result<Receipt> {
    let mut receipt = Receipt::default();
    require(
        new.snapshot().footer_len() == 136
            && new.snapshot().algorithm() == imij::HashAlgorithm::Xxh3_128,
        "unexpected output footer or digest algorithm",
    )?;
    let mut before = old.listing()?;
    let mut after = new.listing()?;
    while let Some(entry) = before.next(old)? {
        let key = entry.key();
        let candidate = after
            .next(new)?
            .ok_or_else(|| io::Error::other(format!("missing output key {key}")))?;
        require(candidate.key() == key, format!("archive key {key} changed"))?;
        receipt.entries += 1;
        if indexes.contains_key(&key) {
            new.copy_to(&candidate, &mut io::sink())?;
            receipt.indexes += 1;
            continue;
        }
        let mut new_meta = candidate.metadata().clone();
        let index = SequenceIndexRef::from_metadata(&new_meta)?;
        new_meta.remove(INDEX);
        require(
            metadata(&entry)?.to_bytes()? == new_meta.to_bytes()?,
            format!("entry {key} metadata changed"),
        )?;
        if is_image(old, &entry)? {
            let a = old.read_entry_bounded(&entry, MAX_IMAGE_BYTES)?;
            let b = new.read_entry_bounded(&candidate, MAX_IMAGE_BYTES)?;
            let (frames, bytes) = image::verify(&a, &b, threads).map_err(|err| {
                whereat::at!(io::Error::other(format!("verify entry {key}: {err}")))
            })?;
            receipt.image_blobs += 1;
            receipt.frames += frames;
            receipt.pixel_bytes += bytes;
            require(
                index.as_ref() == rebuilt.get(&key),
                format!("entry {key} index binding changed"),
            )?;
            if let Some(binding) = index {
                let decoder = imij::FrameDecoder::new(&b)?;
                let mut index = binding.open(new, &candidate)?;
                require(
                    index.image_count() == decoder.frame_count() as u64,
                    "sequence index count differs",
                )?;
                for i in 0..decoder.frame_count() {
                    let cached = index.get(i as u64)?;
                    let actual = decoder.frame_seek_info(i)?;
                    require(
                        cached.encoded == actual.encoded
                            && cached.controls == actual.controls
                            && cached.reference_index == actual.reference_index.map(|i| i as u64)
                            && cached.reference_hash == actual.reference_hash,
                        "sequence index record differs",
                    )?;
                }
            }
        } else {
            require(
                candidate.len() == entry.len()
                    && candidate.head_size() == entry.head_size()
                    && candidate.summary() == summary(entry.summary()),
                format!("opaque entry {key} summary changed"),
            )?;
            new.copy_to(&candidate, &mut io::sink())?;
            let mut comparison = Compare {
                right: new.entry_source(&candidate)?,
                position: 0,
            };
            old.copy_to(&entry, &mut comparison)?;
            receipt.opaque += 1;
        }
    }
    require(after.next(new)?.is_none(), "unexpected output entries")?;
    Ok(receipt)
}

struct Compare<S> {
    right: S,
    position: u64,
}

impl<S: ReadAt> Write for Compare<S> {
    fn write(&mut self, left: &[u8]) -> io::Result<usize> {
        let mut buffer = [0; 64 * 1024];
        let n = left.len().min(buffer.len());
        let right = &mut buffer[..n];
        self.right
            .read_exact_at(self.position, right)
            .map_err(io::Error::other)?;
        if left[..n] != *right {
            return Err(io::Error::other("opaque blob bytes changed"));
        }
        self.position += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
