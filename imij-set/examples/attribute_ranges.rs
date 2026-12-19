//! Model the *best case* for one optional pair of numeric bounds per leaf.
//! Real packed pages, one complete segment. No transport, CPU or timing claims.
use imij::planes::SliceReader;
use imij_set::{BlobMetadata, EntryMetadata, IndexPlacement, Reader, Summary, Value, Writer};
use std::io::{self, Write};

const PAGE: usize = 256;
const COUNT: usize = 64 * PAGE;

#[derive(Default)]
struct Writes {
    bytes: Vec<u8>,
    lengths: Vec<usize>,
}

impl Write for Writes {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.lengths.push(buf.len());
        self.bytes.extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    for varied in [false, true] {
        let archive = || {
            Writer::new(Vec::new())
                .with_index_placement(IndexPlacement::AtCommit)?
                .with_packed_index(true)
        };
        let (mut columns, mut named) = (archive()?, archive()?);
        for i in 0..COUNT {
            let (w, h) = dimensions(i, varied);
            let data = (i as u128).to_le_bytes();
            let fields = BlobMetadata::default().with_dimensions(w, h)?;
            columns.insert_blob(i as u64, &fields, &data)?;
            // Existing attribute-only representation. Mandatory summary slots stay unknown.
            let mut map = EntryMetadata::default();
            map.insert("width".into(), Value::Unsigned(w.into()));
            map.insert("height".into(), Value::Unsigned(h.into()));
            named.insert_with_metadata(
                i as u64,
                16,
                0,
                Summary::default(),
                &map,
                &mut &data[..],
            )?;
        }
        let (a, _) = columns.finish()?;
        let (b, _) = named.finish()?;
        let mut ar = Reader::open(SliceReader::new(&a))?;
        let mut br = Reader::open(SliceReader::new(&b))?;
        let (mut ai, mut bi) = (ar.listing()?, br.listing()?);
        for i in 0..COUNT {
            let (w, h) = dimensions(i, varied);
            let x = ai.next(&mut ar)?.unwrap();
            let y = bi.next(&mut br)?.unwrap();
            assert_eq!(x.key(), y.key());
            assert_eq!(x.fields().dimensions(), Some((w, h)));
            assert_eq!(
                y.fields().attribute("width"),
                Some(&Value::Unsigned(w.into()))
            );
            assert_eq!(
                y.fields().attribute("height"),
                Some(&Value::Unsigned(h.into()))
            );
        }
        println!(
            "varied={varied} columns={} named={}",
            a.len() - 16 * COUNT,
            b.len() - 16 * COUNT
        );
    }
    for stride in [1, 8191, 7919] {
        // Each odd stride permutes all ranks exactly once. The second clusters
        // two distant ranks per page, the third distributes them broadly.
        let mut writer = Writer::new(Writes::default())
            .with_index_placement(IndexPlacement::AtCommit)?
            .with_packed_index(true)?;
        for i in 0..COUNT {
            let rank = (i * stride) % COUNT;
            let score = 100.0 * rank as f64 / COUNT as f64;
            let fields = BlobMetadata::default()
                .with_dimensions(1920, 1080)?
                .with_attribute("metric", Value::Float(score))?;
            writer.insert_blob(i as u64, &fields, &(i as u128).to_le_bytes())?;
        }
        let (out, _) = writer.finish()?;
        let mut reader = Reader::open(SliceReader::new(&out.bytes))?;
        let mut listing = reader.listing()?;
        let mut actual = Vec::new();
        while let Some(entry) = listing.next(&mut reader)? {
            let Some(Value::Float(score)) = entry.fields().attribute("metric") else {
                return Err("missing measurement".into());
            };
            assert_eq!(entry.key(), actual.len() as u64);
            actual.push(*score);
        }
        assert_eq!(actual.len(), COUNT);
        let pages = COUNT / PAGE;
        // Enforce fixture layout: one write per blob, one per leaf, root and footer.
        assert_eq!(out.lengths.len(), COUNT + pages + 2);
        assert!(out.lengths[..COUNT].iter().all(|&len| len == 16));
        let stored = &out.lengths[COUNT..COUNT + pages];
        let index = out.bytes.len() - 16 * COUNT;
        for threshold in [50., 95., 99.] {
            let mut selected = Vec::new();
            let mut skipped = 0;
            let mut visited = 0;
            for (page, chunk) in actual.as_chunks::<PAGE>().0.iter().enumerate() {
                let max = chunk.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                if max < threshold {
                    skipped += stored[page];
                    continue;
                }
                visited += 1;
                selected.extend(
                    chunk
                        .iter()
                        .enumerate()
                        .filter(|(_, v)| **v >= threshold)
                        .map(|(i, _)| page * PAGE + i),
                );
            }
            let expected: Vec<_> = actual
                .iter()
                .enumerate()
                .filter(|(_, v)| **v >= threshold)
                .map(|(i, _)| i)
                .collect();
            assert_eq!(selected, expected);
            println!(
                "stride={stride} cutoff={threshold} hits={} leaves={visited}/{pages} index={index} skipped={skipped} extra_raw={}",
                selected.len(),
                pages * 16
            );
        }
    }
    Ok(())
}

fn dimensions(i: usize, varied: bool) -> (u32, u32) {
    if varied {
        (320 + (i * 149 % 3521) as u32, 240 + (i * 131 % 1921) as u32)
    } else {
        (1920, 1080)
    }
}
