//! Fixed-schedule attribution for the experimental lossless groups.

use super::*;

/// Alternate encodings of one frozen native schedule.
#[derive(Clone, Copy)]
pub enum LosslessLzProbeArm {
    Huffman,
    Ans,
    Zstd1,
    Zstd15,
    LinearZstd15,
}

impl LosslessLzProbeArm {
    fn coder(self) -> Coder {
        match self {
            Self::Huffman => Coder::Native { ans: false },
            Self::Ans => Coder::Native { ans: true },
            Self::Zstd1 => Coder::Zstd { level: 1 },
            Self::Zstd15 | Self::LinearZstd15 => Coder::Zstd { level: 15 },
        }
    }
}

struct Schedule {
    head: Vec<u8>,
    symbols: Vec<Symbol>,
    extra: Vec<u8>,
    tables: usize,
}

impl Schedule {
    fn encode(&self, coder: Coder) -> Result<Vec<u8>, Error> {
        let mut head = self.head.clone();
        head[2] = (head[2] & 3) | coder.tag();
        let hist = entropy::counts(&self.symbols, self.tables);
        entropy_candidate(&head, &self.symbols, &self.extra, &hist, coder)
    }

    fn linear(&self, width: usize) -> Result<Self, Error> {
        let local = offsets(width);
        let mut reader = BitReader::new(&self.extra);
        let mut writer = BitWriter::new();
        let mut symbols = self.symbols.clone();
        for index in 0..symbols.len() {
            let kind = symbols[index];
            if kind.table.is_multiple_of(TABLES_PER_GROUP) && kind.value == MATCH {
                let len = suffix(symbols[index + 1].value, &mut reader)?;
                let encoded = suffix(symbols[index + 2].value, &mut reader)?;
                let distance = if encoded < LOCAL {
                    local[encoded]
                } else {
                    encoded - LOCAL + 1
                };
                let (_, length_bits, length_count) = prefix(len);
                let (token, distance_bits, distance_count) = prefix(distance - 1);
                symbols[index + 2].value = token;
                writer.put(length_bits, length_count);
                writer.put(distance_bits, distance_count);
            }
        }
        entropy::finish_bits(&mut reader, self.extra.len())?;
        let mut head = self.head.clone();
        head[2] = LzDistance::Linear as u8;
        Ok(Self {
            head,
            symbols,
            extra: writer.finish(),
            tables: self.tables,
        })
    }
}

fn freeze_variant(
    pixels: &[u32],
    width: usize,
    options: LzOptions,
    palette: &[u32],
    color: Color,
) -> Result<(Schedule, usize), Error> {
    let huff = Coder::Native { ans: false };
    let GroupPlan {
        head,
        map,
        channels,
        tables,
    } = group_plan(pixels, width, palette, options, color, huff);
    let search = Search::new(pixels, width, options.distance);
    let (symbols, extra) = schedule(
        pixels,
        width,
        head[1],
        channels,
        &map,
        &search,
        &Prices::initial(channels == 1),
    );
    let hist = entropy::counts(&symbols, tables);
    let len = entropy_candidate(&head, &symbols, &extra, &hist, huff)?.len();
    let prices = Prices::learned(&hist, channels);
    let (learned, learned_extra) =
        schedule(pixels, width, head[1], channels, &map, &search, &prices);
    let hist = entropy::counts(&learned, tables);
    let learned_len = entropy_candidate(&head, &learned, &learned_extra, &hist, huff)?.len();
    let (symbols, extra, len) = if learned_len < len {
        (learned, learned_extra, learned_len)
    } else {
        (symbols, extra, len)
    };
    Ok((
        Schedule {
            head,
            symbols,
            extra,
            tables,
        },
        len,
    ))
}

struct ProbeGroup {
    rows: usize,
    spatial: Schedule,
    linear: Schedule,
    encoded: [Vec<u8>; 5],
}

/// Encoded group payloads and their shared symbol schedules. Byte totals
/// exclude outer V4 container framing.
pub struct LosslessLzProbe {
    width: usize,
    height: usize,
    groups: Vec<ProbeGroup>,
}

/// Reusable working storage for the probe's serial group stages.
#[derive(Default)]
pub struct LosslessLzProbeScratch {
    decode: Scratch,
    symbols: Vec<u8>,
}

impl LosslessLzProbe {
    /// Select the schedule once with the native Huffman size criterion, then
    /// encode that exact schedule with each coder.
    pub fn freeze(image: ImageRef<'_>, rows: usize, options: LzOptions) -> Result<Self, Error> {
        let (width, height) = (image.info.width as usize, image.info.height as usize);
        let rows = rows.min(height);
        execution_cost(width as u128, rows as u128, 3, true)?;
        if options.distance != LzDistance::TwoDimensional
            || image.info.channels != Channels::Rgb
            || image.info.sample != SampleType::U8
            || image
                .info
                .checked_stride_len(image.stride)
                .is_none_or(|n| n > image.pixels.len())
        {
            return Err(Error::InvalidInput("fixed lossless LZ schedule"));
        }
        let mut groups = Vec::new();
        for start in (0..height).step_by(rows) {
            let rows = rows.min(height - start);
            let pixels: Vec<u32> = (start..start + rows)
                .flat_map(|y| {
                    image.pixels[y * image.stride..][..width * 3]
                        .as_chunks::<3>()
                        .0
                })
                .copied()
                .map(pack)
                .collect();
            let model = color_model(&pixels, options);
            let transformed: Vec<u32> = pixels.iter().map(|&pixel| model.forward(pixel)).collect();
            let (mut spatial, bytes) = freeze_variant(&transformed, width, options, &[], model)?;
            if options.palette
                && let Some((palette, indices)) = make_palette(&pixels)
            {
                let (candidate, size) =
                    freeze_variant(&indices, width, options, &palette, Color::default())?;
                if size < bytes {
                    spatial = candidate;
                }
            }
            let linear = spatial.linear(width)?;
            let encoded = [
                spatial.encode(Coder::Native { ans: false })?,
                spatial.encode(Coder::Native { ans: true })?,
                spatial.encode(Coder::Zstd { level: 1 })?,
                spatial.encode(Coder::Zstd { level: 15 })?,
                linear.encode(Coder::Zstd { level: 15 })?,
            ];
            groups.push(ProbeGroup {
                rows,
                spatial,
                linear,
                encoded,
            });
        }
        Ok(Self {
            width,
            height,
            groups,
        })
    }

    /// Total payload bytes and XXH3-128 over the length-prefixed groups.
    pub fn identity(&self, arm: LosslessLzProbeArm) -> (usize, u128) {
        let mut hash = zenhash::Xxh3::new();
        let mut bytes = 0;
        for group in &self.groups {
            let encoded = &group.encoded[arm as usize];
            hash.update(&(encoded.len() as u64).to_le_bytes());
            hash.update(encoded);
            bytes += encoded.len();
        }
        (bytes, hash.digest128())
    }

    /// Read the real group header and entropy stream in the expected table
    /// order. The optional oracle compares every recovered symbol.
    pub fn recover(
        &self,
        arm: LosslessLzProbeArm,
        scratch: &mut LosslessLzProbeScratch,
        verify: bool,
    ) -> Result<(), Error> {
        for group in &self.groups {
            let raw = &group.encoded[arm as usize];
            let zstd = arm.coder().tag() == ZSTD;
            let mut parsed =
                Group::new(self.width, group.rows, raw, zstd, &mut scratch.decode.zstd)?;
            let schedule = if matches!(arm, LosslessLzProbeArm::LinearZstd15) {
                &group.linear
            } else {
                &group.spatial
            };
            scratch.symbols.clear();
            for symbol in &schedule.symbols {
                scratch.symbols.push(parsed.coder.read(symbol.table)?);
            }
            parsed.coder.finish()?;
            if verify
                && !scratch
                    .symbols
                    .iter()
                    .copied()
                    .eq(schedule.symbols.iter().map(|s| s.value))
            {
                return Err(Error::Corrupt("fixed LZ symbols disagree"));
            }
            core::hint::black_box(&scratch.symbols);
        }
        Ok(())
    }

    /// Reconstruct packed RGB8 with the real pixel decoder. Replay bypasses
    /// the entropy reader using the same symbol sequence.
    pub fn reconstruct(
        &self,
        arm: LosslessLzProbeArm,
        replay: bool,
        scratch: &mut LosslessLzProbeScratch,
        output: &mut [u8],
    ) -> Result<(), Error> {
        let stride = self.width * 3;
        if output.len() != self.height * stride {
            return Err(Error::InvalidInput("LZ probe RGB extent"));
        }
        let mut offset = 0;
        for group in &self.groups {
            let raw = &group.encoded[arm as usize];
            let zstd = arm.coder().tag() == ZSTD;
            let parsed = if replay {
                let schedule = if matches!(arm, LosslessLzProbeArm::LinearZstd15) {
                    &group.linear
                } else {
                    &group.spatial
                };
                Group::new_with_reader(self.width, group.rows, raw, zstd, |reader, _, _| {
                    reader.bytes(reader.remaining())?;
                    Ok(Reader::Replay(schedule.symbols.iter()))
                })?
            } else {
                Group::new(self.width, group.rows, raw, zstd, &mut scratch.decode.zstd)?
            };
            parsed.reconstruct(
                &mut output[offset..][..group.rows * stride],
                stride,
                &mut scratch.decode.history,
                || Ok(()),
            )?;
            offset += group.rows * stride;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frozen_coders_and_distances_reconstruct_the_same_pixels() {
        let info = crate::ImageInfo::new(53, 27, Channels::Rgb, SampleType::U8);
        let pixels: Vec<u8> = (0..info.height)
            .flat_map(|y| (0..info.width).flat_map(move |x| [(x % 17) as u8, (y % 3) as u8, 5]))
            .collect();
        let options = LzOptions {
            distance: LzDistance::TwoDimensional,
            cache: true,
            palette: true,
            prediction: true,
            subtract_green: true,
            cross_color: true,
            spatial_models: true,
            ans: false,
        };
        let probe = LosslessLzProbe::freeze(ImageRef::packed(&pixels, &info), 14, options).unwrap();
        let mut scratch = LosslessLzProbeScratch::default();
        let mut output = vec![0; pixels.len()];
        for arm in [
            LosslessLzProbeArm::Huffman,
            LosslessLzProbeArm::Ans,
            LosslessLzProbeArm::Zstd1,
            LosslessLzProbeArm::Zstd15,
            LosslessLzProbeArm::LinearZstd15,
        ] {
            probe.recover(arm, &mut scratch, true).unwrap();
            for replay in [false, true] {
                output.fill(255);
                probe
                    .reconstruct(arm, replay, &mut scratch, &mut output)
                    .unwrap();
                assert_eq!(output, pixels);
            }
        }
    }
}
