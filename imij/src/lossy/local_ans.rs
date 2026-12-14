//! Independent ANS models inside an existing indexed AC unit.
//!
//! After any transform/partition map: control = table_byte_len * 2 + compact.
//! A zero table length inherits only the image-wide model. Nonzero tables are
//! unseeded RunLevel tables, followed by the existing lane payload. No previous
//! unit supplies model state. The critical head flag selects this grammar.
use super::*;
use alloc::boxed::Box;

pub(super) const MAX_TABLE_BYTES: usize = 64 * 1024;

pub(super) struct DecodedModel {
    pub tables: Tables,
    pub rans: Option<RansTables>,
    pub huf: Option<(huf::HufTables, huf::Dec, huf::WidRows)>,
}

impl DecodedModel {
    pub(super) fn read(
        bytes: &[u8],
        mode: LossyEntropy,
        bank: Option<&'static crate::seeds::Bank>,
    ) -> Result<Self, Error> {
        if bytes.is_empty() || bytes.len() > MAX_TABLE_BYTES {
            return Err(Error::TooLarge);
        }
        let mut bits = BitReader::new(bytes);
        let model = if mode == LossyEntropy::RunLevel {
            let tables = Tables::read(&mut bits, mode, bank)?;
            let rans = Some(RansTables::new(&tables));
            Self {
                tables,
                rans,
                huf: None,
            }
        } else {
            let ht = huf::HufTables::read(&mut bits, bank)?;
            let dec = ht.dec();
            let rows = huf::WidRows::new(&ht);
            Self {
                tables: Tables::placeholder(mode),
                rans: None,
                huf: Some((ht, dec, rows)),
            }
        };
        let used = bits.bits_read() as usize;
        if used.div_ceil(8) != bytes.len()
            || (!used.is_multiple_of(8) && bytes[used / 8] >> (used % 8) != 0)
        {
            return Err(Error::Corrupt("catalog model padding or trailing bytes"));
        }
        Ok(model)
    }
}

pub(super) struct Unit<'a> {
    pub shared: Option<&'a DecodedModel>,
    pub(super) inline: Option<Box<DecodedModel>>,
    pub body: &'a [u8],
    pub compact: bool,
}
impl Unit<'_> {
    pub fn model(&self) -> Option<&DecodedModel> {
        self.shared.or(self.inline.as_deref())
    }
}

impl<'a> Unit<'a> {
    pub(super) fn words(&self, active: usize) -> Result<(Words<'a>, [u32; NL]), Error> {
        if self.compact {
            let (states, body) = compact::states(self.body, active)?;
            Ok((Words::from_body(body)?, states))
        } else {
            Words::from_bytes(self.body, active)
        }
    }
}

#[cfg(feature = "encode")]
pub(super) fn split(bytes: &[u8]) -> Result<(Option<&[u8]>, bool, &[u8]), Error> {
    let mut r = ByteReader::new(bytes);
    let control = r.varint()?;
    let length = usize::try_from(control >> 1).map_err(|_| Error::TooLarge)?;
    if length > MAX_TABLE_BYTES {
        return Err(Error::TooLarge);
    }
    let tables = r.bytes(length)?;
    let body = r.bytes(r.remaining())?;
    Ok((
        (!tables.is_empty()).then_some(tables),
        control & 1 != 0,
        body,
    ))
}

#[cfg(feature = "encode")]
pub(super) fn validate(cfg: &LossyConfig) -> Result<(), Error> {
    if cfg.model_references && cfg.local_ans_contexts {
        return Err(Error::InvalidInput("two model selection envelopes"));
    }
    if cfg.local_ans_contexts
        && (cfg.entropy != LossyEntropy::RunLevel || cfg.decode_speed.is_some())
    {
        return Err(Error::Unsupported(
            "local ANS contexts require explicit RunLevel coding without automatic tier selection",
        ));
    }
    Ok(())
}

#[cfg(feature = "encode")]
fn frame(tables: &[u8], body: &[u8], packed: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(3 + tables.len() + body.len());
    put_varint(&mut out, (tables.len() as u64) * 2 + u64::from(packed));
    out.extend_from_slice(tables);
    out.extend_from_slice(body);
    out
}

#[cfg(feature = "encode")]
fn min_local_bytes(
    lanes: &[Vec<Sym>; NL],
    active: usize,
    hist: &[Vec<u64>],
    extra_bits: u64,
    total_syms: u64,
    compact_streams: bool,
) -> usize {
    // Provably conservative lower bound on any local unseeded RunLevel payload:
    // 1 B frame varint + >= 6 B minimal table header (2 counts + >= 2 ctx_map
    // runs + >= 2 non-empty weight tables) + minimal state header + minimal
    // 16-bit renorm payload after subtracting the < 16 bits/lane absorbed in
    // final states and <= 0.01 bits/symbol rANS floor slack.
    let active_nonempty = lanes[..active].iter().filter(|l| !l.is_empty()).count();
    let mut shannon_bits = 0.0f64;
    for row in hist {
        let sum: u64 = row.iter().sum();
        if sum > 1 {
            let log_sum = crate::mathx::log2(sum as f64);
            for &c in row {
                if c > 0 {
                    shannon_bits += c as f64 * (log_sum - crate::mathx::log2(c as f64));
                }
            }
        }
    }
    let min_states = if compact_streams {
        1 + active.div_ceil(8)
    } else {
        4 * active
    };
    let absorbed_and_slack = 16.0 * active_nonempty as f64 + 0.01 * total_syms as f64;
    let min_payload =
        ((shannon_bits + extra_bits as f64 - absorbed_and_slack).max(0.0) / 8.0) as usize;
    1 + 6 + min_states + min_payload
}

/// Price every byte of the four legal alternatives. Ties retain the shared
/// model, then raw states. Symbols are those already made for this unit.
#[cfg(feature = "encode")]
pub(super) fn encode(
    lanes: &[Vec<Sym>; NL],
    active: usize,
    cfg: &LossyConfig,
    effort: crate::effort::Effort,
    global: &[u8],
) -> Result<Vec<u8>, Error> {
    let mut best = frame(&[], global, false);
    if cfg.compact_streams {
        let packed = frame(&[], &compact::pack(global, active)?, true);
        if packed.len() < best.len() {
            best = packed;
        }
    }
    let mut hist = vec![vec![0u64; coef::ALPHA]; LossyEntropy::RunLevel.nraw()];
    let mut extra_bits = 0u64;
    let mut total_syms = 0u64;
    for symbol in lanes.iter().flatten() {
        hist[symbol.ctx as usize][symbol.tok as usize] += 1;
        extra_bits += symbol.nb as u64;
        total_syms += 1;
    }
    if total_syms == 0 {
        return Ok(best);
    }
    let min_local = min_local_bytes(
        lanes,
        active,
        &hist,
        extra_bits,
        total_syms,
        cfg.compact_streams,
    );
    if min_local >= best.len() {
        return Ok(best);
    }
    let tables = Tables::build_seeded(
        &hist,
        4,
        cfg.max_ac_tables,
        LossyEntropy::RunLevel,
        effort,
        None,
        table_k_mode(cfg),
    )
    .0;
    let mut bits = BitWriter::new();
    tables.write(&mut bits);
    let tables_bytes = bits.finish();
    if tables_bytes.len() > MAX_TABLE_BYTES {
        return Ok(best);
    }
    let encoder = EncodeTables::new(&tables.freq, &tables.ctx_map);
    let mut body = Vec::new();
    encode_lanes_tables(&encoder, lanes, active, &mut body);
    let local = frame(&tables_bytes, &body, false);
    if local.len() < best.len() {
        best = local;
    }
    if cfg.compact_streams {
        let packed = frame(&tables_bytes, &compact::pack(&body, active)?, true);
        if packed.len() < best.len() {
            best = packed;
        }
    }
    Ok(best)
}
