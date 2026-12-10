use super::*;
use alloc::boxed::Box;

pub(crate) const MAX_HEADER_BYTES: usize = 256 * 1024;
pub(crate) const TBL_LEN_M8: usize = 16 << 8;
pub(crate) const TBL_LEN_M9: usize = 16 << 9;

/// Fixed-capacity flat rANS V2 decode table (`16 << log_m` entries).
///
/// One compile-time table length per `log_m` (`4096` for `LOG_M = 8`, `8192`
/// for `LOG_M = 9`) lets SIMD gathers index without bounds checks and without
/// stamping out `3×` duplicate kernels for `nctx ∈ {4, 8, 16}`. Trailing slots
/// beyond `nctx << log_m` are never indexed by validated `ctx_map` entries, so
/// the active L1d cache working set remains `nctx << log_m` entries.
pub(crate) enum DecTableV2 {
    M8(Box<[u32; TBL_LEN_M8]>),
    M9(Box<[u32; TBL_LEN_M9]>),
}

impl DecTableV2 {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[u32] {
        match self {
            Self::M8(t) => t.as_slice(),
            Self::M9(t) => t.as_slice(),
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u32] {
        match self {
            Self::M8(t) => t.as_mut_slice(),
            Self::M9(t) => t.as_mut_slice(),
        }
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline]
    pub(crate) fn as_m8(&self) -> &[u32; TBL_LEN_M8] {
        match self {
            Self::M8(t) => t,
            Self::M9(_) => unreachable!("all models in a RansV2Header share log_m"),
        }
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline]
    pub(crate) fn as_m9(&self) -> &[u32; TBL_LEN_M9] {
        match self {
            Self::M9(t) => t,
            Self::M8(_) => unreachable!("all models in a RansV2Header share log_m"),
        }
    }
}

/// Decoded single-bucket rANS model for one slot.
pub(crate) struct DecModelV2 {
    pub(crate) ctx_map: [u8; RAW_CLASSES],
    /// Flat decode table of length `16 << log_m` (power of two).
    /// Entry: `(freq - 1) | (bias << 10) | (sym << 20) | (nb << 28)`.
    pub(crate) dec: DecTableV2,
    pub(crate) tok: Vec<(u32, u32, bool)>,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub(crate) k_low: u8,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub(crate) vt: u32,
}

impl DecModelV2 {
    fn from_freqs(
        ctx_map: [u8; RAW_CLASSES],
        freqs: &[Vec<u32>],
        log_m: u8,
        k_low: u8,
    ) -> Result<Self, Error> {
        let nctx = freqs.len();
        if !matches!(log_m, 8 | 9) || !matches!(nctx, 4 | 8 | 16) {
            return Err(BAD_RANS_V2);
        }
        let m_total = 1u32 << log_m;
        let tc = token_cfg(k_low);
        let vt = tc.value_tokens() as usize;
        let asz = active_alphabet(tc);
        let mut tok = Vec::with_capacity(asz);
        for s in 0..asz {
            if s < vt {
                let (base, nb) = crate::tokens::hybrid_base(s as u32, tc.k, tc.m);
                tok.push((base, nb, false));
            } else {
                let (base, nb) = crate::tokens::hybrid_base((s - vt) as u32, tc.rk, tc.rm);
                tok.push((base, nb, true));
            }
        }
        let mut dec = match log_m {
            8 => {
                let raw = bytemuck::allocation::try_zeroed_slice_box::<u32>(TBL_LEN_M8)
                    .map_err(|_| Error::TooLarge)?;
                DecTableV2::M8(raw.try_into().ok().ok_or(BAD_RANS_V2)?)
            }
            _ => {
                let raw = bytemuck::allocation::try_zeroed_slice_box::<u32>(TBL_LEN_M9)
                    .map_err(|_| Error::TooLarge)?;
                DecTableV2::M9(raw.try_into().ok().ok_or(BAD_RANS_V2)?)
            }
        };
        let dec_slice = dec.as_mut_slice();
        for (c, f_row) in freqs.iter().enumerate() {
            if f_row.len() != asz {
                return Err(BAD_RANS_V2);
            }
            let mut sum = 0u32;
            for (s, &f) in f_row.iter().enumerate() {
                if f == 0 {
                    continue;
                }
                if sum + f > m_total {
                    return Err(BAD_RANS_V2);
                }
                let nb = tok[s].1.min(15);
                let base_idx = (c << log_m) + sum as usize;
                for bias in 0..f {
                    dec_slice[base_idx + bias as usize] =
                        (f - 1) | (bias << 10) | ((s as u32) << 20) | (nb << 28);
                }
                sum += f;
            }
            if sum != m_total {
                return Err(BAD_RANS_V2);
            }
        }
        for &m in &ctx_map {
            if m as usize >= nctx {
                return Err(BAD_RANS_V2);
            }
        }
        Ok(Self {
            ctx_map,
            dec,
            tok,
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            k_low,
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            vt: vt as u32,
        })
    }
}

/// Immutable file-level rANS V2 model bundle stored in the V4 setup head.
pub(crate) struct RansV2Header {
    pub(crate) buckets: u8,
    /// `models[slot][bucket]`
    pub(crate) models: Vec<Vec<DecModelV2>>,
}

impl RansV2Header {
    /// Bound expanded decode tables, their tokens and one bucket's build scratch.
    ///
    /// Reserved flag codes fail closed so future extensions (`log_m = 10`,
    /// `nctx = 32`, and 16-bit `U16`/`F16` samples) remain wire-extensible.
    pub(crate) fn working_bytes(bytes: &[u8], slots: usize) -> Result<u128, Error> {
        let flags = *bytes.first().ok_or(BAD_RANS_V2)?;
        let log_m = match flags & 3 {
            0 => 8,
            1 => 9,
            _ => return Err(BAD_RANS_V2),
        };
        let contexts = match (flags >> 2) & 3 {
            0 => 4,
            1 => 8,
            2 => 16,
            _ => return Err(BAD_RANS_V2),
        };
        if ((flags >> 4) & 3) == 3 {
            return Err(BAD_RANS_V2);
        }
        let buckets = u128::from((flags >> 6) + 1);
        Ok(Self::model_bytes(log_m, contexts, buckets, slots as u128))
    }

    pub(crate) fn model_bytes(log_m: u8, contexts: u128, buckets: u128, slots: u128) -> u128 {
        let table = (16u128 << log_m) * 4;
        slots * buckets * (table + 2048) + contexts * 1024 + 4096
    }

    pub(crate) fn parse(r: &mut ByteReader<'_>, nch: usize) -> Result<Self, Error> {
        let vf = r.u8()?;
        let log_m = match vf & 3 {
            0 => 8u8,
            1 => 9u8,
            _ => return Err(BAD_RANS_V2),
        };
        let nctx = match (vf >> 2) & 3 {
            0 => 4u8,
            1 => 8u8,
            2 => 16u8,
            _ => return Err(BAD_RANS_V2),
        };
        let k_low = match (vf >> 4) & 3 {
            0 => 3u8,
            1 => 4u8,
            2 => 5u8,
            _ => return Err(BAD_RANS_V2),
        };
        let buckets = ((vf >> 6) & 3) + 1;
        let tc = token_cfg(k_low);
        let asz = active_alphabet(tc);
        let m_total = 1u32 << log_m;

        let mut models = Vec::with_capacity(nch);
        for _ in 0..nch {
            let mut slot_models = Vec::with_capacity(buckets as usize);
            for _ in 0..buckets {
                let raw_map = r.bytes(RAW_CLASSES / 2)?;
                let mut ctx_map = [0u8; RAW_CLASSES];
                for i in 0..(RAW_CLASSES / 2) {
                    let b = raw_map[i];
                    ctx_map[2 * i] = b & 0x0f;
                    ctx_map[2 * i + 1] = b >> 4;
                }
                let mut freqs = Vec::with_capacity(nctx as usize);
                for _ in 0..nctx {
                    let nz = r.u8()? as usize;
                    if nz == 0 || nz > asz {
                        return Err(BAD_RANS_V2);
                    }
                    let mut f_row = vec![0u32; asz];
                    let mut sum = 0u32;
                    let mut prev_sym = None;
                    for _ in 0..nz {
                        let sym = r.u8()? as usize;
                        if sym >= asz || prev_sym.is_some_and(|ps| sym <= ps) {
                            return Err(BAD_RANS_V2);
                        }
                        prev_sym = Some(sym);
                        let f = if nz == 1 {
                            m_total
                        } else {
                            let v = r.varint()?;
                            if v == 0 || v > u64::from(m_total) {
                                return Err(BAD_RANS_V2);
                            }
                            v as u32
                        };
                        f_row[sym] = f;
                        sum = sum.saturating_add(f);
                    }
                    if sum != m_total {
                        return Err(BAD_RANS_V2);
                    }
                    freqs.push(f_row);
                }
                slot_models.push(DecModelV2::from_freqs(ctx_map, &freqs, log_m, k_low)?);
            }
            models.push(slot_models);
        }
        Ok(Self { buckets, models })
    }

    #[cfg(feature = "encode")]
    pub(super) fn encode_from_raw(
        cfg: RansV2Config,
        raw_models: &[Vec<([u8; RAW_CLASSES], Vec<Vec<u32>>)>],
        pulse: &dyn Pulse,
    ) -> Result<Vec<u8>, Error> {
        let log_m_code = match cfg.log_m {
            8 => 0u8,
            9 => 1u8,
            _ => return Err(Error::InvalidInput("bad log_m")),
        };
        let nctx_code = match cfg.nctx {
            4 => 0u8,
            8 => 1u8,
            16 => 2u8,
            _ => return Err(Error::InvalidInput("bad nctx")),
        };
        let k_code = cfg.k_low - 3;
        let vf = log_m_code | (nctx_code << 2) | (k_code << 4) | ((cfg.buckets - 1) << 6);

        let mut payload = Vec::with_capacity(2048);
        payload.push(vf);
        for slot_buckets in raw_models {
            for (ctx_map, freqs) in slot_buckets {
                pulse.check().map_err(|_| Error::Cancelled)?;
                for i in 0..(RAW_CLASSES / 2) {
                    payload.push((ctx_map[2 * i] & 0x0f) | ((ctx_map[2 * i + 1] & 0x0f) << 4));
                }
                for f_row in freqs {
                    let nz: Vec<(usize, u32)> = f_row
                        .iter()
                        .copied()
                        .enumerate()
                        .filter(|&(_, f)| f > 0)
                        .collect();
                    payload.push(nz.len() as u8);
                    for &(sym, f) in &nz {
                        payload.push(sym as u8);
                        if nz.len() > 1 {
                            put_varint(&mut payload, u64::from(f));
                        }
                    }
                }
            }
        }
        let mut framed = Vec::with_capacity(payload.len() + 8);
        put_varint(&mut framed, payload.len() as u64);
        framed.extend_from_slice(&payload);
        Ok(framed)
    }
}
