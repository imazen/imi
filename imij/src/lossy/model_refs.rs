//! Typed immutable definitions. Sharing never carries entropy/predictor state.
use super::*;

pub(super) struct WireDefinition<'a> {
    pub role: u64,
    pub coder: u64,
    pub bank: u64,
    pub scope: u64,
    pub bytes: &'a [u8],
}

impl<'a> WireDefinition<'a> {
    pub fn read(r: &mut ByteReader<'a>) -> Result<Self, Error> {
        let role = r.varint()?;
        let coder = r.varint()?;
        let bank = r.varint()?;
        let scope = r.varint()?;
        if role > 1 {
            return Err(Error::Unsupported("model definition role"));
        }
        if (role == 0 && coder != 0) || (role == 1 && coder > 1) {
            return Err(Error::Unsupported("model definition coder"));
        }
        if (bank == 0 && scope != 0) || (bank != 0 && scope != if role == 0 { 2 } else { 1 }) {
            return Err(Error::Corrupt("model definition scope"));
        }
        if bank != 0 && crate::seeds::bank(bank).is_none() {
            return Err(Error::Unsupported("model definition bank"));
        }
        let n = r.var_usize()?;
        let bytes = r.bytes(n)?;
        if bytes.is_empty() {
            return Err(Error::Corrupt("empty model definition"));
        }
        Ok(Self {
            role,
            coder,
            bank,
            scope,
            bytes,
        })
    }

    #[cfg(feature = "encode")]
    pub fn write(&self, out: &mut Vec<u8>) {
        for v in [
            self.role,
            self.coder,
            self.bank,
            self.scope,
            self.bytes.len() as u64,
        ] {
            put_varint(out, v);
        }
        out.extend_from_slice(self.bytes);
    }
}

pub(super) enum Selector<'a> {
    Root,
    Catalog(u64),
    Define(WireDefinition<'a>),
    Earlier(u64),
}

pub(super) fn prefix<'a>(
    r: &mut ByteReader<'a>,
    role: u64,
    mode: LossyEntropy,
) -> Result<Selector<'a>, Error> {
    let selection = match r.varint()? {
        0 => Selector::Root,
        1 => Selector::Catalog(r.varint()?),
        3 => Selector::Define(WireDefinition::read(r)?),
        4 => Selector::Earlier(r.varint()?),
        _ => return Err(Error::Unsupported("model selector")),
    };
    if let Selector::Define(d) = &selection
        && (d.role != role || (role == 1 && d.coder != mode as u64))
    {
        return Err(Error::Corrupt("model definition use"));
    }
    Ok(selection)
}

/// Translate the candidate learner's private bundle at final native assembly.
/// The learner's policies remain encoder choices; they are not decoder syntax.
#[cfg(feature = "encode")]
pub(super) struct Writer<'a> {
    pub root: &'a [u8],
    definitions: Vec<&'a [u8]>,
    introduced: Vec<Option<u64>>,
    mode: LossyEntropy,
    bank: u64,
}

/// Current-unit ANS learning with a root fallback. Emits a persistent
/// `Selector::Define` when unit-local tables plus their definition beat root.
#[cfg(feature = "encode")]
pub(super) fn encode_causal_ans(
    lanes: &[Vec<Sym>; NL],
    active: usize,
    cfg: &LossyConfig,
    effort: crate::effort::Effort,
    global: &[u8],
) -> Result<Vec<u8>, Error> {
    let mut hist = alloc::vec![alloc::vec![0u64; coef::ALPHA]; coef::NRAW];
    for lane in &lanes[..active] {
        for &sym in lane {
            hist[sym.ctx as usize][sym.tok as usize] += 1;
        }
    }
    let (tables, _) = coef::Tables::build_seeded(
        &hist,
        4,
        cfg.max_ac_tables,
        LossyEntropy::RunLevel,
        effort,
        None,
        table_k_mode(cfg),
    );
    let mut bw = crate::bits::BitWriter::new();
    tables.write(&mut bw);
    let table_bytes = bw.finish();
    let enc = EncodeTables::new(&tables.freq, &tables.ctx_map);
    let mut raw = alloc::vec![0u8];
    encode_lanes_tables(&enc, lanes, active, &mut raw);
    let body = if cfg.compact_streams {
        compact::pack(&raw[1..], active)?
    } else {
        raw
    };
    let mut candidate = Vec::new();
    put_varint(&mut candidate, 3);
    WireDefinition {
        role: 1,
        coder: 0,
        bank: 0,
        scope: 0,
        bytes: &table_bytes,
    }
    .write(&mut candidate);
    candidate.extend_from_slice(&body);
    let mut fallback = alloc::vec![0u8, 0u8];
    fallback.extend_from_slice(global);
    Ok(if candidate.len() < fallback.len() {
        candidate
    } else {
        fallback
    })
}

#[cfg(feature = "encode")]
impl<'a> Writer<'a> {
    pub fn new(bundle: &'a [u8], mode: LossyEntropy, bank: u64) -> Result<Self, Error> {
        let mut r = ByteReader::new(bundle);
        let n = r.var_usize()?;
        let root = r.bytes(n)?;
        if r.varint()? != 1 {
            return Err(Error::Corrupt("encoder model bundle"));
        }
        let n = r.var_usize()?;
        let mut definitions = Vec::new();
        definitions
            .try_reserve_exact(n)
            .map_err(|_| Error::TooLarge)?;
        for _ in 0..n {
            if r.varint()? != 1 {
                return Err(Error::Corrupt("encoder model role"));
            }
            let n = r.var_usize()?;
            definitions.push(r.bytes(n)?);
        }
        if r.remaining() != 0 {
            return Err(Error::Corrupt("encoder model bundle tail"));
        }
        Ok(Self {
            root,
            definitions,
            introduced: alloc::vec![None; n],
            mode,
            bank,
        })
    }

    pub fn ac(&mut self, bytes: &[u8], ordinal: u64) -> Result<Vec<u8>, Error> {
        let mut r = ByteReader::new(bytes);
        let value = r.var_usize()?;
        let mut out = Vec::new();
        if value == 0 {
            put_varint(&mut out, 0);
        } else {
            let at = value - 1;
            let def = *self
                .definitions
                .get(at)
                .ok_or(Error::Corrupt("encoder model index"))?;
            if let Some(at) = self.introduced[at] {
                put_varint(&mut out, 4);
                put_varint(&mut out, at);
            } else {
                put_varint(&mut out, 3);
                self.definition(def).write(&mut out);
                self.introduced[at] = Some(ordinal);
            }
        }
        out.extend_from_slice(&bytes[r.pos..]);
        Ok(out)
    }

    fn definition<'b>(&self, bytes: &'b [u8]) -> WireDefinition<'b> {
        WireDefinition {
            role: 1,
            coder: self.mode as u64,
            bank: self.bank,
            scope: if self.bank == 0 { 0 } else { 1 },
            bytes,
        }
    }
}
