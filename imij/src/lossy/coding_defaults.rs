//! Declarative image/group/tile deltas; no entropy or transform arithmetic.
use super::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Delta {
    pub partition: Option<u8>,
    /// Three plane bits per parent, in 2x2 raster order.
    pub small: Option<u16>,
    pub scale: Option<[u8; 4]>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct State {
    pub partition: u8,
    pub small: u16,
    pub scale: [u8; 4],
}

impl State {
    fn apply(mut self, d: Delta) -> Self {
        if let Some(v) = d.partition {
            self.partition = v;
        }
        if let Some(v) = d.small {
            self.small = v;
        }
        if let Some(v) = d.scale {
            self.scale = v;
        }
        self
    }
}

pub(super) fn read_delta(r: &mut ByteReader<'_>) -> Result<Delta, Error> {
    let mask = r.varint()?;
    if mask & !7 != 0 {
        return Err(Error::Unsupported("coding defaults field"));
    }
    let mut d = Delta::default();
    if mask & 1 != 0 {
        let v = r.varint()?;
        if v > 7 {
            return Err(Error::Corrupt("default partition"));
        }
        d.partition = Some(v as u8);
    }
    if mask & 2 != 0 {
        let v = r.varint()?;
        if v > 4095 {
            return Err(Error::Corrupt("default small planes"));
        }
        d.small = Some(v as u16);
    }
    if mask & 4 != 0 {
        let v = r.varint()?;
        d.scale = Some(if v <= 255 {
            [v as u8; 4]
        } else if v == 256 {
            let mut values = [0; 4];
            for value in &mut values {
                let v = r.varint()?;
                if v > 255 {
                    return Err(Error::Corrupt("default parent AC scale"));
                }
                *value = v as u8;
            }
            values
        } else {
            return Err(Error::Unsupported("default AC scale form"));
        });
    }

    Ok(d)
}

pub(super) struct Defaults {
    sets: Vec<(u64, Delta)>,
    image: State,
}

impl Defaults {
    pub fn read(
        bytes: &[u8],
        admission: &impl crate::parse::limits::Admission,
    ) -> Result<Self, Error> {
        let mut r = ByteReader::new(bytes);
        if r.varint()? != 1 {
            return Err(Error::Unsupported("coding defaults version"));
        }
        let count = r.var_usize()?;
        if count > r.remaining() / 2 {
            return Err(Error::Corrupt("coding defaults count"));
        }
        admission.hint(
            count
                .checked_mul(core::mem::size_of::<(u64, Delta)>())
                .ok_or(Error::TooLarge)?,
        )?;
        admission
            .wire_extra_bytes((count as u128) * core::mem::size_of::<(u64, Delta)>() as u128)?;
        let mut sets = Vec::new();
        sets.try_reserve_exact(count).map_err(|_| Error::TooLarge)?;
        let mut last = 0;
        for _ in 0..count {
            admission.check()?;
            let id = r.varint()?;
            if id <= last {
                return Err(Error::Corrupt("coding defaults ids"));
            }
            last = id;
            let d = read_delta(&mut r)?;
            sets.push((id, d));
        }
        let mut out = Self {
            sets,
            image: State::default(),
        };
        out.image = out.select(out.image, r.varint()?)?;
        if r.remaining() != 0 {
            return Err(Error::Corrupt("coding defaults tail"));
        }
        Ok(out)
    }

    pub(super) fn sets(&self) -> &[(u64, Delta)] {
        &self.sets
    }
    pub(super) fn image(&self) -> State {
        self.image
    }

    fn select(&self, parent: State, id: u64) -> Result<State, Error> {
        if id == 0 {
            return Ok(parent);
        }
        let i = self
            .sets
            .binary_search_by_key(&id, |&(id, _)| id)
            .map_err(|_| Error::Corrupt("unknown coding set"))?;
        Ok(parent.apply(self.sets[i].1))
    }
}

/// Re-express existing partition decisions; no transform or quantizer search.
#[cfg(feature = "encode")]
pub(super) fn encode(stripes: &[StripeCoefs]) -> Result<(Vec<u8>, Vec<Vec<u8>>), Error> {
    let mut decisions = Vec::new();
    let mut palette = Vec::<(u8, u16)>::new();
    for sc in stripes {
        let mut tiles = Vec::new();
        let ac = superblock::ac_bits(&sc.q, sc.nby * sc.bw);
        for y in (0..sc.nby).step_by(2) {
            for x in (0..sc.bw).step_by(2) {
                let mut roles = [0; 4];
                let mut mask = 0;
                for (j, role) in roles.iter_mut().enumerate() {
                    let (yy, xx) = (y + j / 2, x + j % 2);
                    if yy < sc.nby && xx < sc.bw {
                        let at = yy * sc.bw + xx;
                        *role = sc.modes.get(at).copied().unwrap_or(0);
                        mask |=
                            u16::from(sc.splits.get(at).copied().unwrap_or(0) & ac[at]) << (3 * j);
                    }
                }
                let pattern =
                    superblock::symbol_of(roles).ok_or(Error::InvalidInput("coding partition"))?;
                let state = (pattern, mask);
                let id = if let Some(i) = palette.iter().position(|s| *s == state) {
                    i
                } else {
                    palette.push(state);
                    palette.len() - 1
                };
                tiles.push(id);
            }
        }
        decisions.push(tiles);
    }
    let mut counts = alloc::vec![0usize; palette.len()];
    for &id in decisions.iter().flatten() {
        counts[id] += 1;
    }
    let image = counts
        .iter()
        .enumerate()
        .max_by_key(|&(i, n)| (*n, core::cmp::Reverse(i)))
        .map_or(0, |(i, _)| i);
    let mut head = Vec::new();
    put_varint(&mut head, 1);
    put_varint(&mut head, palette.len() as u64);
    for (i, &(pattern, small)) in palette.iter().enumerate() {
        for v in [i as u64 + 1, 3, u64::from(pattern), u64::from(small)] {
            put_varint(&mut head, v);
        }
    }
    put_varint(&mut head, image as u64 + 1);
    let mut settings = Vec::new();
    for tiles in decisions {
        counts.fill(0);
        for &i in &tiles {
            counts[i] += 1;
        }
        let group = counts
            .iter()
            .enumerate()
            .max_by_key(|&(i, n)| (*n, core::cmp::Reverse(i)))
            .map_or(image, |(i, _)| i);
        let overrides = tiles.iter().filter(|&&i| i != group).count();
        let mut body = Vec::new();
        if group != image || overrides != 0 {
            if group == image {
                put_varint(&mut body, 0);
            } else {
                put_varint(&mut body, 2);
                put_varint(&mut body, group as u64 + 1);
            }
            put_varint(&mut body, overrides as u64);
            let mut next = 0;
            for (at, &id) in tiles.iter().enumerate() {
                if id != group {
                    put_varint(&mut body, (at - next) as u64);
                    put_varint(&mut body, 2);
                    put_varint(&mut body, id as u64 + 1);
                    next = at + 1;
                }
            }
        }
        settings.push(body);
    }
    Ok((head, settings))
}
