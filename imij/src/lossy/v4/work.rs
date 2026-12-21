//! Independent V4 unit work. Tables are immutable; inputs/output are caller-owned.

use alloc::{borrow::Cow, sync::Arc, vec::Vec};

use super::super::decode::recon::resize_fallible;
use super::super::*;
use super::LossySetup;
use super::models::{LossyModels, Model};
use crate::decode_resources::{DecodeSession, V4Scratch};
#[cfg(feature = "std")]
use crate::parse::limits::Admission;
use crate::planes::Rect;
use crate::{ByteReader, ImageRef};

/// Decoded dependencies of one AC group. DC and alpha cover this group's
/// rectangle, not their possibly larger stored coverage. Exact pixels are
/// full 8×8 blocks stacked vertically in parent-raster selection order (RGB8).
/// A reference is needed only when the group's control codes actually keep
/// pixels. Every view supports strided rows.
#[derive(Clone, Copy)]
pub struct LossyGroupInputs<'a> {
    pub dc: ImageRef<'a>,
    pub alpha: Option<ImageRef<'a>>,
    pub exact: Option<ImageRef<'a>>,
    pub reference: Option<ImageRef<'a>>,
}

/// One unit with a captured immutable model. It can outlive model selection
/// and run on a different worker; no preceding unit's entropy/predictor state
/// is needed. The caller owns input/dependency/output queue budgets.
pub struct LossyUnit<'a> {
    setup: Arc<LossySetup>,
    model: Model,
    role: u8,
    id: u64,
    settings: Cow<'a, [u8]>,
    entropy: Cow<'a, [u8]>,
    deferred_digest: Option<crate::v4::object::DeferredDigest<'a>>,
    _owned: Option<crate::decode_resources::V4Retained>,
    compact: bool,
}

pub(crate) struct StoredLossyUnit {
    setup: Arc<LossySetup>,
    model: Model,
    role: u8,
    id: u64,
    settings: core::ops::Range<usize>,
    entropy: core::ops::Range<usize>,
    compact: bool,
}
impl StoredLossyUnit {
    pub(crate) fn id(&self) -> u64 {
        self.id
    }
    pub(crate) fn rect(&self) -> Result<Rect, Error> {
        self.setup.group_rect(self.id)
    }
    pub(crate) fn bind<'a>(&self, input: &'a [u8]) -> Result<LossyUnit<'a>, Error> {
        Ok(LossyUnit {
            setup: Arc::clone(&self.setup),
            model: self.model.clone(),
            role: self.role,
            id: self.id,
            compact: self.compact,
            settings: input
                .get(self.settings.clone())
                .ok_or(Error::Corrupt("V4 stored settings span"))?
                .into(),
            entropy: input
                .get(self.entropy.clone())
                .ok_or(Error::Corrupt("V4 stored entropy span"))?
                .into(),
            deferred_digest: None,
            _owned: None,
        })
    }
}
impl<C: Fn() -> bool + Sync> LossyModels<'_, C> {
    /// Read one main object's body after its role was established by the
    /// record kind. Object framing/integrity and physical schedule belong to
    /// the owning driver. Model lifetimes are consumed by this operation.
    pub fn unit<'a>(&mut self, role: u8, bytes: &'a [u8]) -> Result<LossyUnit<'a>, Error> {
        read_unit(self.shared_setup(), role, bytes, self)
    }
}

pub(crate) fn read_unit<'a>(
    setup: Arc<LossySetup>,
    role: u8,
    bytes: &'a [u8],
    resolver: &mut dyn super::models::ModelResolver,
) -> Result<LossyUnit<'a>, Error> {
    let mut r = ByteReader::new(bytes);
    crate::trace::trace_enter_addr(
        "payload",
        "V4:4",
        match role {
            0 => "DC coverage",
            1 => "AC group",
            2 => "alpha group",
            _ => "packed exact stripe",
        },
        r.mark(),
    );
    let id = crate::trace::tf!("unit ID", r, r.varint()?);
    let settings = if role == 1 {
        let length = crate::trace::tf!("settings bytes", r, r.var_usize()?);
        r.bytes(length)?
    } else {
        &[]
    };
    let model_id = crate::trace::tf!("model ID", r, r.varint()?);
    let compact = if role == 1 && setup.as_ref().coder == LossyEntropy::RunLevel {
        match crate::trace::tf!("compact restart", r, r.varint()?) {
            0 => false,
            1 => true,
            _ => return Err(Error::Corrupt("V4 AC restart form")),
        }
    } else {
        false
    };
    let model = resolver.take(role, id, model_id)?;
    #[cfg(all(feature = "lab", feature = "std"))]
    if crate::trace::on() && role == 1 {
        resolver.trace_settings(&setup, id, settings)?;
    }

    crate::trace::tnote!(
        "model dependency",
        alloc::format!("role {role}, model {model_id}")
    );
    if crate::trace::on() && role != 3 {
        let rect = if role == 0 {
            setup.as_ref().dc_for_group(id)?.1
        } else {
            setup.as_ref().group_rect(id)?
        };
        let scale = if role == 0 { 8u64 } else { 1 };
        let x = u64::from(rect.x()) * scale;
        let y = u64::from(rect.y()) * scale;
        crate::trace::region(
            x,
            y,
            (u64::from(rect.width()) * scale).min(u64::from(setup.as_ref().info().width) - x),
            (u64::from(rect.height()) * scale).min(u64::from(setup.as_ref().info().height) - y),
        );
    }
    crate::trace::exit_addr(crate::trace::Mark::Addr(bytes.as_ptr() as usize).plus(bytes.len()));

    Ok(LossyUnit {
        setup,
        model,
        role,
        id,
        settings: settings.into(),
        entropy: (&bytes[r.pos..]).into(),
        deferred_digest: None,
        _owned: None,
        compact,
    })
}

fn extent(
    width: usize,
    rows: usize,
    stride: usize,
    bpp: usize,
    length: usize,
) -> Result<usize, Error> {
    let row = width.checked_mul(bpp).ok_or(Error::TooLarge)?;
    let required = rows
        .checked_sub(1)
        .and_then(|n| n.checked_mul(stride))
        .and_then(|n| n.checked_add(row))
        .ok_or(Error::TooLarge)?;
    if stride < row || length < required {
        return Err(Error::InvalidInput("V4 pixel stride/extent"));
    }
    Ok(row)
}

fn view(input: ImageRef<'_>, expected: &ImageInfo, width: u32, height: u32) -> Result<(), Error> {
    let mut info = expected.clone();
    info.width = width;
    info.height = height;
    if input.info != &info {
        return Err(Error::InvalidInput("V4 dependency pixel interpretation"));
    }
    extent(
        width as usize,
        height as usize,
        input.stride,
        info.channels.count() * info.sample.bytes(),
        input.pixels.len(),
    )?;
    Ok(())
}

/// Reusable temporary buffers shared across independent V4 AC units.
pub(crate) type LossyAcScratch = V4Scratch<AcBuffers, (u32, u32, usize)>;

/// Invariant when `q_dirty` is false: `q` is all zero.
/// Invariant: `q_chunk` is always all zero between calls.
#[derive(Default)]
pub(crate) struct AcBuffers {
    q: Vec<i32>,
    q_dirty: bool,
    q_chunk: Vec<i32>,
    eobs: Vec<u8>,
    dc: Vec<i32>,
    pub(super) scales: Vec<f32>,
    planes: Vec<f32>,
    linear: Vec<f32>,
    roles: Vec<u8>,
    small_split: Vec<u8>,
    staged: Vec<u8>,
    wid: Vec<u8>,
    huf: huf::Scratch,
}

impl AcBuffers {
    pub(crate) fn retained_bytes(&self) -> usize {
        self.q
            .capacity()
            .saturating_mul(4)
            .saturating_add(self.q_chunk.capacity().saturating_mul(4))
            .saturating_add(self.eobs.capacity())
            .saturating_add(self.dc.capacity().saturating_mul(4))
            .saturating_add(self.scales.capacity().saturating_mul(4))
            .saturating_add(self.planes.capacity().saturating_mul(4))
            .saturating_add(self.linear.capacity().saturating_mul(4))
            .saturating_add(self.roles.capacity())
            .saturating_add(self.small_split.capacity())
            .saturating_add(self.staged.capacity())
            .saturating_add(self.wid.capacity())
            .saturating_add(self.huf.retained_bytes())
    }
}

impl<'a> LossyUnit<'a> {
    #[cfg(all(feature = "lab", feature = "encode"))]
    pub(crate) fn inspect_coefficients<C: Fn() -> bool + Sync>(
        &self,
        output: &mut [i32],
        stride: usize,
        session: &DecodeSession<C>,
    ) -> Result<usize, Error> {
        let Model::Ac(model) = &self.model else {
            return Err(Error::InvalidInput("numeric unit is not AC"));
        };
        let rect = self.setup.group_rect(self.id)?;
        self.setup.settings.visit_unit(
            &self.settings,
            rect.height().div_ceil(8),
            rect.width().div_ceil(8),
            self.setup.declared,
            session,
            |_, _, state| {
                if state.partition() != 0 || state.plane_plans() != [0; 12] {
                    return Err(Error::Unsupported(
                        "lab coefficient export requires plain 8x8 plans",
                    ));
                }
                Ok(())
            },
        )?;
        model.decode_into(
            rect.width(),
            rect.height(),
            self.compact,
            self.ac_entropy()?.0,
            output,
            stride,
            session,
        )?;
        Ok(self.entropy.len())
    }

    #[cfg(all(feature = "lab", feature = "encode"))]
    pub(crate) fn inspection_entropy_bytes(&self) -> usize {
        self.entropy.len()
    }
    #[cfg(all(test, feature = "lab", feature = "encode"))]
    pub(crate) fn inspection_ac_slice(&self) -> Result<&[u8], Error> {
        Ok(self.ac_entropy()?.0)
    }
    #[cfg(all(test, feature = "lab", feature = "encode"))]
    pub(crate) fn inspection_compact(&self) -> bool {
        self.compact
    }
    #[cfg(all(feature = "lab", feature = "encode"))]
    pub(crate) fn inspect_partitions<C: Fn() -> bool + Sync>(
        &self,
        session: &DecodeSession<C>,
    ) -> Result<([u64; 3], u64, [u64; 3], u64), Error> {
        let rect = self.setup.group_rect(self.id)?;
        let bw = rect.width().div_ceil(8) as usize;
        let bh = rect.height().div_ceil(8) as usize;
        let mut shapes = [0u64; 3];
        let mut merged_parents = 0u64;
        let mut splits = [0u64; 3];
        self.setup.settings.visit_unit(
            &self.settings,
            bh as u32,
            bw as u32,
            self.setup.declared,
            session,
            |cy, cx, state| {
                let (x, y) = (cx as usize * 2, cy as usize * 2);
                let (cw, ch) = (2.min(bw - x), 2.min(bh - y));
                let part = state.partition() as usize;
                let plans = state.plane_plans();
                for yy in 0..ch {
                    for xx in 0..cw {
                        let j = yy * 2 + xx;
                        let role = superblock::PARTITIONS[part][j];
                        if role != 0 {
                            merged_parents += 1;
                            if (1..=3).contains(&role) {
                                shapes[(role - 1) as usize] += 1;
                            }
                        } else {
                            for c in 0..3 {
                                if plans[j * 3 + c] == 1 {
                                    splits[c] += 1;
                                }
                            }
                        }
                    }
                }
                Ok(())
            },
        )?;
        Ok((shapes, merged_parents, splits, self.settings.len() as u64))
    }
    fn settings_work(&self) -> u128 {
        let rect = self
            .setup
            .group_rect(self.id)
            .expect("admitted group identity");
        4 * (u128::from(rect.width().div_ceil(16)) * u128::from(rect.height().div_ceil(16))
            + self.settings.len() as u128
            + 1)
    }
    fn map_budget(&self, rect: Rect) -> (u128, u128) {
        crate::v4::map_budget(
            &self.settings,
            rect.height().div_ceil(8),
            rect.width().div_ceil(8),
        )
    }
    pub(crate) fn numeric_execution_cost(&self, rect: Rect) -> Result<(u128, u128), Error> {
        let Model::Numeric(model) = &self.model else {
            return Err(Error::InvalidInput("AC unit is not numeric"));
        };
        model.execution_cost(rect)
    }

    pub(crate) fn ac_execution_cost(&self) -> Result<(u128, u128), Error> {
        let rect = self.setup.group_rect(self.id)?;
        let width = u128::from(rect.width());
        let height = u128::from(rect.height());
        let bw = width.div_ceil(8);
        let bh = height.div_ceil(8);
        let blocks = bw * bh;
        let bps = self.setup.info.sample.bytes() as u128;
        let rgb = width * height * 3 * bps;
        let (map_bytes, map_work) = self.map_budget(rect);
        let scratch = crate::decoder_memory::lossy_stripe_bytes(width, bh)?
            .checked_mul(2)
            .and_then(|n| {
                n.checked_add(
                    rgb + blocks * 64
                        + 64 * 1024
                        + decoder_recon_bytes()
                        + height * core::mem::size_of::<&mut [u8]>() as u128
                        + map_bytes,
                )
            })
            .ok_or(Error::TooLarge)?;
        let dc = &self.setup.numeric[0]
            .as_ref()
            .ok_or(Error::Corrupt("V4 DC geometry"))?
            .info;
        let work = blocks * (NCH * 64) as u128
            + self.entropy.len() as u128
            + rgb
            + bw * bh * dc.bytes_per_pixel() as u128
            + width * height * self.setup.info.bytes_per_pixel() as u128
            + self.settings_work()
            + map_work;
        Ok((scratch, work))
    }
    /// Only a group waiting for later exact stripes needs a private copy.
    /// Ordinary borrowed whole-file and immediately ready jobs stay borrowed.
    #[cfg(feature = "std")]
    pub(crate) fn into_owned<C: Fn() -> bool + Sync>(
        self,
        session: &DecodeSession<C>,
    ) -> Result<LossyUnit<'static>, Error> {
        self.verify_deferred_digest(session)?;
        let scope = session.v4_model_scope();
        let copy = |bytes: Cow<'_, [u8]>| -> Result<Vec<u8>, Error> {
            match bytes {
                Cow::Owned(bytes) => Ok(bytes),
                Cow::Borrowed(bytes) => {
                    session.v4_models().hint(bytes.len())?;
                    session.adapter_work(bytes.len() as u128)?;
                    let mut copy = Vec::new();
                    copy.try_reserve_exact(bytes.len())
                        .map_err(|_| Error::TooLarge)?;
                    copy.extend_from_slice(bytes);
                    Ok(copy)
                }
            }
        };
        let settings = Cow::Owned(copy(self.settings)?);
        let entropy = Cow::Owned(copy(self.entropy)?);
        // An already-owned pending unit keeps its original charge. Its byte
        // buffers move without another copy or reservation on subsequent steps.
        let charge = scope.commit()?;
        Ok(LossyUnit {
            setup: self.setup,
            model: self.model,
            role: self.role,
            id: self.id,
            settings,
            entropy,
            deferred_digest: None,
            compact: self.compact,
            _owned: self._owned.or(Some(charge)),
        })
    }
    pub(crate) fn with_deferred_digest(
        mut self,
        digest: Option<crate::v4::object::DeferredDigest<'a>>,
    ) -> Self {
        self.deferred_digest = digest;
        self
    }
    pub(crate) fn verify_deferred_digest<C: Fn() -> bool + Sync>(
        &self,
        session: &DecodeSession<C>,
    ) -> Result<(), Error> {
        if let Some(digest) = &self.deferred_digest {
            digest.verify(session)?;
        }
        Ok(())
    }
    pub(crate) fn store(self, input: &[u8]) -> Result<StoredLossyUnit, Error> {
        Ok(StoredLossyUnit {
            settings: crate::owned::span(input, &self.settings)?,
            entropy: crate::owned::span(input, &self.entropy)?,
            setup: self.setup,
            model: self.model,
            role: self.role,
            id: self.id,
            compact: self.compact,
        })
    }
    pub(super) fn shared_setup(&self) -> Arc<LossySetup> {
        Arc::clone(&self.setup)
    }
    pub const fn id(&self) -> u64 {
        self.id
    }
    pub const fn role(&self) -> u8 {
        self.role
    }
    pub fn setup(&self) -> &LossySetup {
        &self.setup
    }

    /// Decode a DC/alpha/exact rectangle. DC/alpha identities are checked here;
    /// exact packing also requires the owning tile's admitted begin plan.
    pub fn decode_numeric_into<C: Fn() -> bool + Sync>(
        &self,
        rect: Rect,
        output: &mut [u8],
        stride: usize,
        session: &DecodeSession<C>,
    ) -> Result<(), Error> {
        let mut scratch = crate::v1::NumericScratch::default();
        self.decode_numeric_into_with_scratch(rect, output, stride, session, &mut scratch)
    }

    pub(crate) fn decode_numeric_into_with_scratch<C: Fn() -> bool + Sync>(
        &self,
        rect: Rect,
        output: &mut [u8],
        stride: usize,
        session: &DecodeSession<C>,
        scratch: &mut crate::v1::NumericScratch,
    ) -> Result<(), Error> {
        self.verify_deferred_digest(session)?;
        let Model::Numeric(model) = &self.model else {
            return Err(Error::InvalidInput("AC unit is not numeric"));
        };
        let expected = match self.role {
            0 => {
                let (id, expected) = self.setup.dc_for_group(self.id)?;
                if id != self.id {
                    return Err(Error::Corrupt("V4 DC unit is not span start"));
                }
                expected
            }
            2 => self.setup.group_rect(self.id)?,
            3 => {
                let (_, rows) = self
                    .setup
                    .exact
                    .ok_or(Error::Corrupt("V4 exact descriptor missing"))?;
                if u64::from(rect.y())
                    != self
                        .id
                        .checked_mul(u64::from(rows))
                        .ok_or(Error::TooLarge)?
                    || rect.x() != 0
                    || rect.width() != model.info().width
                    || rect.height() > rows
                {
                    return Err(Error::Corrupt("V4 packed exact stripe identity"));
                }
                rect
            }
            _ => return Err(Error::Corrupt("V4 numeric role")),
        };
        if rect != expected {
            return Err(Error::Corrupt("V4 numeric coverage rectangle"));
        }
        model.decode_rectangle_with_scratch(rect, &self.entropy, output, stride, session, scratch)
    }

    /// Reconstruct one AC group using already decoded numeric dependencies.
    /// Settings/control/unused-coefficient checks precede output publication.
    pub fn decode_into<C: Fn() -> bool + Sync>(
        &self,
        input: LossyGroupInputs<'_>,
        output: &mut [u8],
        stride: usize,
        session: &DecodeSession<C>,
    ) -> Result<Rect, Error> {
        let mut scratch = LossyAcScratch::default();
        self.decode_into_with_scratch(input, output, stride, session, &mut scratch)
    }

    pub(crate) fn decode_into_with_scratch<C: Fn() -> bool + Sync>(
        &self,
        input: LossyGroupInputs<'_>,
        output: &mut [u8],
        stride: usize,
        session: &DecodeSession<C>,
        scratch: &mut LossyAcScratch,
    ) -> Result<Rect, Error> {
        self.verify_deferred_digest(session)?;
        let (entropy, expected) = self.ac_entropy()?;
        let rect = self.decode_ac(input, output, stride, session, entropy, scratch, false)?;
        if let Some(checks) = &self.setup.checks {
            let mut info = self.setup.info.clone();
            info.width = rect.width();
            info.height = rect.height();
            checks.verify_pixels(
                crate::v4::CheckScope::GroupPixels,
                crate::v4::PixelCheckIdentity {
                    image: 0,
                    id: self.id,
                    x: rect.x(),
                    y: rect.y(),
                },
                ImageRef::new(output, stride, &info),
                expected,
                session,
            )?;
        }
        Ok(rect)
    }

    pub(crate) fn decode_rgba8_into_with_scratch<C: Fn() -> bool + Sync>(
        &self,
        input: LossyGroupInputs<'_>,
        output: &mut [u8],
        stride: usize,
        session: &DecodeSession<C>,
        scratch: &mut LossyAcScratch,
    ) -> Result<Rect, Error> {
        debug_assert!(
            self.setup.checks.is_none()
                || !session.v4_pixel_checks(crate::v4::CheckScope::GroupPixels)
        );
        self.verify_deferred_digest(session)?;
        let (entropy, _) = self.ac_entropy()?;
        self.decode_ac(input, output, stride, session, entropy, scratch, true)
    }

    fn ac_entropy(&self) -> Result<(&[u8], &[u8]), Error> {
        self.setup
            .checks
            .as_ref()
            .map_or(Ok((&self.entropy[..], &[][..])), |c| {
                c.split(crate::v4::CheckScope::GroupPixels, &self.entropy)
            })
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_ac<C: Fn() -> bool + Sync>(
        &self,
        input: LossyGroupInputs<'_>,
        output: &mut [u8],
        stride: usize,
        session: &DecodeSession<C>,
        entropy: &[u8],
        ac: &mut LossyAcScratch,
        rgba8: bool,
    ) -> Result<Rect, Error> {
        let Model::Ac(model) = &self.model else {
            return Err(Error::InvalidInput("numeric unit is not AC"));
        };
        let p = &self.setup;
        let rect = p.group_rect(self.id)?;
        let (width, height) = (rect.width() as usize, rect.height() as usize);
        let (bw, bh) = (width.div_ceil(8), height.div_ceil(8));
        let blocks = bw.checked_mul(bh).ok_or(Error::TooLarge)?;
        let coefficients = blocks.checked_mul(NCH * 64).ok_or(Error::TooLarge)?;
        let bps = p.info.sample.bytes();
        let out_bpp = if rgba8 {
            4
        } else {
            p.info.channels.count() * bps
        };
        let row = extent(width, height, stride, out_bpp, output.len())?;
        let mut local = p.info.clone();
        local.width = rect.width();
        local.height = rect.height();
        session.v4_output(&local)?;
        let dc_info = &p.numeric[0].as_ref().unwrap().info;
        view(input.dc, dc_info, bw as u32, bh as u32)?;
        if p.info.channels.has_alpha() != input.alpha.is_some() {
            return Err(Error::InvalidInput("V4 group alpha dependency"));
        }
        if let Some(alpha) = input.alpha {
            view(
                alpha,
                &p.numeric[2].as_ref().unwrap().info,
                rect.width(),
                rect.height(),
            )?;
        }
        if let Some(reference) = input.reference {
            view(reference, &p.info, rect.width(), rect.height())?;
        }
        let rgb_bytes = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(3 * bps))
            .ok_or(Error::TooLarge)?;
        let (scratch, work) = self.ac_execution_cost()?;
        let (map_bytes, map_work) = self.map_budget(rect);
        let ac = ac.prepare(
            (rect.width(), rect.height(), bps),
            scratch - map_bytes,
            session,
        )?;
        session.adapter_work(work - self.settings_work() - map_work)?;
        let g = Geom::new(rect.width(), rect.height(), bh as u32);
        let q_len = coefficients.checked_add(64).ok_or(Error::TooLarge)?;
        let eobs_len = blocks
            .checked_mul(NCH)
            .and_then(|n| n.checked_add(1))
            .ok_or(Error::TooLarge)?;
        ac.eobs.clear();
        ac.eobs.try_reserve(eobs_len).map_err(|_| Error::TooLarge)?;
        let split_streams = model.decode_split_side(
            &g,
            self.compact,
            entropy,
            &mut ac.eobs,
            &mut ac.wid,
            &mut ac.huf,
        )?;
        if split_streams.is_none() {
            if ac.q_dirty {
                ac.q.fill(0);
                ac.q_dirty = false;
            }
            if ac.q.len() < q_len {
                resize_fallible(&mut ac.q, q_len, 0)?;
            } else {
                ac.q.truncate(q_len);
            }
            ac.q_dirty = true;
            model.decode_quantized(
                &g,
                self.compact,
                entropy,
                &mut ac.q,
                &mut ac.eobs,
                &mut ac.wid,
                &mut ac.huf,
            )?;
            // Inactive SIMD lanes may write into the 64 spare slots; clear them so
            // `clear_q` leaves the full coefficient buffer all zero for the next unit.
            ac.q[coefficients..].fill(0);
        }
        ac.dc.clear();
        ac.scales.clear();
        ac.dc
            .try_reserve(blocks.checked_mul(3).ok_or(Error::TooLarge)?)
            .map_err(|_| Error::TooLarge)?;
        ac.scales.try_reserve(blocks).map_err(|_| Error::TooLarge)?;
        let dc_row = bw * dc_info.channels.count() * dc_info.sample.bytes();
        if input.dc.stride == dc_row {
            session.adapter_work(0)?;
            dc_values(
                dc_info.sample,
                p.control != 0,
                p.control == 2,
                &input.dc.pixels[..bh * dc_row],
                &mut ac.dc,
                &mut ac.scales,
            )?;
        } else {
            for y in 0..bh {
                session.adapter_work(0)?;
                dc_values(
                    dc_info.sample,
                    p.control != 0,
                    p.control == 2,
                    &input.dc.pixels[y * input.dc.stride..][..dc_row],
                    &mut ac.dc,
                    &mut ac.scales,
                )?;
            }
        }
        let skips = matches!(p.control, 2..=4);
        let exact_count = if p.control == 2 {
            ac.scales.iter().filter(|&&a| a == 0.0).count()
        } else {
            0
        };
        if exact_count != 0 {
            let exact = input
                .exact
                .ok_or(Error::InvalidInput("V4 exact pixels missing"))?;
            let exact_info = ImageInfo::new(
                8,
                u32::try_from(exact_count.checked_mul(8).ok_or(Error::TooLarge)?)
                    .map_err(|_| Error::TooLarge)?,
                Channels::Rgb,
                SampleType::U8,
            );
            view(exact, &exact_info, exact_info.width, exact_info.height)?;
        }
        if matches!(p.control, 3 | 4) && ac.scales.contains(&0.0) && input.reference.is_none() {
            return Err(Error::Corrupt("V4 kept pixels require a reference"));
        }
        let min_planes = 2 * NCH * 8 * 32;
        if ac.planes.len() < min_planes {
            resize_fallible(&mut ac.planes, min_planes, 0f32)?;
        }
        let min_linear = 16 * 3;
        if ac.linear.len() < min_linear {
            resize_fallible(&mut ac.linear, min_linear, 0f32)?;
        }
        let kind = InputKind::of(&p.info).unwrap();
        let settings =
            p.settings
                .prepare_unit(&self.settings, (bh as u32, bw as u32), p.declared, session)?;
        let mut has_merge = false;
        let mut has_small = false;
        let mut has_subblock = false;
        ac.roles.clear();
        ac.small_split.clear();
        let mut borrowed_small: &[u8] = &[];
        if let Some((partitions, flags)) = settings.joint_maps() {
            has_merge = expand_partitions(partitions, bh, bw, skips, &ac.scales, &mut ac.roles)?;
            if flags.iter().any(|&f| f != 0) {
                has_small = true;
                borrowed_small = flags;
            }
        } else if let Some(partitions) = settings.range_partitions() {
            has_merge = expand_partitions(partitions, bh, bw, skips, &ac.scales, &mut ac.roles)?;
        } else if !settings.inherits_default() {
            settings.visit(|cy, cx, state| {
                let (x, y) = (cx as usize * 2, cy as usize * 2);
                let (cw, ch) = (2.min(bw - x), 2.min(bh - y));
                let part = state.partition();
                let plans = state.plane_plans();
                let codes = state.ac_codes();
                if ac.scales.is_empty() && codes.iter().any(|&v| v != 0) {
                    resize_fallible(&mut ac.scales, blocks, 1.0)?;
                }
                if part != 0 && !has_merge {
                    has_merge = true;
                    resize_fallible(&mut ac.roles, blocks, 0u8)?;
                }
                for yy in 0..ch {
                    for xx in 0..cw {
                        let j = yy * 2 + xx;
                        let at = (y + yy) * bw + x + xx;
                        let bypass = skips && ac.scales.get(at).copied() == Some(0.0);
                        let code = codes[j];
                        if code != 0 && !bypass {
                            ac.scales[at] = f32::from(code) / 64.0;
                        }
                        if part != 0 {
                            let role = superblock::PARTITIONS[part as usize][j];
                            if role != 0 && bypass {
                                return Err(Error::Corrupt("V4 merge with bypassed parent"));
                            }
                            ac.roles[at] = role;
                        }
                        for color in 0..NCH {
                            let plan = plans[j * 3 + color];
                            if plan == 1 {
                                if !has_small {
                                    has_small = true;
                                    resize_fallible(&mut ac.small_split, blocks, 0u8)?;
                                }
                                ac.small_split[at] |= 1 << color;
                            } else if plan >= 2 {
                                has_subblock = true;
                            }
                        }
                    }
                }
                Ok(())
            })?;
        }
        if has_merge {
            superblock::validate(&ac.roles, &ac.scales, bw, skips)?;
        }
        let use_split_fused =
            split_streams.is_some() && !has_merge && !has_small && !has_subblock && !skips;
        let skip_fill_dc = {
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                !use_split_fused
                    && !has_subblock
                    && has_merge
                    && !skips
                    && !crate::v1::force_scalar()
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            {
                false
            }
        };
        if !use_split_fused {
            if let Some((mag, sgn)) = split_streams {
                if ac.q_dirty {
                    ac.q.fill(0);
                    ac.q_dirty = false;
                }
                if ac.q.len() < q_len {
                    resize_fallible(&mut ac.q, q_len, 0)?;
                } else {
                    ac.q.truncate(q_len);
                }
                ac.q_dirty = true;
                let t = prof::start();
                split_unpack(mag, sgn, blocks, &ac.eobs, &ac.wid, &mut ac.q, true)?;
                t.add(5);
            }
            if !skip_fill_dc {
                fill_dc(&mut ac.q, &ac.dc, bh, bw);
            }
        }
        let direct_rgba8 = rgba8
            && !has_subblock
            && !skips
            && p.info.channels == Channels::Rgb
            && p.info.sample == SampleType::U8
            && !p.info.has_custom_precision();
        let render = Reconstruction {
            info: &p.info,
            color: p.color,
            qybr: p.parameters.qybr,
            inv_scale: p.parameters.scale.map(|s| 1.0 / s),
            dq: &p.parameters.dq,
            layouts: [LossyChannelLayout::default(); 3],
            layout_steps: &EMPTY_LAYOUT_STEPS,
            xfer16: &p.parameters.xfer16,
            code0_skips: skips,
            clear_q: !has_subblock,
            rgba8: direct_rgba8,
            mode: p.coder,
        };
        let merged_tables = if has_merge {
            Some(
                p.parameters
                    .merged
                    .as_deref()
                    .ok_or(Error::Corrupt("V4 merge tables missing"))?,
            )
        } else {
            None
        };
        let small = if has_small {
            simd::Small {
                split: if borrowed_small.is_empty() {
                    &ac.small_split
                } else {
                    borrowed_small
                },
                dq: p
                    .parameters
                    .small
                    .as_deref()
                    .ok_or(Error::Corrupt("V4 small tables missing"))?,
                int: false,
            }
        } else {
            simd::Small::NONE
        };
        let rgb_row = width * 3 * bps;
        // Direct RGB (or opaque RGBA8) reconstruction writes every pixel and
        // needs no staging copy for ordinary 8x8, superblock merges, and 4x4
        // small transforms.
        let use_staged =
            has_subblock || skips || p.info.channels != Channels::Rgb || (rgba8 && !direct_rgba8);
        if use_staged {
            if has_subblock {
                ac.staged.clear();
                resize_fallible(&mut ac.staged, rgb_bytes, 0)?;
            } else if ac.staged.len() < rgb_bytes {
                resize_fallible(&mut ac.staged, rgb_bytes, 0)?;
            }
        }
        let (rgb, rgb_stride, active_row) = if use_staged {
            (&mut ac.staged[..rgb_bytes], rgb_row, rgb_row)
        } else if direct_rgba8 {
            (&mut *output, stride, width * 4)
        } else {
            (&mut *output, stride, rgb_row)
        };
        if !has_subblock {
            let mut rows = Vec::new();
            rows.try_reserve_exact(height)
                .map_err(|_| Error::TooLarge)?;
            rows.extend(
                rgb.chunks_mut(rgb_stride)
                    .take(height)
                    .map(|row| &mut row[..active_row]),
            );
            if use_split_fused {
                let (mag, sgn) = split_streams.unwrap();
                recon_stripe_split_fused(
                    &render,
                    &g,
                    0,
                    mag,
                    sgn,
                    &ac.dc,
                    &ac.scales,
                    &mut rows,
                    true,
                    &mut ac.q_chunk,
                    &ac.eobs,
                    &ac.wid,
                    &mut ac.planes,
                    &mut ac.linear,
                )?;
            } else if let Some(tables) = merged_tables {
                superblock::recon_stripe::<true>(
                    &render,
                    tables,
                    &g,
                    0,
                    &ac.scales,
                    &ac.roles,
                    &mut rows,
                    true,
                    &mut ac.q,
                    skip_fill_dc.then_some(ac.dc.as_slice()),
                    &ac.eobs,
                    &mut ac.planes,
                    &mut ac.linear,
                    small,
                );
                debug_assert!(ac.q.iter().all(|&v| v == 0));
                ac.q_dirty = false;
            } else {
                recon_stripe_mode::<true>(
                    &render,
                    &g,
                    0,
                    &ac.scales,
                    layout::ModeMap::Constant(0),
                    &mut rows,
                    true,
                    &mut ac.q,
                    &ac.eobs,
                    &mut ac.planes,
                    &mut ac.linear,
                    small,
                );
                debug_assert!(ac.q.iter().all(|&v| v == 0));
                ac.q_dirty = false;
            }
        } else {
            session.adapter_work(self.settings_work() / 2)?;
            decode_ac_subblocks(
                p,
                &render,
                &settings,
                &ac.q,
                &ac.eobs,
                &ac.scales,
                &mut ac.planes[..min_planes],
                &mut ac.linear[..min_linear],
                rgb,
                rgb_stride,
                (width, height, bw, bh, bps),
                skips,
                kind,
            )?;
        }
        if !use_staged {
            session.adapter_work(0)?;
            return Ok(rect);
        }
        let rgb = &mut ac.staged[..rgb_bytes];
        if exact_count != 0 {
            let mut exact_at = 0usize;
            let source = input.exact.unwrap();
            for by in 0..bh {
                for bx in 0..bw {
                    if ac.scales[by * bw + bx] != 0.0 {
                        continue;
                    }
                    let sy = exact_at * 8;
                    exact_at += 1;
                    let bytes = (8.min(width - bx * 8)) * 3 * bps;
                    for y in 0..8.min(height - by * 8) {
                        let dst = ((by * 8 + y) * width + bx * 8) * 3 * bps;
                        rgb[dst..][..bytes]
                            .copy_from_slice(&source.pixels[(sy + y) * source.stride..][..bytes]);
                    }
                }
            }
        }
        for y in 0..height {
            session.adapter_work(0)?;
            if rgba8 {
                let src = &rgb[y * width * 3..][..width * 3];
                let dst = &mut output[y * stride..][..width * 4];
                for (d, s) in dst
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(src.as_chunks::<3>().0)
                {
                    *d = [s[0], s[1], s[2], 255];
                }
            } else {
                let alpha = input
                    .alpha
                    .map(|a| &a.pixels[y * a.stride..][..width * bps]);
                pack_rows(
                    &p.info,
                    width,
                    &rgb[y * width * 3 * bps..][..width * 3 * bps],
                    alpha,
                    &mut [&mut output[y * stride..][..row]],
                );
            }
        }
        if matches!(p.control, 3 | 4) && ac.scales.contains(&0.0) {
            let source = input.reference.unwrap();
            let bpp = p.info.channels.count() * bps;
            for by in 0..bh {
                session.adapter_work(0)?;
                for bx in 0..bw {
                    if ac.scales[by * bw + bx] != 0.0 {
                        continue;
                    }
                    let bytes = (8.min(width - bx * 8)) * bpp;
                    for y in 0..8.min(height - by * 8) {
                        let dy = by * 8 + y;
                        let dx = bx * 8 * bpp;
                        output[dy * stride + dx..][..bytes]
                            .copy_from_slice(&source.pixels[dy * source.stride + dx..][..bytes]);
                    }
                }
            }
        }
        Ok(rect)
    }
}

const EMPTY_LAYOUT_STEPS: [[[f32; 64]; 2]; 3] = [[[0f32; 64]; 2]; 3];

#[inline]
fn expand_partitions(
    partitions: &[u8],
    bh: usize,
    bw: usize,
    skips: bool,
    scales: &[f32],
    roles: &mut Vec<u8>,
) -> Result<bool, Error> {
    if !partitions.iter().any(|&part| part != 0) {
        return Ok(false);
    }
    let blocks = bh.checked_mul(bw).ok_or(Error::TooLarge)?;
    roles.clear();
    resize_fallible(roles, blocks, 0u8)?;
    let cols = bw.div_ceil(2);
    for (i, &part) in partitions.iter().enumerate() {
        if part == 0 {
            continue;
        }
        let y = (i / cols) * 2;
        let x = (i % cols) * 2;
        let ch = 2.min(bh - y);
        let cw = 2.min(bw - x);
        let pat = superblock::PARTITIONS[part as usize];
        for yy in 0..ch {
            for xx in 0..cw {
                let role = pat[yy * 2 + xx];
                if role != 0 {
                    let at = (y + yy) * bw + x + xx;
                    if skips && scales.get(at).copied() == Some(0.0) {
                        return Err(Error::Corrupt("V4 merge with bypassed parent"));
                    }
                    roles[at] = role;
                }
            }
        }
    }
    Ok(true)
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_ac_subblocks<C: Fn() -> bool + Sync>(
    p: &LossySetup,
    render: &Reconstruction<'_>,
    settings: &crate::v4::PreparedUnit<'_, '_, C>,
    q: &[i32],
    eobs: &[u8],
    scales: &[f32],
    planes: &mut [f32],
    linear: &mut [f32],
    rgb: &mut [u8],
    rgb_stride: usize,
    (width, height, bw, bh, bps): (usize, usize, usize, usize, usize),
    skips: bool,
    kind: InputKind,
) -> Result<(), Error> {
    settings.visit(|cy, cx, state| {
        let (x, y) = (cx as usize * 2, cy as usize * 2);
        let (cw, ch) = (2.min(bw - x), 2.min(bh - y));
        let mut cell_q = [0i32; 4 * NCH * 64 + 64];
        let mut cell_eobs = [0u8; 4 * NCH];
        let mut cell_scales = [1f32; 4];
        let mut roles = [0u8; 4];
        let codes = state.ac_codes();
        let plans = state.plane_plans();
        for yy in 0..ch {
            for xx in 0..cw {
                let j = yy * 2 + xx;
                let dst = yy * cw + xx;
                let src = (y + yy) * bw + x + xx;
                cell_q[dst * NCH * 64..][..NCH * 64]
                    .copy_from_slice(&q[src * NCH * 64..][..NCH * 64]);
                cell_eobs[dst * NCH..][..NCH].copy_from_slice(&eobs[src * NCH..][..NCH]);
                let base = scales.get(src).copied().unwrap_or(1.0);
                let bypass = skips && base == 0.0;
                cell_scales[dst] = if bypass || codes[j] == 0 {
                    base
                } else {
                    f32::from(codes[j]) / 64.0
                };
                roles[dst] = superblock::PARTITIONS[state.partition() as usize][j];
                if roles[dst] != 0 && bypass {
                    return Err(Error::Corrupt("V4 merge with bypassed parent"));
                }
            }
        }
        if state.partition() != 0 {
            superblock::validate(&roles[..cw * ch], &cell_scales[..cw * ch], cw, skips)?;
        }
        planes.fill(0.0);
        let ps = 32;
        let band = NCH * 8 * ps;
        let mut visited = 0u8;
        for yy in 0..ch {
            for xx in 0..cw {
                let j = yy * 2 + xx;
                let b = yy * cw + xx;
                if visited & (1 << j) != 0 {
                    continue;
                }
                if let Some(shape) = superblock::Shape::from_role(roles[b]) {
                    let tables = p
                        .parameters
                        .merged
                        .as_deref()
                        .ok_or(Error::Corrupt("V4 merge tables missing"))?;
                    let (top, bot) = planes.split_at_mut(band);
                    let mut dst = if yy == 0 {
                        superblock::kernel::Bands {
                            top,
                            bot,
                            stride: ps,
                            off: xx * 8,
                        }
                    } else {
                        superblock::kernel::Bands {
                            top: bot,
                            bot: &mut [],
                            stride: ps,
                            off: xx * 8,
                        }
                    };
                    superblock::recon_merged(
                        tables,
                        p.coder,
                        shape,
                        &mut cell_q,
                        &cell_eobs,
                        (yy, xx, cw),
                        cell_scales[b],
                        &mut dst,
                        true,
                    );
                    for dy in 0..shape.ph() {
                        for dx in 0..shape.pw() {
                            visited |= 1 << ((yy + dy) * 2 + xx + dx);
                        }
                    }
                    continue;
                }
                if skips && cell_scales[b] == 0.0 {
                    continue;
                }
                for color in 0..NCH {
                    let spectrum = &cell_q[(b * NCH + color) * 64..][..64];
                    let plan = plans[j * 3 + color];
                    let pixels = inverse_plane(p, color, plan, spectrum, cell_scales[b])?;
                    for py in 0..8 {
                        planes[yy * band + (color * 8 + py) * ps + xx * 8..][..8]
                            .copy_from_slice(&pixels[py * 8..][..8]);
                    }
                }
            }
        }
        let n = (cw * 8).min(width - x * 8);
        let rows = (ch * 8).min(height - y * 8);
        for py in 0..rows {
            let band = py / 8 * band;
            let sy = py % 8;
            let pl = |c: usize| &planes[band + (c * 8 + sy) * ps..];
            let start = (y * 8 + py) * rgb_stride + x * 8 * 3 * bps;
            color_chunk_row(
                render,
                kind,
                kind == InputKind::U16,
                p.parameters.xfer16.as_ref(),
                true,
                pl(0),
                pl(1),
                pl(2),
                linear,
                &mut rgb[start..][..n * 3 * bps],
                n,
            );
        }
        Ok(())
    })
}

fn inverse_plane(
    p: &LossySetup,
    color: usize,
    plan: u8,
    q: &[i32],
    aq: f32,
) -> Result<[f32; 64], Error> {
    let mut pixels = [0f32; 64];
    if plan == 1 {
        let small = p
            .parameters
            .small
            .as_deref()
            .ok_or(Error::Corrupt("V4 small tables missing"))?;
        let dq = aq_dequant(&small[color], Some(aq));
        for i in 0..64 {
            pixels[i] = q[i] as f32 * dq[i];
        }
        small::inverse_ref(&mut pixels);
    } else if plan == 0 {
        let dq = aq_dequant(&p.parameters.dq[color], Some(aq));
        for i in 0..64 {
            pixels[i] = q[i] as f32 * dq[i];
        }
        dct::idct8x8(&mut pixels);
    } else {
        let layout = subblock::Layout::from_byte(plan - 2)?;
        if (layout.samples()..64).any(|k| q[ZIGZAG[k] as usize] != 0) {
            return Err(Error::Corrupt("nonzero unused V4 sampled coefficient"));
        }
        let steps = layout.steps(&p.parameters.steps[color]);
        for i in 0..64 {
            pixels[i] = q[i] as f32 * (steps[i] * if i == 0 { 1.0 } else { aq });
        }
        pixels = layout.inverse(&pixels);
    }
    Ok(pixels)
}
