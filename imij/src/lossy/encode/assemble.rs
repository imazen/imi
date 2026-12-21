//! Partition-map encoding, compact restart-state length checks, V4/V3 container
//! assembly, and seeded-vs-explicit file selection.

use alloc::vec::Vec;
use how_far::Pulse;

use super::nested::EncodedDc;
use super::trellis_stage::AcCoding;
#[cfg(all(feature = "lab", test))]
use crate::ByteReader;
#[cfg(all(feature = "lab", test))]
use crate::lossy::model_candidates;
#[cfg(all(feature = "lab", feature = "std"))]
use crate::lossy::prof;
use crate::lossy::{
    Coded, LossyColor, LossyConfig, LossyEntropy, MapKind, QParams, StripeCoefs, compact, envelope,
    exact, seed_bank,
};
use crate::rans::NL;
use crate::{Error, ImageInfo, Metadata};

/// Output container target for whole-image lossy assembly.
#[derive(Clone, Copy)]
pub(super) enum AssemblyTarget {
    V4 {
        checksum: Option<crate::HashAlgorithm>,
    },
}

/// Encoded per-unit partition maps (superblock merges or joint 4x4+merge maps).
pub(super) struct PartitionMaps {
    pub any_merge: bool,
    pub map_kind: MapKind,
}

/// Summarizes partition map presence across units.
pub(super) fn build_partition_maps(stripes: &[StripeCoefs], sb_on: bool) -> PartitionMaps {
    let any_split = stripes.iter().any(|sc| sc.splits.iter().any(|&v| v != 0));
    let any_merge = sb_on && stripes.iter().any(|sc| sc.modes.iter().any(|&v| v != 0));
    let map_kind = if any_split {
        MapKind::Joint
    } else if any_merge {
        MapKind::Merges
    } else {
        MapKind::None
    };
    PartitionMaps {
        any_merge,
        map_kind,
    }
}

/// Computes total framed bytes of AC records and whether compact rANS restart
/// states reduce total size.
pub(super) fn ac_records_len(
    cfg: &LossyConfig,
    stripes: &[StripeCoefs],
    entropy: LossyEntropy,
    stripe_bytes: &[Vec<u8>],
) -> Result<(u128, bool), Error> {
    let record_len =
        |n: usize| n as u128 + (64 - (n as u64).leading_zeros()).max(1).div_ceil(7) as u128;
    let (mut raw, mut packed) = (0u128, 0u128);
    let pre_tagged = cfg.model_references || cfg.catalog_lab.is_some();
    let compactable = cfg.compact_streams && entropy == LossyEntropy::RunLevel && !pre_tagged;
    let tag_extra = usize::from(entropy == LossyEntropy::RunLevel && !pre_tagged);
    for (bytes, sc) in stripe_bytes.iter().zip(stripes) {
        raw += record_len(bytes.len() + tag_extra);
        if compactable {
            packed += record_len(compact::packed_len(bytes, sc.bw.min(NL))?);
        }
    }
    Ok(if compactable && packed < raw {
        (packed, true)
    } else {
        (raw, false)
    })
}

/// Context shared across seeded and explicit file assembly candidates.
pub(super) struct AssemblyCtx<'a> {
    pub info: &'a ImageInfo,
    pub meta: &'a Metadata,
    pub cfg: &'a LossyConfig,
    pub sb: u32,
    pub gcols: usize,
    pub ng: usize,
    pub color: LossyColor,
    pub scale: [f32; 3],
    pub qp: QParams,
    pub skip_on: bool,
    pub fits16: bool,
    pub dc_rows: usize,
    pub exact: Option<&'a exact::Encoded>,
    pub stripes: &'a [StripeCoefs],
    pub pmaps: &'a PartitionMaps,
    pub alt_stripes: Option<&'a [StripeCoefs]>,
    pub alt_pmaps: Option<&'a PartitionMaps>,
    pub nested_features: crate::parse::header::Features,
}

impl<'a> AssemblyCtx<'a> {
    fn coding_maps(&self, uses_alt: bool) -> (&'a [StripeCoefs], &'a PartitionMaps) {
        if uses_alt {
            (
                self.alt_stripes.unwrap_or(self.stripes),
                self.alt_pmaps.unwrap_or(self.pmaps),
            )
        } else {
            (self.stripes, self.pmaps)
        }
    }
}

type Part<'p> = (&'p [u8], &'p [Vec<u8>]);

/// Assembles one complete V4 lossy file candidate directly from AC, DC, and
/// optional alpha parts under `seed_selection` without V3 framing or map
/// re-decoding.
#[allow(clippy::too_many_arguments)]
fn assemble_v4_file(
    ctx: &AssemblyCtx<'_>,
    entropy: LossyEntropy,
    uses_alt: bool,
    tb: &[u8],
    stripe_bytes: &[Vec<u8>],
    dc_head: &[u8],
    dc_stripes: &[Vec<u8>],
    alpha: Option<(&[u8], &[Vec<u8>])>,
    seed_selection: crate::seeds::Selection,
    checksum: Option<crate::HashAlgorithm>,
) -> Result<Vec<u8>, Error> {
    use crate::parse::header::Feature;
    let cfg = ctx.cfg;
    let (stripes, pmaps) = ctx.coding_maps(uses_alt);
    #[cfg(feature = "lab")]
    if pmaps.map_kind == MapKind::Joint && cfg.lab.small.as_ref().is_some_and(|s| s.int) {
        return Err(Error::Unsupported("experimental integer small transforms"));
    }
    let compact_states = ac_records_len(cfg, stripes, entropy, stripe_bytes)?.1;
    #[cfg(all(feature = "lab", test))]
    let tb = if !cfg.model_references
        && cfg
            .catalog_lab
            .is_some_and(model_candidates::Settings::uses_envelope)
    {
        let mut bundle = ByteReader::new(tb);
        let n = bundle.var_usize()?;
        bundle.bytes(n)?
    } else {
        tb
    };
    let params = envelope::Params {
        scale: ctx.scale,
        qp: ctx.qp,
        entropy,
        seed: seed_selection,
    };
    let converted =
        crate::lossy::v4::convert::assemble_v4_payload(crate::lossy::v4::convert::DirectV4Input {
            info: ctx.info,
            color: ctx.color,
            sb: ctx.sb,
            gcols: ctx.gcols,
            ng: ctx.ng,
            params,
            skip_on: ctx.skip_on,
            fits16: ctx.fits16,
            dc_rows: ctx.dc_rows,
            exact: ctx.exact,
            stripes,
            any_merge: pmaps.any_merge,
            map_kind: pmaps.map_kind,
            tb,
            stripe_bytes,
            dc_head,
            dc_stripes,
            alpha,
            compact_states,
            pre_tagged: !cfg.model_references && cfg.catalog_lab.is_some(),
            model_references: cfg.model_references,
        })?;
    let mut c = cfg.clone();
    c.color = ctx.color;
    let mut features = ctx.nested_features;
    if ctx.exact.is_some() {
        features = features.with(Feature::ExactBlocks);
    }
    if !ctx.fits16 {
        features = features.with(Feature::Samples32);
    }
    if pmaps.any_merge {
        features = features.with(Feature::Superblocks);
    }
    if pmaps.map_kind == MapKind::Joint {
        features = features.with(Feature::SmallTransforms);
    }
    crate::v4::emit::write_v4_image(
        ctx.info,
        ctx.meta,
        crate::Coding::Lossy,
        Some(ctx.color),
        c.decode_speed(),
        features,
        converted,
        &[],
        checksum,
    )
}

fn varint_len(n: usize) -> u128 {
    (64 - (n as u64).leading_zeros()).max(1).div_ceil(7) as u128
}

fn nested_len((head, recs): Part<'_>) -> u128 {
    varint_len(head.len())
        + head.len() as u128
        + recs
            .iter()
            .map(|r| varint_len(r.len()) + r.len() as u128)
            .sum::<u128>()
}

/// The smaller of a nested head's seeded coding `main` and its explicit
/// one, and whether it is the seeded one.
fn choose_part<'p>(main: Part<'p>, explicit: &'p Option<Coded>) -> (Part<'p>, bool) {
    match explicit {
        Some(e) if nested_len(main) < nested_len((&e.0, &e.1)) => (main, true),
        Some(e) => ((&e.0[..], &e.1[..]), false),
        None => (main, false),
    }
}

#[allow(clippy::too_many_arguments)]
fn assemble_candidate(
    ctx: &AssemblyCtx<'_>,
    target: AssemblyTarget,
    entropy: LossyEntropy,
    uses_alt: bool,
    tb: &[u8],
    stripe_bytes: &[Vec<u8>],
    dc_head: &[u8],
    dc_stripes: &[Vec<u8>],
    alpha: Option<(&[u8], &[Vec<u8>])>,
    seed_selection: crate::seeds::Selection,
) -> Result<Vec<u8>, Error> {
    match target {
        AssemblyTarget::V4 { checksum } => assemble_v4_file(
            ctx,
            entropy,
            uses_alt,
            tb,
            stripe_bytes,
            dc_head,
            dc_stripes,
            alpha,
            seed_selection,
            checksum,
        ),
    }
}

/// Chooses the smaller of the seeded and explicit complete files (ties go
/// to explicit, matching `finish_lossy_frame` without seeds byte-for-byte).
#[allow(clippy::too_many_arguments)]
pub(super) fn select_seeded_or_explicit(
    ctx: &AssemblyCtx<'_>,
    codings: &[AcCoding],
    pick: usize,
    pick_explicit: usize,
    dc: &EncodedDc,
    alpha: Option<&(ImageInfo, Vec<u8>, Vec<Vec<u8>>, Option<Coded>)>,
    target: AssemblyTarget,
    pulse: &dyn Pulse,
) -> Result<Vec<u8>, Error> {
    let ac_len = |c: &AcCoding, (tb, recs): Part<'_>| -> Result<u128, Error> {
        let (stripes, _) = ctx.coding_maps(c.uses_alt);
        Ok(varint_len(tb.len())
            + tb.len() as u128
            + ac_records_len(ctx.cfg, stripes, c.entropy, recs)?.0)
    };
    let ac = &codings[pick];
    let (ac_part, ac_seeded) = match &ac.explicit {
        Some(e) if ac_len(ac, (&ac.tb, &ac.records))? < ac_len(ac, (&e.0, &e.1))? => {
            ((&ac.tb[..], &ac.records[..]), true)
        }
        _ => (ac.explicit(), false),
    };
    let (dc_part, dc_seeded) = choose_part((&dc.head, &dc.stripes), &dc.explicit);
    let al = alpha.map(|(_, h, r, e)| choose_part((h, r), e));
    let scope = ((ac_seeded as u8) * crate::seeds::SCOPE_AC)
        | ((dc_seeded as u8) * crate::seeds::SCOPE_DC)
        | ((al.is_some_and(|a| a.1) as u8) * crate::seeds::SCOPE_ALPHA);
    let explicit_file = |c: &AcCoding| {
        let (dh, dr) = dc
            .explicit
            .as_ref()
            .map_or((&dc.head[..], &dc.stripes[..]), |e| (&e.0[..], &e.1[..]));
        let al = alpha.map(|(_, h, r, e)| {
            e.as_ref()
                .map_or((&h[..], &r[..]), |e| (&e.0[..], &e.1[..]))
        });
        let (t, r) = c.explicit();
        assemble_candidate(
            ctx,
            target,
            c.entropy,
            c.uses_alt,
            t,
            r,
            dh,
            dr,
            al,
            crate::seeds::Selection::NONE,
        )
    };
    if scope == 0 && pick == pick_explicit {
        #[cfg(all(feature = "lab", feature = "std"))]
        prof::ac_tables(
            codings[pick_explicit].entropy as u8,
            codings[pick_explicit].explicit().0.len() as u64,
        );
        let out = explicit_file(&codings[pick_explicit])?;
        pulse.check().map_err(|_| Error::Cancelled)?;
        return Ok(out);
    }
    let bank_id = seed_bank(ctx.cfg).map_or(0, |b| b.id);
    let seed_selection = if scope == 0 {
        crate::seeds::Selection::NONE
    } else {
        crate::seeds::Selection::new(bank_id, scope)
    };
    let file = assemble_candidate(
        ctx,
        target,
        ac.entropy,
        ac.uses_alt,
        ac_part.0,
        ac_part.1,
        dc_part.0,
        dc_part.1,
        al.map(|a| a.0),
        seed_selection,
    )?;
    let without = explicit_file(&codings[pick_explicit])?;
    #[cfg(all(feature = "lab", feature = "std"))]
    {
        let (mode, tb) = if file.len() < without.len() {
            (ac.entropy, ac_part.0)
        } else {
            (
                codings[pick_explicit].entropy,
                codings[pick_explicit].explicit().0,
            )
        };
        prof::ac_tables(mode as u8, tb.len() as u64);
    }
    pulse.check().map_err(|_| Error::Cancelled)?;
    Ok(if file.len() < without.len() {
        file
    } else {
        without
    })
}
