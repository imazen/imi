//! Ignorable header resource hint (`HEADER_RESOURCE_HINT = 8`) and caller security
//! profiles (`SecurityProfile`, `MetadataLimits`) for O(1) metadata bomb admission.

use alloc::vec::Vec;

use crate::{ByteReader, Error, put_varint};

const FLAG_TOTAL_METADATA: u64 = 1 << 0;
const FLAG_MAX_SINGLE_METADATA: u64 = 1 << 1;
const FLAG_MAX_CBOR_DEPTH: u64 = 1 << 2;
const FLAG_PROFILE_TIER: u64 = 1 << 3;
const FLAGS_KNOWN: u64 = 0x0F;

const WEB_COMPACT_MAX_BYTES: u64 = 16 << 20;
const EXTENDED_MAX_BYTES: u64 = 256 << 20;

/// Coarse metadata size tier declared in `HEADER_RESOURCE_HINT = 8`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
#[non_exhaustive]
pub enum ResourceProfileTier {
    /// Ordinary/web-compact metadata (`<= 16 MiB` expanded metadata).
    WebCompact = 0,
    /// Extended metadata (`<= 256 MiB` expanded metadata).
    Extended = 1,
    /// Large scientific/tabular metadata (`> 256 MiB` expanded metadata).
    Large = 2,
}

impl ResourceProfileTier {
    /// Decode wire tier byte (`0..=2`); higher values return `Error::Unsupported`.
    pub const fn from_wire(byte: u8) -> Result<Self, Error> {
        Ok(match byte {
            0 => Self::WebCompact,
            1 => Self::Extended,
            2 => Self::Large,
            _ => return Err(Error::Unsupported("unknown resource hint profile tier")),
        })
    }
}

/// Optional ignorable header record (`HEADER_RESOURCE_HINT = 8`) advertising upfront
/// expanded metadata requirements so decoders can admit or reject in O(1) at header parse.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct ResourceHint {
    total_metadata_raw_bytes: Option<u64>,
    max_single_metadata_raw_bytes: Option<u64>,
    max_cbor_depth: Option<u32>,
    profile_tier: Option<ResourceProfileTier>,
}

impl ResourceHint {
    /// Empty resource hint builder (at least one field must be set before encoding).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            total_metadata_raw_bytes: None,
            max_single_metadata_raw_bytes: None,
            max_cbor_depth: None,
            profile_tier: None,
        }
    }

    /// Declare total expanded metadata/science chunk bytes across the file.
    #[must_use]
    pub const fn with_total_metadata_raw_bytes(mut self, bytes: u64) -> Self {
        self.total_metadata_raw_bytes = Some(bytes);
        self
    }

    /// Declare the largest single expanded metadata chunk byte length.
    #[must_use]
    pub const fn with_max_single_metadata_raw_bytes(mut self, bytes: u64) -> Self {
        self.max_single_metadata_raw_bytes = Some(bytes);
        self
    }

    /// Declare maximum CBOR container nesting depth across `sMDT` CBOR payloads.
    #[must_use]
    pub const fn with_max_cbor_depth(mut self, depth: u32) -> Self {
        self.max_cbor_depth = Some(depth);
        self
    }

    /// Declare the coarse metadata profile tier.
    #[must_use]
    pub const fn with_profile_tier(mut self, tier: ResourceProfileTier) -> Self {
        self.profile_tier = Some(tier);
        self
    }

    /// Whether no fields are set.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.total_metadata_raw_bytes.is_none()
            && self.max_single_metadata_raw_bytes.is_none()
            && self.max_cbor_depth.is_none()
            && self.profile_tier.is_none()
    }

    /// Declared sum of expanded metadata/science chunk bytes, if present.
    #[must_use]
    pub const fn total_metadata_raw_bytes(&self) -> Option<u64> {
        self.total_metadata_raw_bytes
    }

    /// Declared largest single expanded metadata chunk byte length, if present.
    #[must_use]
    pub const fn max_single_metadata_raw_bytes(&self) -> Option<u64> {
        self.max_single_metadata_raw_bytes
    }

    /// Declared maximum CBOR container nesting depth, if present.
    #[must_use]
    pub const fn max_cbor_depth(&self) -> Option<u32> {
        self.max_cbor_depth
    }

    /// Declared profile tier, if present.
    #[must_use]
    pub const fn profile_tier(&self) -> Option<ResourceProfileTier> {
        self.profile_tier
    }

    fn flags(&self) -> u64 {
        let mut f = 0u64;
        if self.total_metadata_raw_bytes.is_some() {
            f |= FLAG_TOTAL_METADATA;
        }
        if self.max_single_metadata_raw_bytes.is_some() {
            f |= FLAG_MAX_SINGLE_METADATA;
        }
        if self.max_cbor_depth.is_some() {
            f |= FLAG_MAX_CBOR_DEPTH;
        }
        if self.profile_tier.is_some() {
            f |= FLAG_PROFILE_TIER;
        }
        f
    }

    /// Encode this record's wire payload.
    #[cfg(feature = "encode")]
    pub(crate) fn encode(&self, out: &mut Vec<u8>) -> Result<(), Error> {
        let flags = self.flags();
        if flags == 0 {
            return Err(Error::InvalidInput("empty resource hint"));
        }
        if let (Some(total), Some(single)) = (
            self.total_metadata_raw_bytes,
            self.max_single_metadata_raw_bytes,
        ) && single > total
        {
            return Err(Error::InvalidInput(
                "resource hint max_single_metadata_raw_bytes exceeds total",
            ));
        }
        put_varint(out, flags);
        if let Some(total) = self.total_metadata_raw_bytes {
            put_varint(out, total);
        }
        if let Some(single) = self.max_single_metadata_raw_bytes {
            put_varint(out, single);
        }
        if let Some(depth) = self.max_cbor_depth {
            put_varint(out, u64::from(depth));
        }
        if let Some(tier) = self.profile_tier {
            out.push(tier as u8);
        }
        Ok(())
    }

    /// Parse and validate a `HEADER_RESOURCE_HINT = 8` record payload.
    pub(crate) fn parse(bytes: &[u8]) -> Result<Self, Error> {
        let mut r = ByteReader::new(bytes);
        let flags = r.varint()?;
        if flags == 0 {
            return Err(Error::Corrupt("empty resource hint"));
        }
        if flags & !FLAGS_KNOWN != 0 {
            return Err(Error::Unsupported("unknown resource hint flags"));
        }
        let total_metadata_raw_bytes = if flags & FLAG_TOTAL_METADATA != 0 {
            Some(r.varint()?)
        } else {
            None
        };
        let max_single_metadata_raw_bytes = if flags & FLAG_MAX_SINGLE_METADATA != 0 {
            Some(r.varint()?)
        } else {
            None
        };
        let max_cbor_depth = if flags & FLAG_MAX_CBOR_DEPTH != 0 {
            let v = r.varint()?;
            Some(
                u32::try_from(v)
                    .map_err(|_| Error::Corrupt("resource hint CBOR depth overflow"))?,
            )
        } else {
            None
        };
        let profile_tier = if flags & FLAG_PROFILE_TIER != 0 {
            Some(ResourceProfileTier::from_wire(r.u8()?)?)
        } else {
            None
        };
        if r.remaining() != 0 {
            return Err(Error::Corrupt("resource hint trailing bytes"));
        }
        if let (Some(total), Some(single)) =
            (total_metadata_raw_bytes, max_single_metadata_raw_bytes)
            && single > total
        {
            return Err(Error::Corrupt(
                "resource hint max_single_metadata_raw_bytes exceeds total",
            ));
        }
        Ok(Self {
            total_metadata_raw_bytes,
            max_single_metadata_raw_bytes,
            max_cbor_depth,
            profile_tier,
        })
    }
}

/// Caller security profile governing metadata/CBOR resource admission.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SecurityProfile {
    /// Safe default for untrusted/web inputs: 16 MiB metadata, CBOR depth 32,
    /// 1M CBOR items, 4 MiB string limit, 100× expansion ratio cap.
    #[default]
    WebUntrusted,
    /// Generous default for local tools and trusted pipelines: 256 MiB metadata,
    /// CBOR depth 128, 100M CBOR items, 256 MiB string limit, no expansion ratio cap.
    LocalTrusted,
    /// Unbounded limits (address-space arithmetic only; trusted inputs).
    Unbounded,
}

impl SecurityProfile {
    /// Resolve this profile to its concrete [`MetadataLimits`].
    #[must_use]
    pub const fn metadata_limits(self) -> MetadataLimits {
        match self {
            Self::WebUntrusted => MetadataLimits {
                max_metadata_bytes: WEB_COMPACT_MAX_BYTES,
                max_single_chunk_bytes: WEB_COMPACT_MAX_BYTES,
                max_cbor_depth: 32,
                max_cbor_items: 1_000_000,
                max_string_bytes: 4 << 20,
                max_expansion_ratio: Some(100),
            },
            Self::LocalTrusted => MetadataLimits {
                max_metadata_bytes: EXTENDED_MAX_BYTES,
                max_single_chunk_bytes: EXTENDED_MAX_BYTES,
                max_cbor_depth: 128,
                max_cbor_items: 100_000_000,
                max_string_bytes: EXTENDED_MAX_BYTES,
                max_expansion_ratio: None,
            },
            Self::Unbounded => MetadataLimits {
                max_metadata_bytes: u64::MAX,
                max_single_chunk_bytes: u64::MAX,
                max_cbor_depth: u32::MAX,
                max_cbor_items: u64::MAX,
                max_string_bytes: u64::MAX,
                max_expansion_ratio: None,
            },
        }
    }
}

/// Caller-configurable metadata and CBOR bomb-protection limits.
/// Exceeding any limit always returns [`Error::TooLarge`], never [`Error::Corrupt`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct MetadataLimits {
    max_metadata_bytes: u64,
    max_single_chunk_bytes: u64,
    max_cbor_depth: u32,
    max_cbor_items: u64,
    max_string_bytes: u64,
    max_expansion_ratio: Option<u32>,
}

impl Default for MetadataLimits {
    fn default() -> Self {
        SecurityProfile::WebUntrusted.metadata_limits()
    }
}

impl MetadataLimits {
    /// Build limits from a [`SecurityProfile`] preset.
    #[must_use]
    pub const fn from_profile(profile: SecurityProfile) -> Self {
        profile.metadata_limits()
    }

    /// Maximum cumulative expanded metadata bytes across the request.
    #[must_use]
    pub const fn with_max_metadata_bytes(mut self, bytes: u64) -> Self {
        self.max_metadata_bytes = bytes;
        self
    }

    /// Maximum expanded byte size of any single metadata chunk.
    #[must_use]
    pub const fn with_max_single_chunk_bytes(mut self, bytes: u64) -> Self {
        self.max_single_chunk_bytes = bytes;
        self
    }

    /// Maximum CBOR container nesting depth.
    #[must_use]
    pub const fn with_max_cbor_depth(mut self, depth: u32) -> Self {
        self.max_cbor_depth = depth;
        self
    }

    /// Maximum CBOR items per payload.
    #[must_use]
    pub const fn with_max_cbor_items(mut self, items: u64) -> Self {
        self.max_cbor_items = items;
        self
    }

    /// Maximum string/byte-string length in structured metadata.
    #[must_use]
    pub const fn with_max_string_bytes(mut self, bytes: u64) -> Self {
        self.max_string_bytes = bytes;
        self
    }

    /// Maximum decompression expansion ratio (`unpacked / compressed`), or `None` to disable.
    #[must_use]
    pub const fn with_max_expansion_ratio(mut self, ratio: Option<u32>) -> Self {
        self.max_expansion_ratio = ratio;
        self
    }

    #[must_use]
    pub const fn max_metadata_bytes(&self) -> u64 {
        self.max_metadata_bytes
    }

    #[must_use]
    pub const fn max_single_chunk_bytes(&self) -> u64 {
        self.max_single_chunk_bytes
    }

    #[must_use]
    pub const fn max_cbor_depth(&self) -> u32 {
        self.max_cbor_depth
    }

    #[must_use]
    pub const fn max_cbor_items(&self) -> u64 {
        self.max_cbor_items
    }

    #[must_use]
    pub const fn max_string_bytes(&self) -> u64 {
        self.max_string_bytes
    }

    #[must_use]
    pub const fn max_expansion_ratio(&self) -> Option<u32> {
        self.max_expansion_ratio
    }

    /// Convert to [`crate::science::CborLimits`], clamping to `usize::MAX`.
    #[must_use]
    pub const fn cbor_limits(&self) -> crate::science::CborLimits {
        crate::science::CborLimits {
            max_bytes: saturate_usize(self.max_single_chunk_bytes),
            max_depth: self.max_cbor_depth as usize,
            max_items: saturate_usize(self.max_cbor_items),
            max_string_bytes: saturate_usize(self.max_string_bytes),
        }
    }

    /// Evaluate a header's [`ResourceHint`] in O(1) before reading or allocating metadata.
    /// Returns [`Error::TooLarge`] on any policy overflow.
    pub const fn admit_hint(&self, hint: &ResourceHint) -> Result<(), Error> {
        if let Some(total) = hint.total_metadata_raw_bytes
            && total > self.max_metadata_bytes
        {
            return Err(Error::TooLarge);
        }
        if let Some(single) = hint.max_single_metadata_raw_bytes
            && single > self.max_single_chunk_bytes
        {
            return Err(Error::TooLarge);
        }
        if let Some(depth) = hint.max_cbor_depth
            && depth > self.max_cbor_depth
        {
            return Err(Error::TooLarge);
        }
        if let Some(tier) = hint.profile_tier {
            match tier {
                ResourceProfileTier::WebCompact => {}
                ResourceProfileTier::Extended => {
                    if self.max_metadata_bytes <= WEB_COMPACT_MAX_BYTES {
                        return Err(Error::TooLarge);
                    }
                }
                ResourceProfileTier::Large => {
                    if self.max_metadata_bytes <= EXTENDED_MAX_BYTES {
                        return Err(Error::TooLarge);
                    }
                }
            }
        }
        Ok(())
    }

    /// Check a single packed chunk's expansion ratio (`unpacked_len` vs `compressed_len`).
    /// Chunks `<= 64 KiB` are exempt from the ratio cap so legitimately repetitive small
    /// metadata (e.g. XMP headers) is never falsely rejected as an expansion bomb.
    pub const fn check_expansion(
        &self,
        compressed_len: usize,
        unpacked_len: usize,
    ) -> Result<(), Error> {
        const RATIO_EXEMPT_FLOOR: usize = 64 * 1024;
        if (unpacked_len as u64) > self.max_single_chunk_bytes {
            return Err(Error::TooLarge);
        }
        if unpacked_len > RATIO_EXEMPT_FLOOR
            && let Some(ratio) = self.max_expansion_ratio
        {
            let denom = if compressed_len == 0 {
                1u128
            } else {
                compressed_len as u128
            };
            let max_allowed = denom.saturating_mul(ratio as u128);
            if (unpacked_len as u128) > max_allowed {
                return Err(Error::TooLarge);
            }
        }
        Ok(())
    }
}

const fn saturate_usize(v: u64) -> usize {
    if v > usize::MAX as u64 {
        usize::MAX
    } else {
        v as usize
    }
}
