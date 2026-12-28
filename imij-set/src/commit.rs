//! Optional `IMIJSET\x03` commit metadata and detached DI signature envelopes.
//!
//! `commit_meta` is stored as a deterministic RFC 8949 CBOR map blob right
//! before the generation's v3 footer and authenticated by `commit_meta_digest`
//! inside the footer. Signatures sign a domain-separated canonical commit
//! statement binding the generation, entry count, algorithm, full-width root
//! digest, previous footer hash-chain digest, and unsigned commit metadata
//! CBOR — with zero cryptographic signature dependencies in `imij-set`.

use crate::wire::bad;
use crate::{Digest, HashAlgorithm, SetResult, Value, trace_io};
use imij::science::{CborEvent, CborLimits, CborMapBuilder, CborReader, CborWriter};
use std::collections::{BTreeMap, BTreeSet};
use std::io;

/// Maximum serialized `commit_meta` blob size (1 MiB, ample for multi-PQ `SLH-DSA` envelopes).
pub(crate) const MAX_COMMIT_META_BYTES: usize = 1024 * 1024;
/// Maximum single detached signature length (64 KiB: covers Ed25519 64 B through SLH-DSA ~50 KiB).
pub(crate) const MAX_SIGNATURE_BYTES: usize = 64 * 1024;
/// Maximum number of detached signatures in one commit envelope.
pub(crate) const MAX_SIGNATURES: usize = 16;
const MAX_AUTHOR_BYTES: usize = 1024;
const MAX_MESSAGE_BYTES: usize = 64 * 1024;
const MAX_SCHEME_BYTES: usize = 64;
const MAX_KEY_ID_BYTES: usize = 128;
const MAX_ATTRS: usize = 256;
const MAX_ATTR_KEY_BYTES: usize = 128;
const MAX_ATTR_VALUE_BYTES: usize = 16 * 1024;

const COMMIT_SIG_DOMAIN: &[u8] = b"IMIJSET/v3/commit-sig\0";
const COMMIT_META_VERSION: u64 = 1;

/// One detached signature stored inside a v3 `commit_meta` envelope.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommitSignature {
    scheme: String,
    key_id: String,
    signature: Vec<u8>,
}

impl CommitSignature {
    /// Construct and validate a detached commit signature.
    pub fn new(
        scheme: impl Into<String>,
        key_id: impl Into<String>,
        signature: Vec<u8>,
    ) -> SetResult<Self> {
        trace_io(|| Self::new_io(scheme.into(), key_id.into(), signature))
    }

    pub(crate) fn new_io(scheme: String, key_id: String, signature: Vec<u8>) -> io::Result<Self> {
        validate_scheme(&scheme)?;
        validate_key_id(&key_id)?;
        if signature.is_empty() || signature.len() > MAX_SIGNATURE_BYTES {
            return Err(bad("commit signature length out of bounds (1..=65536)"));
        }
        Ok(Self {
            scheme,
            key_id,
            signature,
        })
    }

    /// Signature scheme identifier (e.g. `"ed25519"`, `"ml-dsa-65"`, `"slh-dsa-sha2-256f"`).
    pub fn scheme(&self) -> &str {
        &self.scheme
    }

    /// Key identifier or fingerprint.
    pub fn key_id(&self) -> &str {
        &self.key_id
    }

    /// Raw detached signature bytes.
    pub fn signature(&self) -> &[u8] {
        &self.signature
    }
}

fn validate_scheme(scheme: &str) -> io::Result<()> {
    if scheme.is_empty()
        || scheme.len() > MAX_SCHEME_BYTES
        || !scheme.bytes().all(|b| {
            b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'_' | b'-')
        })
    {
        return Err(bad(
            "commit signature scheme must be 1..=64 ASCII bytes matching [a-z0-9._-]",
        ));
    }
    Ok(())
}

fn validate_key_id(key_id: &str) -> io::Result<()> {
    if key_id.trim().is_empty() || key_id.len() > MAX_KEY_ID_BYTES || key_id.contains('\0') {
        return Err(bad("commit signature key_id must be 1..=128 non-NUL bytes"));
    }
    Ok(())
}

/// Application-supplied signer invoked during `Writer::finish` to attach a
/// detached signature to a v3 `commit_meta` envelope.
pub trait CommitSigner: Send + Sync {
    /// Signature scheme identifier (1..=64 ASCII `[a-z0-9._-]`).
    fn scheme(&self) -> &str;
    /// Key identifier or fingerprint (1..=128 non-NUL UTF-8 bytes).
    fn key_id(&self) -> &str;
    /// Produce a detached signature (1..=65536 bytes) over the domain-separated
    /// canonical commit statement (`b"IMIJSET/v3/commit-sig\0"...`).
    fn sign(&self, payload: &[u8]) -> io::Result<Vec<u8>>;
}

/// Application-supplied verifier invoked to authenticate detached commit signatures.
pub trait CommitVerifier: Send + Sync {
    /// Verify the complete set of detached `signatures` (guaranteed non-empty
    /// and deduplicated by `(scheme, key_id)`) over the domain-separated
    /// canonical commit `payload`.
    ///
    /// Receiving the full slice lets implementations enforce hybrid classical +
    /// post-quantum policies or k-of-n quorums so stripping a signature cannot
    /// downgrade verification. Return `Ok(())` only if the signature set
    /// satisfies caller policy.
    fn verify(&self, payload: &[u8], signatures: &[CommitSignature]) -> io::Result<()>;
}

/// Optional per-generation commit metadata stored in an `IMIJSET\x03`
/// `commit_meta` blob.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CommitMetadata {
    timestamp_unix_ms: Option<i64>,
    author: Option<String>,
    message: Option<String>,
    attributes: BTreeMap<String, Value>,
    signatures: Vec<CommitSignature>,
}

impl CommitMetadata {
    /// Create empty commit metadata.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the commit timestamp in Unix epoch milliseconds.
    pub fn with_timestamp_unix_ms(mut self, timestamp_unix_ms: i64) -> Self {
        self.timestamp_unix_ms = Some(timestamp_unix_ms);
        self
    }

    /// Set the commit author string (max 1024 bytes, no NUL).
    pub fn with_author(mut self, author: impl Into<String>) -> SetResult<Self> {
        trace_io(|| {
            let author = author.into();
            if author.len() > MAX_AUTHOR_BYTES || author.contains('\0') {
                return Err(bad("invalid commit author"));
            }
            self.author = Some(author);
            Ok(self)
        })
    }

    /// Set the commit message string (max 64 KiB, no NUL).
    pub fn with_message(mut self, message: impl Into<String>) -> SetResult<Self> {
        trace_io(|| {
            let message = message.into();
            if message.len() > MAX_MESSAGE_BYTES || message.contains('\0') {
                return Err(bad("invalid commit message"));
            }
            self.message = Some(message);
            Ok(self)
        })
    }

    /// Insert a custom typed attribute into commit metadata.
    pub fn with_attribute(mut self, key: impl Into<String>, value: Value) -> SetResult<Self> {
        trace_io(|| {
            let key = key.into();
            validate_attr(&key, &value)?;
            if self.attributes.len() >= MAX_ATTRS && !self.attributes.contains_key(&key) {
                return Err(bad("too many commit metadata attributes"));
            }
            self.attributes.insert(key, value);
            Ok(self)
        })
    }

    /// Return a copy of this metadata without any attached signatures.
    pub fn without_signatures(&self) -> Self {
        Self {
            timestamp_unix_ms: self.timestamp_unix_ms,
            author: self.author.clone(),
            message: self.message.clone(),
            attributes: self.attributes.clone(),
            signatures: Vec::new(),
        }
    }

    /// Commit timestamp in Unix epoch milliseconds, if present.
    pub fn timestamp_unix_ms(&self) -> Option<i64> {
        self.timestamp_unix_ms
    }

    /// Commit author, if present.
    pub fn author(&self) -> Option<&str> {
        self.author.as_deref()
    }

    /// Commit message, if present.
    pub fn message(&self) -> Option<&str> {
        self.message.as_deref()
    }

    /// Custom commit attributes.
    pub fn attributes(&self) -> &BTreeMap<String, Value> {
        &self.attributes
    }

    /// Lookup one custom commit attribute.
    pub fn attribute(&self, key: &str) -> Option<&Value> {
        self.attributes.get(key)
    }

    /// Detached signatures stored in this commit metadata envelope.
    pub fn signatures(&self) -> &[CommitSignature] {
        &self.signatures
    }

    pub(crate) fn push_signature(&mut self, sig: CommitSignature) -> io::Result<()> {
        if self.signatures.len() >= MAX_SIGNATURES {
            return Err(bad("too many commit signatures"));
        }
        if self
            .signatures
            .iter()
            .any(|s| s.scheme == sig.scheme && s.key_id == sig.key_id)
        {
            return Err(bad("duplicate commit signature (scheme, key_id)"));
        }
        self.signatures.push(sig);
        Ok(())
    }

    pub(crate) fn is_empty_unsigned(&self) -> bool {
        self.timestamp_unix_ms.is_none()
            && self.author.is_none()
            && self.message.is_none()
            && self.attributes.is_empty()
    }
}

fn validate_attr(key: &str, value: &Value) -> io::Result<()> {
    if key.trim().is_empty() || key.len() > MAX_ATTR_KEY_BYTES || key.contains('\0') {
        return Err(bad("invalid commit metadata attribute key"));
    }
    match value {
        Value::Text(s) if s.len() > MAX_ATTR_VALUE_BYTES => {
            Err(bad("commit metadata text attribute too large"))
        }
        Value::Bytes(b) if b.len() > MAX_ATTR_VALUE_BYTES => {
            Err(bad("commit metadata bytes attribute too large"))
        }
        Value::Float(f) if !f.is_finite() => {
            Err(bad("commit metadata float attribute must be finite"))
        }
        _ => Ok(()),
    }
}

fn encode_value(w: &mut CborWriter, value: &Value) -> io::Result<()> {
    match value {
        Value::Bool(v) => w.write_bool(*v),
        Value::Unsigned(v) => w.write_unsigned(*v),
        Value::Integer(v) => w.write_i64(*v),
        Value::Float(v) => {
            if !v.is_finite() {
                return Err(bad("commit metadata float must be finite"));
            }
            w.write_f64(*v);
        }
        Value::Text(s) => w.write_text(s),
        Value::Bytes(b) => w.write_bytes(b),
        _ => return Err(bad("unsupported commit metadata attribute value")),
    }
    Ok(())
}

fn cbor_io(err: imij::Error) -> io::Error {
    match err {
        imij::Error::Unsupported(_) => io::Error::new(io::ErrorKind::Unsupported, err),
        _ => io::Error::new(io::ErrorKind::InvalidData, err),
    }
}

/// Encode deterministic RFC 8949 CBOR for `CommitMetadata`, either excluding
/// (`include_signatures = false`) or including (`include_signatures = true`)
/// the `"signatures"` array.
pub(crate) fn encode_commit_cbor(
    meta: &CommitMetadata,
    include_signatures: bool,
) -> io::Result<Vec<u8>> {
    let mut map = CborMapBuilder::with_capacity(6);
    map.insert("v", |w| w.write_unsigned(COMMIT_META_VERSION));
    if let Some(ts) = meta.timestamp_unix_ms {
        map.insert("ts", |w| w.write_i64(ts));
    }
    if let Some(author) = &meta.author {
        if author.len() > MAX_AUTHOR_BYTES || author.contains('\0') {
            return Err(bad("invalid commit author"));
        }
        map.insert("author", |w| w.write_text(author));
    }
    if let Some(message) = &meta.message {
        if message.len() > MAX_MESSAGE_BYTES || message.contains('\0') {
            return Err(bad("invalid commit message"));
        }
        map.insert("message", |w| w.write_text(message));
    }
    if !meta.attributes.is_empty() {
        if meta.attributes.len() > MAX_ATTRS {
            return Err(bad("too many commit metadata attributes"));
        }
        let mut attrs = CborMapBuilder::with_capacity(meta.attributes.len());
        for (k, v) in &meta.attributes {
            validate_attr(k, v)?;
            let mut vw = CborWriter::new();
            encode_value(&mut vw, v)?;
            attrs.insert_raw(k.as_str(), vw.into_bytes());
        }
        let attr_bytes = attrs.into_bytes().map_err(cbor_io)?;
        map.insert_raw("attrs", attr_bytes);
    }
    if include_signatures && !meta.signatures.is_empty() {
        if meta.signatures.len() > MAX_SIGNATURES {
            return Err(bad("too many commit signatures"));
        }
        let mut arr = CborWriter::new();
        arr.write_array_header(meta.signatures.len());
        for sig in &meta.signatures {
            validate_scheme(&sig.scheme)?;
            validate_key_id(&sig.key_id)?;
            if sig.signature.is_empty() || sig.signature.len() > MAX_SIGNATURE_BYTES {
                return Err(bad("commit signature length out of bounds"));
            }
            let mut smap = CborMapBuilder::with_capacity(3);
            smap.insert("key_id", |w| w.write_text(&sig.key_id));
            smap.insert("scheme", |w| w.write_text(&sig.scheme));
            smap.insert("sig", |w| w.write_bytes(&sig.signature));
            smap.finish(&mut arr).map_err(cbor_io)?;
        }
        map.insert_raw("signatures", arr.into_bytes());
    }
    let bytes = map.into_bytes().map_err(cbor_io)?;
    if bytes.len() > MAX_COMMIT_META_BYTES {
        return Err(bad("commit metadata exceeds 1 MiB limit"));
    }
    Ok(bytes)
}

/// Build the domain-separated canonical commit statement signed by [`CommitSigner`]
/// and verified by [`CommitVerifier`].
pub(crate) fn build_signing_payload(
    generation: u64,
    entries: u64,
    algo: HashAlgorithm,
    root_digest: Digest,
    prev_footer_digest: Option<Digest>,
    unsigned_cbor: &[u8],
) -> io::Result<Vec<u8>> {
    let cbor_len =
        u32::try_from(unsigned_cbor.len()).map_err(|_| bad("commit metadata exceeds u32"))?;
    let mut out = Vec::with_capacity(
        COMMIT_SIG_DOMAIN.len()
            + 16
            + 1
            + root_digest.as_bytes().len()
            + 1
            + prev_footer_digest.map_or(0, |d| d.as_bytes().len())
            + 4
            + unsigned_cbor.len(),
    );
    out.extend_from_slice(COMMIT_SIG_DOMAIN);
    out.extend_from_slice(&generation.to_le_bytes());
    out.extend_from_slice(&entries.to_le_bytes());
    out.push(algo.wire());
    out.extend_from_slice(root_digest.as_bytes());
    match prev_footer_digest {
        Some(prev) => {
            out.push(prev.as_bytes().len() as u8);
            out.extend_from_slice(prev.as_bytes());
        }
        None => out.push(0),
    }
    out.extend_from_slice(&cbor_len.to_le_bytes());
    out.extend_from_slice(unsigned_cbor);
    Ok(out)
}

fn cbor_limits() -> CborLimits {
    CborLimits {
        max_bytes: MAX_COMMIT_META_BYTES,
        max_depth: 8,
        max_items: 4096,
        max_string_bytes: MAX_MESSAGE_BYTES.max(MAX_SIGNATURE_BYTES),
    }
}

fn next_event<'a>(r: &mut CborReader<'a>) -> io::Result<CborEvent<'a>> {
    r.next_event()
        .map_err(cbor_io)?
        .ok_or_else(|| bad("truncated commit metadata CBOR"))
}

fn expect_key<'a>(r: &mut CborReader<'a>) -> io::Result<&'a str> {
    match next_event(r)? {
        CborEvent::Key(s) => Ok(s),
        _ => Err(bad("expected CBOR map key in commit metadata")),
    }
}

fn expect_text<'a>(r: &mut CborReader<'a>) -> io::Result<&'a str> {
    match next_event(r)? {
        CborEvent::Text(s) => Ok(s),
        _ => Err(bad("expected CBOR text in commit metadata")),
    }
}

fn f16_bits_to_f64(bits: u16) -> f64 {
    let sign = ((bits >> 15) & 1) as u64;
    let exp = ((bits >> 10) & 0x1f) as i32;
    let frac = (bits & 0x03ff) as u64;
    let f64_bits = if exp == 0 {
        if frac == 0 {
            sign << 63
        } else {
            let mut m = frac;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            (sign << 63) | (((e + 1023) as u64) << 52) | (m << 42)
        }
    } else if exp == 31 {
        (sign << 63) | (0x7ffu64 << 52) | (frac << 42)
    } else {
        (sign << 63) | (((exp - 15 + 1023) as u64) << 52) | (frac << 42)
    };
    f64::from_bits(f64_bits)
}

fn read_value(r: &mut CborReader<'_>) -> io::Result<Value> {
    match next_event(r)? {
        CborEvent::Bool(v) => Ok(Value::Bool(v)),
        CborEvent::Unsigned(v) => Ok(Value::Unsigned(v)),
        CborEvent::Negative(n) => {
            // CBOR negative integer encodes -1 - n.
            let signed = i64::try_from(n)
                .ok()
                .and_then(|v| (-1i64).checked_sub(v))
                .ok_or_else(|| bad("commit metadata negative integer overflow"))?;
            Ok(Value::Integer(signed))
        }
        CborEvent::Float16(bits) => {
            let v = f16_bits_to_f64(bits);
            if !v.is_finite() {
                return Err(bad("commit metadata float must be finite"));
            }
            Ok(Value::Float(v))
        }
        CborEvent::Float32(bits) => {
            let v = f64::from(f32::from_bits(bits));
            if !v.is_finite() {
                return Err(bad("commit metadata float must be finite"));
            }
            Ok(Value::Float(v))
        }
        CborEvent::Float64(bits) => {
            let v = f64::from_bits(bits);
            if !v.is_finite() {
                return Err(bad("commit metadata float must be finite"));
            }
            Ok(Value::Float(v))
        }
        CborEvent::Text(s) => Ok(Value::Text(s.to_owned())),
        CborEvent::Bytes(b) => Ok(Value::Bytes(b.to_vec())),
        _ => Err(bad("unsupported CBOR value in commit metadata attributes")),
    }
}

/// Strictly decode and validate a `commit_meta` deterministic CBOR blob.
pub(crate) fn decode_commit_cbor(bytes: &[u8]) -> io::Result<CommitMetadata> {
    if bytes.is_empty() || bytes.len() > MAX_COMMIT_META_BYTES {
        return Err(bad("commit metadata length out of bounds"));
    }
    let mut r = CborReader::new(bytes, cbor_limits()).map_err(cbor_io)?;
    let CborEvent::Map(top_len) = next_event(&mut r)? else {
        return Err(bad("commit metadata must be a CBOR map"));
    };
    let mut meta = CommitMetadata::default();
    let mut saw_version = false;

    for _ in 0..top_len {
        let key = expect_key(&mut r)?;
        match key {
            "v" => match next_event(&mut r)? {
                CborEvent::Unsigned(COMMIT_META_VERSION) => saw_version = true,
                _ => return Err(bad("unsupported commit metadata version")),
            },
            "ts" => {
                let ts = match next_event(&mut r)? {
                    CborEvent::Unsigned(u) => {
                        i64::try_from(u).map_err(|_| bad("commit timestamp overflow"))?
                    }
                    CborEvent::Negative(n) => i64::try_from(n)
                        .ok()
                        .and_then(|v| (-1i64).checked_sub(v))
                        .ok_or_else(|| bad("commit timestamp overflow"))?,
                    _ => return Err(bad("commit timestamp must be integer")),
                };
                meta.timestamp_unix_ms = Some(ts);
            }
            "author" => {
                let s = expect_text(&mut r)?;
                if s.len() > MAX_AUTHOR_BYTES || s.contains('\0') {
                    return Err(bad("invalid commit author"));
                }
                meta.author = Some(s.to_owned());
            }
            "message" => {
                let s = expect_text(&mut r)?;
                if s.len() > MAX_MESSAGE_BYTES || s.contains('\0') {
                    return Err(bad("invalid commit message"));
                }
                meta.message = Some(s.to_owned());
            }
            "attrs" => {
                let CborEvent::Map(n) = next_event(&mut r)? else {
                    return Err(bad("commit attrs must be a CBOR map"));
                };
                if n == 0 || n > MAX_ATTRS {
                    return Err(bad("commit metadata attrs count out of bounds"));
                }
                for _ in 0..n {
                    let ak = expect_key(&mut r)?.to_owned();
                    let av = read_value(&mut r)?;
                    validate_attr(&ak, &av)?;
                    if meta.attributes.insert(ak, av).is_some() {
                        return Err(bad("duplicate commit metadata attribute"));
                    }
                }
                if !matches!(next_event(&mut r)?, CborEvent::End) {
                    return Err(bad("unterminated commit attrs map"));
                }
            }
            "signatures" => {
                let CborEvent::Array(n) = next_event(&mut r)? else {
                    return Err(bad("commit signatures must be a CBOR array"));
                };
                if n == 0 || n > MAX_SIGNATURES {
                    return Err(bad("commit signatures array count out of bounds"));
                }
                let mut seen_signers: BTreeSet<(String, String)> = BTreeSet::new();
                for _ in 0..n {
                    let CborEvent::Map(fields) = next_event(&mut r)? else {
                        return Err(bad("commit signature entry must be a CBOR map"));
                    };
                    let (mut scheme, mut key_id, mut sig) = (None, None, None);
                    for _ in 0..fields {
                        match expect_key(&mut r)? {
                            "scheme" => scheme = Some(expect_text(&mut r)?.to_owned()),
                            "key_id" => key_id = Some(expect_text(&mut r)?.to_owned()),
                            "sig" => match next_event(&mut r)? {
                                CborEvent::Bytes(b) => sig = Some(b.to_vec()),
                                _ => return Err(bad("commit signature sig must be bytes")),
                            },
                            _ => return Err(bad("unknown key in commit signature map")),
                        }
                    }
                    if !matches!(next_event(&mut r)?, CborEvent::End) {
                        return Err(bad("unterminated commit signature map"));
                    }
                    let entry = CommitSignature::new_io(
                        scheme.ok_or_else(|| bad("missing commit signature scheme"))?,
                        key_id.ok_or_else(|| bad("missing commit signature key_id"))?,
                        sig.ok_or_else(|| bad("missing commit signature bytes"))?,
                    )?;
                    if !seen_signers.insert((entry.scheme.clone(), entry.key_id.clone())) {
                        return Err(bad("duplicate commit signature (scheme, key_id)"));
                    }
                    meta.signatures.push(entry);
                }
                if !matches!(next_event(&mut r)?, CborEvent::End) {
                    return Err(bad("unterminated commit signatures array"));
                }
            }
            _ => return Err(bad("unknown key in commit metadata map")),
        }
    }
    if !matches!(next_event(&mut r)?, CborEvent::End) {
        return Err(bad("unterminated commit metadata map"));
    }
    if r.next_event().map_err(cbor_io)?.is_some() {
        return Err(bad("trailing data in commit metadata CBOR"));
    }
    if !saw_version {
        return Err(bad("missing version in commit metadata"));
    }
    Ok(meta)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_commit_cbor_rejects_empty_attrs_map() {
        // Canonical key order: "v" (1 byte) then "attrs" (5 bytes) -> empty map {}.
        let mut cbor = Vec::new();
        cbor.push(0xa2); // map(2)
        cbor.extend_from_slice(&[0x61, b'v', 0x01]); // "v": 1
        cbor.extend_from_slice(&[0x65, b'a', b't', b't', b'r', b's', 0xa0]); // "attrs": {}
        assert!(decode_commit_cbor(&cbor).is_err());

        // Valid minimal commit metadata roundtrips cleanly.
        let minimal = CommitMetadata::new();
        let encoded = encode_commit_cbor(&minimal, true).unwrap();
        assert_eq!(decode_commit_cbor(&encoded).unwrap(), minimal);
    }
}
