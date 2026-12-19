# Byte-filtered groups

[Format guide](../../SPEC.md)

## 12. V4 Lossless Filter-Group Coders: Zstd Groups (Tag 1) and Fast-LZ Groups (Tag 2)

This section specifies the two byte-filtered lossless group coders added to V4
standalone numeric payloads: **Tag 1 Zstd filter groups** (features 34–35) and
**Tag 2 Fast-LZ groups** (feature 36). Tag 0 (`adaptive_models`, feature 33,
head presence bit 7) is specified separately under section 2.1. Shared
registries (header feature mask in [SPEC §0.1](primitives.md#01-features) and
numeric setup framing in section 2.1) remain coordinated across all three tags.

All byte and multi-byte sample arithmetic in this section is unsigned wrapping
modulo $2^8$, $2^{16}$, $2^{32}$, or $2^{64}$ unless explicitly stated
otherwise. Multi-byte stored samples use canonical little-endian byte order on
the wire and in pixel hash preimages; floating-point samples (`F16`, `F32`,
`F64`) are preserved bit-for-bit (including `-0.0`, subnormals, `±Inf`, and all
NaN payloads) with zero float loads, conversions, or canonicalization.

### 12.1 Setup, Feature Declarations, and Group Framing (Tags 1 and 2)

#### Outer feature declarations and presence bits

In header version 4 lossless payloads (`coding == 0`), the standalone numeric
head extends the presence `uvarint` ([SPEC §2](lossless.md#2-data-chunk)) with
the following bits for Tags 1 and 2 (bit numbers start at 0):

| Presence bit | Mask | Name | Required outer feature | Meaning |
|---|---|---|---|---|
| 5 | `0x20` | `H_ZSTD_GROUPS` | 34 (`zstd_groups`) | Enables Tag 1 Zstd filter groups. Adds no head field of its own. |
| 6 | `0x40` | `H_ZSTD_DICT` | 35 (`zstd_dict`) | Appends a shared Zstd context blob to setup. Requires bit 5 (`H_ZSTD_GROUPS`). Does not add a coder tag. |
| 8 | `0x100` | `H_FAST_LZ` | 36 (`fast_lz`) | Enables Tag 2 Fast-LZ groups. Adds no head field of its own. |

Presence bit 7 (`0x80`, `H_ADAPTIVE_MODELS`, feature 33) belongs to Tag 0.
Presence bit 2 (`0x04`) is unallocated in standalone V4 setup; presence bit 9
(`0x200`) and higher bits are unallocated (`Unsupported`). Setting any presence bit above bit 1
in a geometry-free nested numeric definition (section 4, lossy DC/alpha/exact)
is `Unsupported`.

The following setup rules are normative:

1. **Feature gating.** Enabling bit 5, 6, or 8 without its corresponding outer
   header feature declaration (34, 35, or 36) is `Corrupt`. Declaring a feature
   in the outer header without setting its presence bit is permitted and does
   not enable the coder, alter setup fields, or add a group tag byte.
2. **Dictionary dependency.** Setting bit 6 (`H_ZSTD_DICT`) with bit 5
   (`H_ZSTD_GROUPS`) clear is `Corrupt`.
3. **Standalone independence.** Setting bit 5 or bit 8 with `H_QUICK_BITS`
   (bit 4) or in a nested payload is `Corrupt`.
4. **Format admission at setup.**
   - Both bit 5 (`H_ZSTD_GROUPS`) and bit 8 (`H_FAST_LZ`) admit the unified
     geometry domain `CH_ALL × S_FAST_LZ`:
     - `CH_ALL` = `{Gray, GrayAlpha, Rgb, Rgba, Cmyk, Oklab, OklabAlpha, Scalar, Perceptual, PerceptualAlpha}` (all 10 channel layouts).
     - `S_FAST_LZ` = `{U8, U16, F16}` in baseline builds; all 11 sample types
       `{U8, U16, F16, I8, I16, U32, I32, F32, U64, I64, F64}` in builds with
       `samples_32` (`extended`).
     - Any format outside the compiled domain is `Corrupt` (or `Unsupported`
       when rejected earlier by outer sample/feature admission).
   - Individual Tag 1 kinds and Tag 2 filters gate strictly on pixel **geometry**
     (channel count `ch`, sample byte width `sb`, alpha presence `has_alpha`,
     and `bpp = ch * sb`) rather than arbitrary color-space exceptions:

| Geometry class | Channel / sample set | Tag 1 Zstd kinds | Tag 2 Fast-LZ filters |
|---|---|---|---|
| `CH_ALL × S_FAST_LZ` | All 10 channels × all compiled samples | `15` (`GenericSplit`), `11` (`TempSub`, inter) | `0` (`RAW`), `23` (`TEMP_SUB`, inter) |
| `CH_ALL × S_NARROW` | All 10 channels × `1B`/`2B` samples | `10` (`S_2B`), `15` | `18` (`PLANAR_PLAIN`) |
| `CH_ALL × S_WIDE` | All 10 channels × `32`/`64`-bit (`extended`) | `15`, `11` (inter) | `13` (`ORDERED_WIDE`), `14` (`PLANAR_WIDE`) |
| `CH_1 × S_1B` / `S_2B` | `{Gray, Scalar}` × `1B` / `2B` | `8` (`S_1B`), `10` (`S_2B`) | `3, 9` (`S_1B`), `6, 12` (`S_2B`) |
| `CH_3 × S_1B` / `S_2B` | `{Rgb, Oklab, Perceptual}` × `1B` / `2B` | `0..=7` (`S_1B`), `10` (`S_2B`) | `1, 7, 17` (`S_1B`), `4, 10` (`S_2B`) |
| `CH_4 × S_1B` / `S_2B` | `{Rgba, Cmyk, OklabAlpha, PerceptualAlpha}` × `1B` / `2B` | `9/1..=3` (`S_1B`), `10` (`S_2B`) | `2, 8` (`S_1B`), `5, 11` (`S_2B`) |
| `CH_4_ALPHA × U8` | `{Rgba, OklabAlpha, PerceptualAlpha}` × `U8` | `9/0` (`OpaqueRgb`) | `20` (`ZSTD_OPAQUE_RGBA_RGB`) |
| `CH_3_4 × S_1B` | 3- or 4-channel × `{U8[, I8]}` | `12` (`TempSubSgPlanar`, inter) | `15, 16, 21`, `24` (inter) |
| `CH_MULTI × S_1B` | `ch >= 2` × `{U8[, I8]}` | `15` (`flags = 1`) | `19` (`ZSTD_RAW_PLANES`) |
| `bpp ∈ {1, 2, 3, 4}` | Any `(ch, sample)` with `ch * sb <= 4` | `13, 14` (`TempSpan8*`, inter) | `22` (`SPAN8_SKIP`), `25, 26` (`TempSpan8*`, inter) |
5. **Interaction with `H_QUICK` (bit 3).**
   - When `H_QUICK == 1` and (`H_ZSTD_GROUPS == 1` or `H_FAST_LZ == 1`): Tag 0
     is removed from the enabled coder set; `Feature::QuickPixels` (feature 22)
     is **not** required; the head omits baseline channel maps, `models_len`,
     and baseline rANS models; `lanes` MUST equal `1` (`Corrupt` otherwise);
     `H_PALETTE` (bit 0) and seed banks are `Corrupt`.
   - When `H_QUICK == 0`: Tag 0 remains enabled alongside Tag 1 and/or Tag 2;
     `lanes ∈ 1..=16`; baseline maps, models, and head records retain their
     [numeric setup](numeric.md#21-numeric-and-quick-setup) and govern Tag 0 groups only. Tag 1 and
     Tag 2 groups always reconstruct native stored samples directly from the
     outer image header's `channels` and `sample` declarations and ignore
     baseline channel maps.
6. **Setup tail order.** Immediately after the numeric head through its optional
   head records (bit 1), append present setup fields in strict order:
   1. If bit 7 (`H_ADAPTIVE_MODELS`) is set: Tag 0 adaptive model table.
   2. If bit 6 (`H_ZSTD_DICT`) is set: `context_len: uvarint`
      (`1 <= context_len <= 65,552`) followed by `context[context_len]`
      (section 12.2.2).
   3. Optional section 6.2 `scoped_checks` suffix.
   Any truncated field, out-of-range length, or trailing bytes inside or after
   these fields is `Corrupt`.
7. **Coding profiles.** `CodingProfile::ExactNumeric` and
   `CodingProfile::Complete` admit all lossless Tag 1 and Tag 2 images.
   `CodingProfile::NarrowStill` admits lossless Tag 1 and Tag 2 images whose
   format is in `{Gray, GrayAlpha, Rgb, Rgba} × {U8, U16, F16}` and refuses
   other formats as `Unsupported`. `CodingProfile::Fixed8x8Photo` refuses all
   lossless images as `Unsupported`.

#### Group framing and coder tag dispatch

Each kind-59 main object body in a V4 standalone numeric payload is:

```text
unit_body := unit_id: uvarint, coder_payload: bytes[...], group_pixel_checks: bytes[fixed]
```

Strip any declared `GroupPixels` check suffix (section 6.2) before parsing
`coder_payload`. Encoded-object check results and object integrity trailers sit
outside `unit_body`. `unit_id` MUST agree with the tile's group schedule; the
clipped group rectangle `(x, y, w, h)` is derived solely from `unit_id` and
setup geometry (`stripe_rows`, `group_cols`, image `width`, `height`).

Reference-group reconstruction (`inter == true`, from a dependent animation
frame with `F_PREVIOUS` set) is admitted for Tag 1 (`H_ZSTD_GROUPS`) and Tag 2
(`H_FAST_LZ`), including hybrid setups combining Tag 0 baseline / `NSum` with
Tag 1 or Tag 2. Tag 0 adaptive models that do not support inter reconstruction
(`ClusteredRes`, `Nctx`) MUST still be rejected as `Unsupported` when
`inter == true`.

When `inter == true`, caller output storage already holds the previous frame's
reconstructed pixels for the clipped group rectangle `(x, y, w, h)` before the
group decoder runs:

- Intra-capable kinds/filters (Tag 1 kinds `0..=10, 15`, Tag 2 filters `0..=22`)
  overwrite every pixel of `(x, y, w, h)` unconditionally without reading the
  reference.
- Inter-only kinds/filters (Tag 1 kinds `11..=14`, Tag 2 filters `23..=26`)
  reconstruct `(x, y, w, h)` in place against the previous frame's pixels
  already in `output` (leaving untouched bytes intact and adding wrapping
  deltas directly onto `output`). If any inter-only kind or filter appears when
  `inter == false`, the decoder MUST reject the group as `Corrupt`.

Let `coder_count = (!H_QUICK) as u8 + H_ZSTD_GROUPS as u8 + H_FAST_LZ as u8`.
(`H_ZSTD_DICT` does not change `coder_count`.)

- **Single coder (`coder_count == 1`):** No coder-tag byte is present.
  `coder_payload` begins immediately with the sole enabled coder's bytes.
- **Multi-coder (`coder_count >= 2`):** `coder_payload` begins with exactly one
  `coder_tag: u8` byte, followed by that coder's bytes, even if every group in
  a tile or image selects the same coder:

| `coder_tag` | Selected coder | Admitted when |
|---|---|---|
| `0` | Baseline V4 numeric / Adaptive rANS | `H_QUICK == 0` |
| `1` | Tag 1 Zstd filter group (section 12.2) | `H_ZSTD_GROUPS == 1` |
| `2` | Tag 2 Fast-LZ group (section 12.3) | `H_FAST_LZ == 1` |
| `3..=255` | Reserved / unassigned | Never (`Corrupt`) |

An empty `coder_payload` when `coder_count >= 2`, a tag for a disabled coder,
or any tag in `3..=255` is `Corrupt`.

#### Thread and group independence

Every Tag 1 and Tag 2 group is completely self-contained:

- Predictor rows, row ring buffers, Zstd/misa77/MinLZ decoder state, and filter
  scratch start fresh at the start of every group. No mutable state flows from
  one group to another.
- When `H_ZSTD_DICT` is set, the parsed `SharedZstdContext` is immutable across
  the entire payload and may be shared read-only by any number of concurrent
  workers.
- Group rectangles never overlap, and inter-only filters read and write ONLY
  bytes inside their own group rectangle `(x, y, w, h)`; decoding groups in any
  spatial tile order or with any worker thread count (`1..N`) MUST produce
  bit-identical pixels on both independent (`inter == false`) and dependent
  (`inter == true`) frames.

---

For the filter layouts follow [Tag 1](zstd.md) or [Tag 2](fast-lz.md).

### 12.4 Resource Limits, Decoder Admission Order, and Error Classes

A conforming decoder MUST enforce admission in the following order so malformed
or oversized inputs fail before allocating unbounded memory or performing
unadmitted work:

1. **Container, header, feature mask, and profile:** validate container framing,
   outer features (`Unsupported` for unknown/uncompiled features), output pixel
   and dimension limits (`TooLarge`), and any requested `CodingProfile`
   (`Unsupported`).
2. **Setup framing and numeric head:** parse `present` (unknown bits →
   `Unsupported`), verify feature declarations, format compatibility,
   standalone/Quick rules, `lanes`, `stripe_rows`, and `group_cols` (`Corrupt`),
   and run `CodingProfile::check_numeric` (`Unsupported`).
3. **Retained setup objects:** if `H_ZSTD_DICT` is set, check
   `1 <= context_len <= 65,552`, admit `context_len + 128` retained working
   bytes against the session budget (`TooLarge` if exceeded), then eagerly
   validate `SharedZstdContext` (`Corrupt` on bad flags/magic/dictionary). Parse
   any optional section 6.2 `scoped_checks` suffix and verify zero trailing
   setup bytes.
4. **Caller output extent:** before decoding into caller storage, verify
   `stride >= w * bpp` and `output.len() >= (h - 1) * stride + w * bpp`
   (`InvalidInput` otherwise).
5. **Group identity and geometry bounds:** check `unit_id` against the tile
   schedule (`Corrupt`), strip any `GroupPixels` check trailer, and verify that
   at least one enabled coder accepts `(w, h, bpp)` (`TooLarge` if none fits).
6. **Per-group working memory and work-unit admission** (performed before
   reading group coder bytes; failure returns `TooLarge`):
   - **Tag 1 `execution_cost(w, h, bpp)`:**
     - `raw = w * h * bpp`
     - `filtered = min(raw + ceil(raw / 2) + 16 * h, 2,093,056)`
     - `working_bytes = 3 * filtered + 2 * w * bpp + 32,768`
     - `work_units = 12 * filtered + 128 + h`
   - **Tag 2 `execution_cost(w, h, bpp)`:**
     - `pixels = w * h * bpp`, `raw = pixels + h`
     - If `bpp ∈ {1, 2}`: `raw = max(raw, pixels + ceil(h / 8) + ceil(h * ceil(w / 8) / 4))`
     - If `bpp == 3`: `raw = max(raw, w * h + ceil(h / 4) + 1 + 768, pixels + ceil(h / 8) + ceil(h * ceil(w / 8) / 4))`
     - If `bpp == 4`: `raw = max(raw, w * h + ceil(h / 4) + 1 + 1024, pixels + ceil(h / 8) + ceil(h * ceil(w / 8) / 4))`
     - `raw = min(raw, 2,093,056)`
     - `codec_scratch = max(1,150,000, 800,000 + raw)` (covers both `misa77`
       Entropy scratch and `MinLZ` SIMD scratch because `codec` is read after
       admission)
     - `working_bytes = raw + 2 * w * bpp + codec_scratch`
     - `work_units = 8 * raw + h + 64`
   - **Multi-coder hybrid rule (Quick and non-Quick unified):** when multiple
     coders are enabled in setup, a group rectangle is admitted if at least one
     enabled coder accepts its geometry (`TooLarge` if none fits). Admit the
     **sum** of `working_bytes` across all enabled coders whose `group_fits`
     holds (accounting for scratch retained across groups on a worker) and the
     **maximum** of `work_units`. At dispatch, each group independently enforces
     its selected coder's own `group_fits` bound (`TooLarge` if that coder's
     bound is exceeded — for example, a Quick Tag 1 + Tag 2 hybrid accepts a
     group rectangle that fits Tag 2's `h * (w * bpp + 1) <= 2,093,056` bound
     but exceeds Tag 1's `h * (w * bpp + 16) <= 2,093,056` bound when coded with
     Tag 2, and rejects it as `TooLarge` if dispatched to Tag 1). Charge upfront
     + per-row work in a single budget update and trim unused per-row credit on
     early failure.
7. **Reference-group admission:** when `inter == true`, Tag 1 (`H_ZSTD_GROUPS`)
   and Tag 2 (`H_FAST_LZ`) are admitted; Tag 0 adaptive model tables whose
   models do not support inter (`ClusteredRes`, `Nctx`) MUST still be rejected
   as `Unsupported`.
8. **Coder-tag dispatch:** implicit when `coder_count == 1`; explicit 1-byte
   tag `0/1/2` when `coder_count >= 2` (missing, disabled, or `>= 3` →
   `Corrupt`).
9. **Pre-allocation codec envelope check & decompression:**
   - Tag 1: read `kind` + kind header; for `C = 1` palettes, reject trailing
     bytes (`Corrupt`) and fill without frame; otherwise validate full single-
     segment Zstd header, `size == S`, envelope cap, and block walk BEFORE
     allocating `data` + `row_ring`, then decompress exact `frame.len()` → `S`
     bytes.
   - Tag 2: read `filter` + `codec`; reject reserved bit `0x80`, unknown codec
     `>= 2`, unknown/uncompiled filter, or format mismatch (`Corrupt`); compute
     `max_cap = min(raw_len, 2,093,056)`; for `misa77`, verify the 8-byte header
     `decompressed_size` BEFORE allocating `raw`; decompress into fallibly
     reserved `raw`, checking exact `input_consumed == payload.len()` and
     `written == expanded_len`.
10. **Filter validation, row-wise inverse, and pixel checks:** validate all
    selector/index/flag/op invariants (`Corrupt`), run row-wise inverse checking
    cooperative cancellation each row (`Cancelled`), and verify any declared
    `GroupPixels`, `TilePixels`, or `pSUM` digests (`Corrupt` on mismatch).

#### Error classes

| Error class | Trigger conditions |
|---|---|
| `Corrupt` | Malformed wire syntax; truncated fields; trailing bytes; noncanonical/overflowing varints; missing declared feature for an enabled presence bit; `H_ZSTD_DICT` without `H_ZSTD_GROUPS`; `H_QUICK_BITS` or incompatible image format with Tag 1 / Tag 2; invalid `lanes`/`stripe_rows`/`group_cols`; invalid `SharedZstdContext` flags/length/magic/dictionary; invalid or disabled group tag (`>= 3`); invalid Tag 1 kind (`>= 16`), subkind, flags, frame header/envelope/block/dict-ID, or trailing frame bytes; invalid Tag 2 filter (`>= 27`, or `13..=14` without `extended`), codec (`>= 2` or bit `0x80`), format mismatch, decompression error, or size mismatch; inter-only Tag 1 kind (`11..=14`) or Tag 2 filter (`23..=26`) when `inter == false`; invalid row modes, row-0 vertical modes, nonzero padding bits, palette index `>= C`, invalid `Span8Skip` row-0 copy/`COPY_UP1`/`COPY_LEFT8`, or invalid `TempSpan8` tail bits / row-0 `COPY_UP1` / exact body length; checksum mismatch. |
| `Unsupported` | Unknown outer feature bits (`>= 39`) or uncompiled feature (e.g., `extended` samples in baseline build); unknown setup presence bits (`2` or `>= 9`); nested numeric definition presence bits `>= 2`; reference-group reconstruction (`inter == true`) on Tag 0 `ClusteredRes`/`Nctx` adaptive models; image outside a requested `CodingProfile`. |
| `TooLarge` | Group geometry outside `group_fits` (`w * h > 524,288`, Tag 1 `h * (w * bpp + 16) > 2,093,056`, or Tag 2 `w * h * bpp + h > 2,093,056`); integer overflow in length calculations; exceeding caller `DecodePolicy` / `Limits` (output, input, working memory, work units, chunks, units) or fallible allocation failure. |
| `InvalidInput` | Caller-supplied output buffer too small or `stride < w * bpp`. |
| `Cancelled` | Cooperative cancellation signal tripped during setup, decompression, or per-row filter inversion. |

---

### 12.5 Conformance Vector Suite (Tags 1 and 2)

The conformance manifests give every vector's identity, size, coverage and
expected pixel digest or error class. Pixel digests are canonical XXH3-128
over tightly packed little-endian sample bytes.

| Scope | Positive vectors | Negative vectors |
|---|---|---|
| Standalone | [112 stills](../../imij/tests/vectors/v4_byte_filters/MANIFEST_POS.tsv) | [104 refusals](../../imij/tests/vectors/v4_byte_filters/MANIFEST_NEG.tsv) |
| Inter-frame | [40 two-frame animations](../../imij/tests/vectors/v4_byte_filters/MANIFEST_INTER_POS.tsv) | [16 refusals](../../imij/tests/vectors/v4_byte_filters/MANIFEST_INTER_NEG.tsv) |

They are embedded via `include_bytes!` and verified in:

- `imij/tests/suite/v4_byte_filter_conformance.rs`: every `archmage` SIMD tier
  permutation (`scalar`, SSE/AVX2/AVX-512, AArch64 NEON, `wasm32-wasip1`
  scalar and `+simd128`), strided sentinel padding, `StreamDecoder`,
  `FrameDecoder`, `CodingProfile`, and `1/2/4/8` worker threads on multi-group
  intra and inter files.
- `imij/tests/v4_byte_filter_spec_oracle/`: an independent clean-room
  decoder implemented strictly from this section (zero shared container, setup,
  framing, or filter code with `imij`), verifying exact pixel XXH3-128 on all
  152 positive vectors (112 standalone + 40 2-frame inter) and exact error-class
  match (`Corrupt`, `Unsupported`, `TooLarge`) on all 120 negative vectors
  (104 standalone + 16 inter).

*Implementer summary — unified MSB-first multi-byte plane ordering across Section 12:*
Every multi-byte byte-split filter in Section 12 places byte planes in
**MSB-first, significance-grouped order** (`byte_{B-1}` down to `byte_0`),
keeping all channels at the same byte significance contiguous:
- Tag 1 kind `10` (`Wide16Split`): `[c0_hi, ..., c_{ch-1}_hi, c0_lo, ..., c_{ch-1}_lo]`, no zigzag.
- Tag 1 kind `15` (`GenericSplit`, `flags ∈ {1, 2}`): `sb * ch` byte planes (`byte_{sb-1}` across `c0..c_{ch-1}` down to `byte_0`), no zigzag.
- Tag 2 filters `4..=6` (`PGD_*16` / `SPLIT16_GRAY`): `[p0_hi, ..., p_{ch-1}_hi, p0_lo, ..., p_{ch-1}_lo]`, no zigzag.
- Tag 2 filters `10..=12`, `18` (16-bit planar): `[p0_hi, ..., p_{ch-1}_hi, p0_lo, ..., p_{ch-1}_lo]`, with `zigzag16`.
- Tag 2 filters `13..=14` (32/64-bit wide): `B` byte planes (`p = 0` is `byte_{B-1}` MSB, ..., `p = B-1` is `byte_0` LSB) over pixel-interleaved words, with total-order bijection and word-width `zigzag`.
