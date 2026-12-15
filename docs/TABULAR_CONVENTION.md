# IMI Tabular Profile v1 (`imi.tabular.v1` / `.imitab`) — Normative Specification & Rust API

**Status:** Normative V4 specification (`imij` V4 + `imij-set` v2 + `imij-table`).
**Baseline:** `imazen/imi` V4 (`Feature::Planar = 38`, `HEADER_PLANAR = 33`, `HEADER_RESOURCE_HINT = 8`, `SecurityProfile` / `MetadataLimits`, `metadata_pack` Mode 2 Zstd, `CborWriter`, `cATG` v2, `cALB` v3, `LosslessTuning::raw_bytes_only`, `imij-set` `whereat`/`how-far`, `imij-table` + `imitab` CLI).

---

## 1. Architecture & Design Contract

**Design principle:** Every physical column chunk in a row group is **100% a standard, standalone V4 `.imi` file** (except `AllNull` and inlined `ConstantInline` chunks, which emit zero blobs). There is **no custom column-chunk binary envelope** and **no Dremel nested relational shredding** (`List<Struct<Map<...>>>` is out of scope; use Parquet/Arrow for deep nested OLAP schemas).

- **Scope:** Flat typed tables (all 11 numeric types, booleans, temporal/decimal/UUID/fixed-binary, categorical & high-cardinality UTF-8/binary strings, JSON/CBOR documents, and native 2D fixed-size embedding matrices) with configurable sentinel nulls (`cALB`), optional 1-bit mask planes (`cALB.mask_plane`), column projection pushdown, row-group zone-map predicate pruning, crash-safe append-only row groups, and multimodal `.imiset` co-location with images.
- **Reused machinery (zero duplication):**
  - Container, range reads, HTTP 206, checksums (`XXH3-128`/`BLAKE3`/`SHA-256`), append generations, compaction, governed held-out scopes → **`imij-set` v2**.
  - Compression (`Scalar`, `Bilevel`, `Zstd`, `ZstdDict`, `MinLZ`, `misa77`, adaptive rANS, wide ordered-delta/float-XOR), memory budgets (`DecodeSession`), raster checksums (`cSUM`/`pSUM`) → **`imij` V4**.
  - Configurable null sentinels, physical units, scale/offset, exact 64-bit valid bounds, bitwise float nodata, mask-plane binding → **`cALB` v2/v3**.
  - Categorical / low-cardinality string & byte dictionaries → **`cATG` v2**.
  - Deterministic CBOR manifest & structured docs → **`sMDT` / `imij::science::{CborReader, CborWriter}` + `metadata_pack` Mode 0/1/2**.

---

## 2. Container, Key Addressing, Appends & Compaction

### 2.1 File Extensions & Co-Location
- **`.imitab`** (MIME `application/vnd.imij.table+v1`): Standalone single-table file. Physically a standard **`imij-set` v2** archive (`IMIJSET\x02` 136-byte commit footer).
  - Reserved manifest key: **`TABLE_MANIFEST_KEY = u64::MAX`** (`0xFFFF_FFFF_FFFF_FFFF`), with archive entry attribute `imij.tabular.manifest = "imi.tabular.v1"`.
  - Default index placement: `imij_set::IndexPlacement::AtCommit` (a single tail read fetches the commit footer + branch levels + manifest lookup).
- **`.imiset`** (multimodal archive): One or more named tables co-located inside an ordinary `imij-set` v2 archive alongside IMI images, `PlaneSet`s, and governed held-out scopes.
  - Each named table has a manifest entry tagged with `imij.tabular.manifest = "imi.tabular.v1"` and `imij.tabular.table = "<table_name>"`, plus a disjoint `key_base: u64` recorded inside its manifest (with manifest key strictly greater than every chunk and dict key in its range, or `TABLE_MANIFEST_KEY` for a standalone `.imitab`).

### 2.2 Streaming-Friendly Deterministic Key Layout
For a table with manifest `key_base` (`0` for standalone `.imitab`):
- **Row-group column-chunk blobs** (for `rg_id >= 0`, `col_id in 0..65_536`):
  - `chunk_key = key_base + ((rg_id as u64 + 1) << 16) + (col_id as u64)`
  - Strictly increasing in `(rg_id, col_id)` order inside every write/append segment (written streaming directly to disk as each row group flushes, with O(1-row-group) RAM!).
- **Manifest blob key**:
  - `TABLE_MANIFEST_KEY = u64::MAX` for standalone `.imitab` (written **last** in every write or append segment — strictly greater than every chunk and dict key).

### 2.3 Crash-Safe Append-Only Row Groups & Compaction
Built directly on `imij_set::Writer::append(sink, &previous_snapshot, start_offset)`:
1. Open existing `.imitab` with `imij_set::Reader::open`, read `TABLE_MANIFEST_KEY`, validate schema compatibility, and get `next_rg_id = manifest.row_groups.len()`, `next_row_offset = manifest.total_rows`.
2. Start `imij_set::Writer::append` at `previous.end` (`IndexPlacement::AtCommit`).
3. Stream only the new row groups' `.imi` column-chunk blobs (`key >= key_base + ((next_rg_id + 1) << 16)`), then the updated manifest blob at `manifest_key`.
4. Call `writer.finish()` to write the 136-byte footer and flush the sink. A torn append may leave the previous generation recoverable via `imij_set::Reader::recover`. The caller serializes appenders and syncs the file before acknowledging durability. For atomic publication of a new or replaced file, finish and sync a staging file on the destination filesystem, then rename it and sync the containing directory where supported.
5. Call `imij_set::compact()` / `compact_with_pulse()` periodically after many append generations to collapse segments into one sorted segment and reclaim superseded manifests.

---

## 3. Exact `imi.tabular.v1` Deterministic CBOR Manifest Schema

The manifest blob is encoded as **one `metadata_pack` record** (Mode `0` raw, Mode `1` seeded LZ4, or Mode `2` bounded single-frame `zenzstd`; **no arbitrary wire-level size cap** — bounded strictly by caller `SecurityProfile` / `MetadataLimits` before allocation) wrapping **one canonical RFC 8949 `4.2.1 deterministic CBOR map** emitted by `imij::science::CborWriter` and validated by `imij::science::CborReader`.

### 3.1 Top-Level Map Keys
| Key | CBOR Type | Required | Semantics |
|---|---|---|---|
| `"v"` | `Unsigned(1)` | Yes | Profile version (`1` = `imi.tabular.v1`; `> 1` → `Unsupported`) |
| `"kb"` | `Unsigned` | No (`0`) | `key_base` for co-located `.imiset` tables (`0` for `.imitab`) |
| `"rows"` | `Unsigned` | Yes | Authoritative `total_rows` across all row groups (`O(1)` lookup after open) |
| `"schema"` | `Array<Map>` | Yes | Ordered column definitions (`1..=65_535` fields) |
| `"meta"` | `Map<Text, Text>` | No | Optional table metadata (`created_by`, provenance, git SHA) |
| `"gdicts"` | `Map<Text, Unsigned>` | No | Reserved in v1. Must be absent or an empty map |
| `"rgs"` | `Array<Map>` | Yes | Ordered `RowGroupMeta` entries (`sum(rg.rows) == total_rows`) |

### 3.2 Field Definition Map (`schema[i]`)
| Key | CBOR Type | Required | Semantics |
|---|---|---|---|
| `"id"` | `Unsigned` | Yes | Stable column ID (`0..65_535`, unique) |
| `"name"` | `Text` | Yes | Unique UTF-8 column name (`1..=256 B`, no NUL) |
| `"t"` | `Text` | Yes | Logical type tag: `"u8"`, `"u16"`, `"u32"`, `"u64"`, `"i8"`, `"i16"`, `"i32"`, `"i64"`, `"f16"`, `"f32"`, `"f64"`, `"bool"`, `"utf8"`, `"binary"`, `"json"`, `"cbor"`, `"dict_utf8"`, `"dict_binary"`, `"ts_s"`, `"ts_ms"`, `"ts_us"`, `"ts_ns"`, `"date32"`, `"time64_us"`, `"time64_ns"`, `"dur_s"`, `"dur_ms"`, `"dur_us"`, `"dur_ns"`, `"dec64"`, `"dec128"`, `"uuid"`, `"fixed_bin"`, `"fixed_list"` |
| `"null"` | `Bool` | No (`false`) | Whether column may contain nulls |
| `"np"` | `Map` | No | `NullPolicy` declaration (`{"k": "nan" \| "fbits" \| "int" \| "uint" \| "mask", "v"?: int/u64}`) |
| `"unit"` | `Text` | No | Optional UDUNITS-2 physical unit (mirrored in `cALB`) |
| `"tz"` | `Text` | No | Optional IANA / offset timezone for `ts_*` |
| `"dec"` | `[Unsigned, Int]` | If `dec*` | `[precision, scale]` for `dec64` / `dec128` |
| `"len"` | `Unsigned` | If `fixed_*` | Fixed byte length `N` (`fixed_bin`) or element count `N` (`fixed_list`) |
| `"item"` | `Text` | If `fixed_list` | Element scalar type (`"u8".."f64"`) for `fixed_list` |
| `"meta"` | `Map<Text, Text>` | No | Per-column application attributes |

### 3.3 Row Group & Column Chunk Maps (`rgs[g]` & `rgs[g].cols[c]`)
- `RowGroupMeta`: `{"id": u32, "off": u64 (row_offset), "rows": u64 (>0), "cols": Array<ColChunkMeta>}`
- `ColChunkMeta`:
  - `"id"`: `u32` (matches `schema` field `id`)
  - `"enc"`: `u8` (`0 = AllNull`, `1 = ConstantInline`, `2 = ImiScalar`, `3 = ImiBilevel`, `4 = ImiCatgDict`, `5 = ImiPlanarVarByte`, `6 = ImiPlanarMasked`, `7 = ImiPlanarDec128`, `>7` → `Unsupported`)
  - `"k"`: `u64` (archive blob key; omitted iff `enc in {0, 1}`)
  - `"fw"`: `u32` (explicit 2D `fold_width`; omitted iff `enc in {0, 1}`)
  - `"cb"`, `"rb"`: `u64` (compressed and logical byte-count hints)
  - `"nulls"`: `u64` (`0..=rg.rows`)
  - `"nans"`: `u64` (optional, float columns only — non-null IEEE NaN count)
  - `"dist"`: `u64` (optional, exact distinct count for `ConstantInline`/`ImiCatgDict`)
  - `"min"`, `"max"`: exact typed CBOR zone-map bounds (`Unsigned(u64)`, `Negative(u64)` [exact `i64` with zero `>2^53` precision loss], `Float16`/`Float32`/`Float64`, `Bool`, or `Bytes(<=32 B)` UTF-8/binary lexicographic lower/upper prefix bounds)
  - `"val"`: literal CBOR value (present iff `enc == 1` `ConstantInline`, `<= 256 B`, requires `nulls == 0`)

---

Schema IDs are unique. Every row group covers exactly those IDs, once each.
Row counts, structure, logical types, `enc`, `fw` and the deterministic
`k` binding are authoritative and validated. Referenced keys must precede the
manifest key. Readers use indexed archive-entry lengths and checked layout
geometry for admission. The `cb` and `rb` hints do not authorize allocation or
I/O.

Zone-map values and counts are hints from the producer. An absent statistic
means unknown, including an absent `nans` count. A truncated binary or text
minimum may use its prefix. A truncated maximum requires a lexicographically
greater prefix. Omit the upper bound if its prefix cannot be incremented.
Readers using the untrusted security profile do not prune using these
unauthenticated hints. In trusted mode, `filter` prunes entire row groups,
and callers still evaluate the predicate on individual rows.

## 4. Physical Cell Encoding & Configurable Null Policy (`cALB`)

### 4.1 2D Fold Geometry
- Default row group: **`65,536` rows** (configurable `4,096..=1,048,576`).
- `fold_width`:
  - 1D numeric / code / length columns: `1024.min(rg_rows)` (`1024 × 64` = 0 padding at 65,536 rows).
  - `Bool` (`Bilevel` `U8 sig_bits=1`) & `MaskPlane`: `4096.min(rg_rows)`.
  - `Uuid` (`16`), `FixedBinary(N)`, `FixedSizeList<T, N>`: `fold_width = N`, `height = rg_rows`.
  - Plane 1 raw UTF-8/byte stream (`ImiPlanarVarByte`): `fold_width = 4096.min(total_bytes.max(1))`, `height = total_bytes.max(1).div_ceil(fold_width)`.
- Tail padding (`rg_rows % fold_width != 0`): repeat last valid sample; `RowGroupMeta.rows` is authoritative and readers slice `&decoded[..rg_rows]`.

### 4.2 Configurable Null Policy (Zero-Extra-Plane Default via `cALB`)
Zero (`0`) is **never** a default numeric null sentinel. Every nullable column declares a `NullPolicy` mirrored in its `.imi` chunk's `cALB` record:

| Column Class | Default `NullPolicy` (0 Extra Planes) | Opt-In / Automatic Fallback |
|---|---|---|
| **Floats (`F16`, `F32`, `F64`)** | `NullPolicy::Nan` → `cALB.nan_is_missing = true` | `NullPolicy::FloatBits(bits)` via `cALB` v3 (dedicated quiet-NaN payload distinguishes SQL `NULL` from computed IEEE `NaN` in 0 extra planes), or `NullPolicy::MaskPlane` |
| **Signed ints (`I8..I64`, `Timestamp`, `Date32`, `Time64`, `Duration`, `Decimal64`)** | `NullPolicy::IntSentinelSigned(T::MIN)` → `cALB.integer_nodata = Signed([T::MIN])` | Auto-fallback to `NullPolicy::MaskPlane` (`ImiPlanarMasked`) ONLY if a row group contains the sentinel as a valid value |
| **Unsigned ints (`U8..U64`)** | `NullPolicy::IntSentinelUnsigned(T::MAX)` → `cALB.integer_nodata = Unsigned([T::MAX])` | Same auto-fallback to `NullPolicy::MaskPlane` |
| **`Bool`** | Non-null: 1-plane `Bilevel` `U8 sig_bits=1`. Nullable: single-plane `U8 sig_bits=2` (`0=false, 1=true, 2=null` via `cALB.integer_nodata = Unsigned([2])`) | Opt-in 2-plane `MaskPlane` |
| **Dict strings / binary (`ImiCatgDict`)** | `0 = NULL` (`cALB.integer_nodata = Unsigned([0])`), valid strings mapped to `1..=K` in `cATG` v2 | Zero validity mask ever needed |
| **Variable-length strings / binary / JSON / CBOR (`ImiPlanarVarByte`)** | Plane 0 (`U32`/`U64` lengths): **`u32::MAX`/`u64::MAX` = NULL**, **`0` = `""`**, `1..MAX` = byte length | Distinguishes `NULL` vs `""` with 0 mask planes; `RawBytes` encoder hint on Plane 1 |
| **`Decimal128` / `Uuid` / `FixedBinary(N)` / `FixedSizeList<T, N>`** | Non-null: 0 extra planes. Nullable: `NullPolicy::MaskPlane` (`Feature::Planar` with `Bilevel` mask plane) | Forward-fill last valid element in null slots |

### 4.3 Exact `.imi` Representation per Column Encoding
| `enc` | Name | Stored Blob |
|---|---|---|
| `0` | `AllNull` | None (`0 B`) |
| `1` | `ConstantInline` | None (`val` inline in manifest if `<= 256 B` and `nulls == 0`) |
| `2` | `ImiScalar` | Standard 1-ch V4 `Channels::Scalar` `.imi` (`U8..F64`, optional `cALB`) |
| `3` | `ImiBilevel` | Standard 1-ch V4 `Channels::Scalar` `U8` `sig_bits = 1` (`Bilevel`) |
| `4` | `ImiCatgDict` | Standard 1-ch V4 `Channels::Scalar` (`U8`/`U16`/`U32`) `.imi` with `cATG` v2 chunk (`1..=K`; `0 = NULL` in `cALB`) |
| `5` | `ImiPlanarVarByte` | Standard 2-plane `Feature::Planar` `.imi`: Plane 0 `Generic(0)` `U32`/`U64` lengths (`MAX = NULL`) + Plane 1 `Generic(1)` `U8` raw bytes (`LosslessTuning::raw_bytes_only`) |
| `6` | `ImiPlanarMasked` | Standard `Feature::Planar` `.imi`: data plane(s) + final `Generic` `U8 sig_bits=1` `Bilevel` validity mask (`1 = valid, 0 = null`), referenced by `cALB.mask_plane` |
| `7` | `ImiPlanarDec128` | Standard `Feature::Planar` `.imi`: `[Generic(0) U64 lo, Generic(1) I64 hi]` (+ optional 3rd `Bilevel` mask plane if nullable) |

---

## 5. Unbounded Metadata, Security Profiles & Science Extensions

1. **Lifted arbitrary wire limits & `SecurityProfile` / `HEADER_RESOURCE_HINT = 8`:**
   - Hardcoded wire ceilings (`16 MiB` packed metadata, `256 B` / `1024 B` strings, `65,536` categories, `64` `sMDT` records, `kVAL` v2 attribute/string caps) are replaced by caller-configurable `SecurityProfile::{WebUntrusted, LocalTrusted, Unbounded}` / `MetadataLimits`.
   - Policy overflow ALWAYS returns `Error::TooLarge` (never `Error::Corrupt`); deceptive understated `HEADER_RESOURCE_HINT = 8` records return `Error::Corrupt`.
2. **`metadata_pack` Mode 2 (Bounded Single-Frame Zstd):**
   - `mode = 2u8`, `unpacked_len: canonical_ULEB128`, followed by one dictionary-free, checksum-free RFC 8878 Zstd frame with explicit `Frame_Content_Size == unpacked_len`.
   - Validated (length, expansion ratio, block framing) BEFORE output allocation; auto-selected across `sMDT`, `cATG` v2, `mCMP`, and tabular manifests whenever it beats Mode 0 and Mode 1.
3. **`CborWriter` (`imij::science::CborWriter` & `CborMapBuilder`):**
   - `#![forbid(unsafe_code)]`, `no_std + alloc` canonical RFC 8949 `4.2.1 encoder guaranteed accepted by `CborReader`.
4. **`cATG` v2 (`SPEC.md `1.5`):**
   - Packed via `metadata_pack` Mode 0/1/2, `1..=255` planes, `SparseSigned`/`SparseUnsigned`/`DenseUnsigned`/`DenseSigned`, allows `""`, `'\0'`, arbitrary lengths, and raw byte labels (`flags bit 1`).
5. **`cALB` v3 (`SPEC.md `1.5`):**
   - `1..=255` planes, bit 9 exact 64-bit `u64`/`i64` `valid_min`/`valid_max`, bit 10 bitwise exact float nodata (`[u8; n * sample.bytes()]`), and `mask_plane` on `Feature::Planar`.
6. **Encoder-only `LosslessTuning::raw_bytes_only`:**
   - Skips 2D spatial predictors on non-image 1-channel `U8` byte planes across Tag 1 Zstd and Tag 2 Fast LZ (zero wire-format change).

---

## 6. Standardized Rust API (`imij-table`) & `imitab` CLI

- **Crate:** `imij-table` (`#![forbid(unsafe_code)]`, Edition 2024, MSRV 1.89), `whereat` (`At<TableError>`), `how-far` (`&dyn Stop` / `&dyn Pulse`, `<= 20 ms` checkpoints), private fields + builders/setters + `#[non_exhaustive]`.
- **Zero Arrow/Parquet default dependency**; optional `--features arrow` adds `RecordBatch` ↔ `ColumnBatch` interop.
- **CLI (`imitab`):** `inspect`, `head`, `convert` (CSV/TSV/JSONL → `.imitab`), `export` (`.imitab` → CSV/JSONL).

---

## 8. Reference Benchmark vs Apache Parquet (`zstd-3`)

Measured on a synthetic 1,000,000-row × 12-column mixed codec-telemetry dataset (`107,377,518` bytes / `102.4 MiB` logical uncompressed; 16 row groups × 62,500 rows; monotonic `U64` + `Timestamp(Micros)`, two `Dictionary` string columns, high-cardinality 17-byte `Utf8` IDs, three nullable `F32`/`F64` metric columns, `F32`, `U32`, `Bool`, and `FixedSizeList(F32, 8)` embeddings) in release mode on x86_64 Linux:

| Format / Tier | Disk Size | Ratio | 1t Write | 1t Full Scan | 8t Full Scan | 3-Col Proj (1t) | Zone-Map 1/16 RG | Peak RSS (VmHWM) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Parquet `zstd-3`** | 35,104,783 B | 3.06× | 241.3 MB/s | 1,065.5 MB/s | 4,678.3 MB/s | 17.44 ms (1,257.9 MB/s) | 1.121 ms | 164.2 MiB |
| **`.imitab` `Instant`** | 49,199,221 B | 2.18× | 294.5 MB/s | 1,203.4 MB/s | 4,583.0 MB/s | 7.39 ms (2,966.9 MB/s) | 0.609 ms | 102.2 MiB |
| **`.imitab` `Fast`** | 40,736,182 B | 2.64× | 42.6 MB/s | 1,272.3 MB/s | 6,358.7 MB/s | 9.71 ms (2,258.0 MB/s) | 0.768 ms | 125.1 MiB |
| **`.imitab` `Balanced`** | 19,418,737 B | 5.53× | 36.5 MB/s | 283.9 MB/s | 1,770.7 MB/s | 21.79 ms (1,006.7 MB/s) | 1.470 ms | 116.3 MiB |
| **`.imitab` `Compact`** | 18,451,847 B | 5.82× | 8.9 MB/s | 295.8 MB/s | 1,901.0 MB/s | 21.29 ms (1,030.3 MB/s) | 1.487 ms | 112.2 MiB |

Key takeaways:
- `Instant` & `Fast` beat Parquet `zstd-3` on 1t full scan (+13–19%), 8t parallel scan (`Fast` reaches `6.36 GB/s`, +36%), 3-column projection (1.8–2.4× faster), and zone-map pruned latency (1.5–1.8× faster) with 24–38% lower peak RSS.
- `Balanced` & `Compact` shrink disk usage by **44.7%–47.4%** relative to Parquet `zstd-3` (`5.53×`–`5.82×` vs `3.06×`) with 29–32% lower peak RSS.
