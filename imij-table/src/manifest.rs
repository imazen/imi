//! Deterministic CBOR manifest (`imi.tabular.v1`) packed via `metadata_pack`
//! Mode 0/1/2 and deterministic `imij-set` key addressing.

use std::collections::BTreeMap;

use imij::MetadataLimits;
use imij::science::{
    CborEvent, CborMapBuilder, CborReader, CborWriter, pack_metadata, unpack_metadata,
};
use whereat::at;

use crate::error::{TableError, TableResult, from_imij};
use crate::schema::{ColumnType, DictIndex, Field, NullPolicy, ScalarKind, TableSchema, TimeUnit};

/// Reserved archive blob key for a standalone `.imitab` manifest (written last
/// in every write or append segment for 100% streaming O(1-RG) writes).
pub const TABLE_MANIFEST_KEY: u64 = u64::MAX;

/// Archive entry attribute identifying an `imi.tabular.v1` manifest blob.
pub const MANIFEST_ATTR_KEY: &str = "imij.tabular.manifest";

/// Value of [`MANIFEST_ATTR_KEY`] for profile version 1.
pub const MANIFEST_ATTR_VALUE: &str = "imi.tabular.v1";

/// Archive entry attribute naming a table co-located inside an `.imiset` archive.
pub const TABLE_NAME_ATTR_KEY: &str = "imij.tabular.table";

/// Physical column-chunk encoding (`ColChunkMeta.enc`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
#[non_exhaustive]
pub enum ChunkEncoding {
    AllNull = 0,
    ConstantInline = 1,
    ImiScalar = 2,
    ImiBilevel = 3,
    ImiCatgDict = 4,
    ImiPlanarVarByte = 5,
    ImiPlanarMasked = 6,
    ImiPlanarDec128 = 7,
}

impl ChunkEncoding {
    pub fn from_wire(v: u64) -> TableResult<Self> {
        Ok(match v {
            0 => Self::AllNull,
            1 => Self::ConstantInline,
            2 => Self::ImiScalar,
            3 => Self::ImiBilevel,
            4 => Self::ImiCatgDict,
            5 => Self::ImiPlanarVarByte,
            6 => Self::ImiPlanarMasked,
            7 => Self::ImiPlanarDec128,
            _ => {
                return Err(at!(TableError::Unsupported(format!(
                    "unknown column chunk encoding {v}"
                ))));
            }
        })
    }

    #[must_use]
    pub const fn emits_blob(self) -> bool {
        !matches!(self, Self::AllNull | Self::ConstantInline)
    }
}

/// Exact typed scalar value used in zone-map bounds, inline constants, and predicates.
/// Preserves exact `u64` and `i64` precision above `2^53` with zero `f64` rounding.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum ScalarValue {
    Unsigned(u64),
    Signed(i64),
    F16(u16),
    F32(f32),
    F64(f64),
    Bool(bool),
    Utf8(String),
    Bytes(Vec<u8>),
    Dec128(i128),
}

impl ScalarValue {
    pub(crate) fn write_cbor(&self, w: &mut CborWriter) {
        match self {
            Self::Unsigned(v) => w.write_unsigned(*v),
            Self::Signed(v) => w.write_i64(*v),
            Self::F16(bits) => w.write_f16_bits(*bits),
            Self::F32(v) => w.write_f32(*v),
            Self::F64(v) => w.write_f64(*v),
            Self::Bool(v) => w.write_bool(*v),
            Self::Utf8(s) => w.write_text(s),
            Self::Bytes(b) => w.write_bytes(b),
            Self::Dec128(v) => w.write_bytes(&v.to_le_bytes()),
        }
    }

    fn zone_prefix(&self, upper: bool) -> Option<Vec<u8>> {
        let bytes = match self {
            Self::Utf8(s) => s.as_bytes(),
            Self::Bytes(bytes) => bytes.as_slice(),
            _ => return None,
        };
        let mut prefix = bytes[..bytes.len().min(32)].to_vec();
        if upper && bytes.len() > 32 {
            let i = prefix.iter().rposition(|&byte| byte < u8::MAX)?;
            prefix[i] += 1;
            prefix.truncate(i + 1);
        }
        Some(prefix)
    }
}

/// Per-column chunk metadata inside a [`RowGroupMeta`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ColChunkMeta {
    col_id: u16,
    encoding: ChunkEncoding,
    blob_key: Option<u64>,
    fold_width: Option<u32>,
    compressed_bytes: u64,
    raw_bytes: u64,
    nulls: u64,
    nans: Option<u64>,
    distinct: Option<u64>,
    min: Option<ScalarValue>,
    max: Option<ScalarValue>,
    inline_val: Option<ScalarValue>,
}

impl ColChunkMeta {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        col_id: u16,
        encoding: ChunkEncoding,
        blob_key: Option<u64>,
        fold_width: Option<u32>,
        compressed_bytes: u64,
        raw_bytes: u64,
        nulls: u64,
        nans: Option<u64>,
        distinct: Option<u64>,
        min: Option<ScalarValue>,
        max: Option<ScalarValue>,
        inline_val: Option<ScalarValue>,
    ) -> Self {
        Self {
            col_id,
            encoding,
            blob_key,
            fold_width,
            compressed_bytes,
            raw_bytes,
            nulls,
            nans,
            distinct,
            min,
            max,
            inline_val,
        }
    }

    #[must_use]
    pub const fn col_id(&self) -> u16 {
        self.col_id
    }

    #[must_use]
    pub const fn encoding(&self) -> ChunkEncoding {
        self.encoding
    }

    #[must_use]
    pub const fn blob_key(&self) -> Option<u64> {
        self.blob_key
    }

    #[must_use]
    pub const fn fold_width(&self) -> Option<u32> {
        self.fold_width
    }

    #[must_use]
    pub const fn compressed_bytes(&self) -> u64 {
        self.compressed_bytes
    }

    #[must_use]
    pub const fn raw_bytes(&self) -> u64 {
        self.raw_bytes
    }

    #[must_use]
    pub const fn nulls(&self) -> u64 {
        self.nulls
    }

    #[must_use]
    pub const fn nans(&self) -> Option<u64> {
        self.nans
    }

    #[must_use]
    pub const fn distinct(&self) -> Option<u64> {
        self.distinct
    }

    #[must_use]
    pub fn min(&self) -> Option<&ScalarValue> {
        self.min.as_ref()
    }

    #[must_use]
    pub fn max(&self) -> Option<&ScalarValue> {
        self.max.as_ref()
    }

    #[must_use]
    pub fn inline_val(&self) -> Option<&ScalarValue> {
        self.inline_val.as_ref()
    }
}

/// Metadata for one horizontal row group.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct RowGroupMeta {
    id: u32,
    row_offset: u64,
    rows: u64,
    cols: Vec<ColChunkMeta>,
}

impl RowGroupMeta {
    pub(crate) fn new(id: u32, row_offset: u64, rows: u64, mut cols: Vec<ColChunkMeta>) -> Self {
        cols.sort_unstable_by_key(ColChunkMeta::col_id);
        Self {
            id,
            row_offset,
            rows,
            cols,
        }
    }

    #[must_use]
    pub const fn id(&self) -> u32 {
        self.id
    }

    #[must_use]
    pub const fn row_offset(&self) -> u64 {
        self.row_offset
    }

    #[must_use]
    pub const fn rows(&self) -> u64 {
        self.rows
    }

    #[must_use]
    pub fn cols(&self) -> &[ColChunkMeta] {
        &self.cols
    }

    #[must_use]
    pub fn col_by_id(&self, col_id: u16) -> Option<&ColChunkMeta> {
        self.cols
            .binary_search_by_key(&col_id, ColChunkMeta::col_id)
            .ok()
            .map(|i| &self.cols[i])
    }
}

/// Complete `imi.tabular.v1` table manifest.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct TableManifest {
    version: u64,
    key_base: u64,
    total_rows: u64,
    schema: TableSchema,
    meta: BTreeMap<String, String>,
    global_dicts: BTreeMap<u16, u64>,
    row_groups: Vec<RowGroupMeta>,
}

impl TableManifest {
    pub(crate) fn new(key_base: u64, schema: TableSchema, meta: BTreeMap<String, String>) -> Self {
        Self {
            version: 1,
            key_base,
            total_rows: 0,
            schema,
            meta,
            global_dicts: BTreeMap::new(),
            row_groups: Vec::new(),
        }
    }

    pub(crate) fn push_row_group(&mut self, rg: RowGroupMeta) -> TableResult<()> {
        self.total_rows = self
            .total_rows
            .checked_add(rg.rows)
            .ok_or_else(|| at!(TableError::TooLarge("total_rows overflow".into())))?;
        self.row_groups.push(rg);
        Ok(())
    }

    #[must_use]
    pub const fn version(&self) -> u64 {
        self.version
    }

    #[must_use]
    pub const fn key_base(&self) -> u64 {
        self.key_base
    }

    #[must_use]
    pub const fn total_rows(&self) -> u64 {
        self.total_rows
    }

    #[must_use]
    pub fn schema(&self) -> &TableSchema {
        &self.schema
    }

    #[must_use]
    pub fn meta(&self) -> &BTreeMap<String, String> {
        &self.meta
    }

    #[must_use]
    pub fn global_dicts(&self) -> &BTreeMap<u16, u64> {
        &self.global_dicts
    }

    #[must_use]
    pub fn row_groups(&self) -> &[RowGroupMeta] {
        &self.row_groups
    }

    /// Encode this manifest as a `metadata_pack` (Mode 0/1/2) record wrapping
    /// canonical RFC 8949 §4.2.1 deterministic CBOR.
    pub fn encode_packed(&self) -> TableResult<Vec<u8>> {
        let cbor = self.encode_cbor()?;
        pack_metadata(&cbor).map_err(|e| at!(from_imij(e)))
    }

    /// Encode raw canonical RFC 8949 §4.2.1 CBOR bytes.
    pub fn encode_cbor(&self) -> TableResult<Vec<u8>> {
        let mut root = CborMapBuilder::with_capacity(7);
        root.insert("v", |w| w.write_unsigned(self.version));
        if self.key_base != 0 {
            root.insert("kb", |w| w.write_unsigned(self.key_base));
        }
        root.insert("rows", |w| w.write_unsigned(self.total_rows));

        // schema
        let mut schema_w = CborWriter::new();
        schema_w.write_array_header(self.schema.len());
        for f in self.schema.fields() {
            encode_field(f, &mut schema_w)?;
        }
        root.insert_raw("schema", schema_w.into_bytes());

        if !self.meta.is_empty() {
            let mut m = CborMapBuilder::with_capacity(self.meta.len());
            for (k, v) in &self.meta {
                m.insert(k.as_str(), |w| w.write_text(v));
            }
            root.insert_raw("meta", m.into_bytes().map_err(|e| at!(from_imij(e)))?);
        }

        if !self.global_dicts.is_empty() {
            let mut g = CborMapBuilder::with_capacity(self.global_dicts.len());
            for (&col_id, &key) in &self.global_dicts {
                g.insert(col_id.to_string(), |w| w.write_unsigned(key));
            }
            root.insert_raw("gdicts", g.into_bytes().map_err(|e| at!(from_imij(e)))?);
        }

        // rgs
        let mut rgs_w = CborWriter::new();
        rgs_w.write_array_header(self.row_groups.len());
        for rg in &self.row_groups {
            encode_row_group(rg, &mut rgs_w)?;
        }
        root.insert_raw("rgs", rgs_w.into_bytes());

        root.into_bytes().map_err(|e| at!(from_imij(e)))
    }

    /// Unpack and strictly validate a `metadata_pack` manifest blob under
    /// caller [`MetadataLimits`].
    pub fn decode_packed(bytes: &[u8], limits: MetadataLimits) -> TableResult<Self> {
        Self::decode_packed_bounded(bytes, limits, 1_000_000)
    }

    pub(crate) fn decode_packed_bounded(
        bytes: &[u8],
        limits: MetadataLimits,
        max_row_groups: usize,
    ) -> TableResult<Self> {
        let raw = unpack_metadata(bytes, limits).map_err(|e| at!(from_imij(e)))?;
        Self::decode_cbor_bounded(&raw, limits, max_row_groups)
    }

    /// Decode and strictly validate a canonical CBOR manifest payload.
    pub fn decode_cbor(bytes: &[u8], limits: MetadataLimits) -> TableResult<Self> {
        Self::decode_cbor_bounded(bytes, limits, 1_000_000)
    }

    fn decode_cbor_bounded(
        bytes: &[u8],
        limits: MetadataLimits,
        max_row_groups: usize,
    ) -> TableResult<Self> {
        // Canonical key order puts "rgs" before "schema". Validate and skip
        // that array here, then decode one row group at a time with the schema.
        let mut r = manifest_reader(bytes, limits)?;
        let mut top = BTreeMap::new();
        let mut schema = None;
        let mut meta = BTreeMap::new();
        while let Some(key) = map_key(&mut r)? {
            match key {
                "schema" => {
                    let count = array_len(event(&mut r)?)?;
                    if count > usize::from(u16::MAX) {
                        return Err(at!(TableError::TooLarge("too many schema fields".into())));
                    }
                    let mut fields = reserve(count, bytes.len())?;
                    for _ in 0..count {
                        fields.push(decode_field(record(&mut r, true)?)?);
                    }
                    end(&mut r)?;
                    schema = Some(TableSchema::from_fields(fields)?);
                }
                "rgs" => {
                    let value = event(&mut r)?;
                    if array_len(value)? > max_row_groups {
                        return Err(at!(TableError::TooLarge("too many row groups".into())));
                    }
                    skip(&mut r, value)?;
                }
                "meta" => meta = text_map(record(&mut r, false)?)?,
                "gdicts" => {
                    if event(&mut r)? != CborEvent::Map(0) {
                        return Err(at!(TableError::Unsupported(
                            "v1 global dictionaries".into()
                        )));
                    }
                    end(&mut r)?;
                }
                "v" | "kb" | "rows" => {
                    top.insert(key.to_owned(), scalar(event(&mut r)?)?);
                }
                _ => {
                    let value = event(&mut r)?;
                    skip(&mut r, value)?;
                }
            }
        }
        if r.next_event().map_err(|e| at!(from_imij(e)))?.is_some() {
            return Err(at!(TableError::Corrupt(
                "trailing manifest CBOR data".into()
            )));
        }
        let version = req_u64(&mut top, "v")?;
        if version != 1 {
            return Err(at!(TableError::Unsupported(format!(
                "tabular manifest version {version}"
            ))));
        }
        let key_base = opt_u64(&mut top, "kb")?.unwrap_or(0);
        let total_rows = req_u64(&mut top, "rows")?;
        let schema = schema.ok_or_else(|| at!(TableError::Corrupt("missing schema".into())))?;
        let fields: BTreeMap<_, _> = schema.fields().iter().map(|f| (f.id(), f)).collect();

        let mut r = manifest_reader(bytes, limits)?;
        loop {
            let key = map_key(&mut r)?
                .ok_or_else(|| at!(TableError::Corrupt("missing row groups".into())))?;
            if key == "rgs" {
                break;
            }
            let value = event(&mut r)?;
            skip(&mut r, value)?;
        }
        let count = array_len(event(&mut r)?)?;
        let mut row_groups = reserve(count, bytes.len())?;
        let mut sum_rows = 0u64;
        for idx in 0..count {
            let rg = decode_row_group(&mut r, &fields, key_base)?;
            if rg.id as usize != idx || rg.row_offset != sum_rows || rg.rows == 0 {
                return Err(at!(TableError::Corrupt(
                    "row group id, offset or size".into()
                )));
            }
            sum_rows = sum_rows
                .checked_add(rg.rows)
                .ok_or_else(|| at!(TableError::Corrupt("row count overflow".into())))?;
            row_groups.push(rg);
        }
        if sum_rows != total_rows {
            return Err(at!(TableError::Corrupt(format!(
                "manifest rows mismatch: declared {total_rows}, sum of row groups {sum_rows}"
            ))));
        }

        Ok(Self {
            version,
            key_base,
            total_rows,
            schema,
            meta,
            global_dicts: BTreeMap::new(),
            row_groups,
        })
    }
}

/// Compute the deterministic archive blob key for `(key_base, rg_id, col_id)`.
pub fn chunk_key(key_base: u64, rg_id: u32, col_id: u16) -> TableResult<u64> {
    let shift = u64::from(rg_id)
        .checked_add(1)
        .and_then(|v| v.checked_shl(16))
        .ok_or_else(|| at!(TableError::TooLarge("row group key overflow".into())))?;
    key_base
        .checked_add(shift)
        .and_then(|v| v.checked_add(u64::from(col_id)))
        .ok_or_else(|| at!(TableError::TooLarge("chunk key overflow".into())))
}

fn encode_field(f: &Field, out: &mut CborWriter) -> TableResult<()> {
    let mut m = CborMapBuilder::with_capacity(10);
    m.insert("id", |w| w.write_unsigned(u64::from(f.id())));
    m.insert("name", |w| w.write_text(f.name()));
    m.insert("t", |w| w.write_text(f.col_type().tag()));
    if f.is_nullable() {
        m.insert("null", |w| w.write_bool(true));
        let mut np = CborMapBuilder::with_capacity(2);
        match f.null_policy() {
            NullPolicy::Nan => np.insert("k", |w| w.write_text("nan")),
            NullPolicy::FloatBits(bits) => {
                np.insert("k", |w| w.write_text("fbits"));
                np.insert("v", |w| w.write_unsigned(bits));
            }
            NullPolicy::IntSentinelSigned(v) => {
                np.insert("k", |w| w.write_text("int"));
                np.insert("v", |w| w.write_i64(v));
            }
            NullPolicy::IntSentinelUnsigned(v) => {
                np.insert("k", |w| w.write_text("uint"));
                np.insert("v", |w| w.write_unsigned(v));
            }
            NullPolicy::MaskPlane => np.insert("k", |w| w.write_text("mask")),
        }
        m.insert_raw("np", np.into_bytes().map_err(|e| at!(from_imij(e)))?);
    }
    if let Some(u) = f.unit() {
        m.insert("unit", |w| w.write_text(u));
    }
    match f.col_type() {
        ColumnType::Timestamp { tz: Some(tz), .. } => {
            m.insert("tz", |w| w.write_text(tz));
        }
        ColumnType::Decimal64 { precision, scale }
        | ColumnType::Decimal128 { precision, scale } => {
            m.insert("dec", |w| {
                w.write_array_header(2);
                w.write_unsigned(u64::from(*precision));
                w.write_i64(i64::from(*scale));
            });
        }
        ColumnType::FixedBinary { len } => {
            m.insert("len", |w| w.write_unsigned(u64::from(*len)));
        }
        ColumnType::FixedSizeList { item, len } => {
            m.insert("len", |w| w.write_unsigned(u64::from(*len)));
            m.insert("item", |w| w.write_text(item.tag()));
        }
        ColumnType::Dictionary { index, .. } => {
            let tag = match index {
                DictIndex::U8 => "u8",
                DictIndex::U16 => "u16",
                DictIndex::U32 => "u32",
            };
            m.insert("item", |w| w.write_text(tag));
        }
        _ => {}
    }
    if !f.meta().is_empty() {
        let mut am = CborMapBuilder::with_capacity(f.meta().len());
        for (k, v) in f.meta() {
            am.insert(k.as_str(), |w| w.write_text(v));
        }
        m.insert_raw("meta", am.into_bytes().map_err(|e| at!(from_imij(e)))?);
    }
    m.finish(out).map_err(|e| at!(from_imij(e)))
}

fn encode_row_group(rg: &RowGroupMeta, out: &mut CborWriter) -> TableResult<()> {
    let mut m = CborMapBuilder::with_capacity(4);
    m.insert("id", |w| w.write_unsigned(u64::from(rg.id)));
    m.insert("off", |w| w.write_unsigned(rg.row_offset));
    m.insert("rows", |w| w.write_unsigned(rg.rows));
    let mut cw = CborWriter::new();
    cw.write_array_header(rg.cols.len());
    for col in &rg.cols {
        encode_col_chunk(col, &mut cw)?;
    }
    m.insert_raw("cols", cw.into_bytes());
    m.finish(out).map_err(|e| at!(from_imij(e)))
}

fn encode_col_chunk(col: &ColChunkMeta, out: &mut CborWriter) -> TableResult<()> {
    let mut m = CborMapBuilder::with_capacity(12);
    m.insert("id", |w| w.write_unsigned(u64::from(col.col_id)));
    m.insert("enc", |w| w.write_unsigned(u64::from(col.encoding as u8)));
    if let Some(k) = col.blob_key {
        m.insert("k", |w| w.write_unsigned(k));
    }
    if let Some(fw) = col.fold_width {
        m.insert("fw", |w| w.write_unsigned(u64::from(fw)));
    }
    m.insert("cb", |w| w.write_unsigned(col.compressed_bytes));
    m.insert("rb", |w| w.write_unsigned(col.raw_bytes));
    m.insert("nulls", |w| w.write_unsigned(col.nulls));
    if let Some(nans) = col.nans {
        m.insert("nans", |w| w.write_unsigned(nans));
    }
    if let Some(dist) = col.distinct {
        m.insert("dist", |w| w.write_unsigned(dist));
    }
    for (key, value, upper) in [("min", &col.min, false), ("max", &col.max, true)] {
        match value {
            Some(value @ (ScalarValue::Utf8(_) | ScalarValue::Bytes(_))) => {
                if let Some(prefix) = value.zone_prefix(upper) {
                    m.insert(key, |w| w.write_bytes(&prefix));
                }
            }
            Some(value) => m.insert(key, |w| value.write_cbor(w)),
            None => {}
        }
    }
    if let Some(val) = &col.inline_val {
        m.insert("val", |w| val.write_cbor(w));
    }
    m.finish(out).map_err(|e| at!(from_imij(e)))
}

// --- Minimal typed CBOR value parser backed strictly by imij::science::CborReader ---

enum CborVal {
    Unsigned(u64),
    Negative(u64),
    Bytes(Vec<u8>),
    Text(String),
    Array(Vec<CborVal>),
    Map(BTreeMap<String, CborVal>),
    Bool(bool),
    Null,
    Float16(u16),
    Float32(u32),
    Float64(u64),
}

fn manifest_reader(bytes: &[u8], limits: MetadataLimits) -> TableResult<CborReader<'_>> {
    let mut limits = limits.cbor_limits();
    limits.max_depth = limits.max_depth.min(16);
    let mut r = CborReader::new(bytes, limits).map_err(|e| at!(from_imij(e)))?;
    if !matches!(event(&mut r)?, CborEvent::Map(_)) {
        return Err(at!(TableError::Corrupt(
            "manifest root must be a map".into()
        )));
    }
    Ok(r)
}

fn event<'a>(r: &mut CborReader<'a>) -> TableResult<CborEvent<'a>> {
    r.next_event()
        .map_err(|e| at!(from_imij(e)))?
        .ok_or_else(|| at!(TableError::Corrupt("unexpected end of manifest".into())))
}

fn map_key<'a>(r: &mut CborReader<'a>) -> TableResult<Option<&'a str>> {
    match event(r)? {
        CborEvent::Key(key) => Ok(Some(key)),
        CborEvent::End => Ok(None),
        _ => Err(at!(TableError::Corrupt("expected manifest map key".into()))),
    }
}

fn end(r: &mut CborReader<'_>) -> TableResult<()> {
    if event(r)? != CborEvent::End {
        return Err(at!(TableError::Corrupt(
            "expected end of manifest container".into()
        )));
    }
    Ok(())
}

fn array_len(value: CborEvent<'_>) -> TableResult<usize> {
    match value {
        CborEvent::Array(count) => Ok(count),
        _ => Err(at!(TableError::Corrupt("expected manifest array".into()))),
    }
}

fn reserve<T>(count: usize, available: usize) -> TableResult<Vec<T>> {
    let mut out = Vec::new();
    // Every item consumes at least one wire byte.
    if count > available || out.try_reserve_exact(count).is_err() {
        return Err(at!(TableError::TooLarge("manifest collection".into())));
    }
    Ok(out)
}

fn skip(r: &mut CborReader<'_>, value: CborEvent<'_>) -> TableResult<()> {
    let mut depth = usize::from(matches!(value, CborEvent::Map(_) | CborEvent::Array(_)));
    while depth != 0 {
        match event(r)? {
            CborEvent::Map(_) | CborEvent::Array(_) => depth += 1,
            CborEvent::End => depth -= 1,
            _ => {}
        }
    }
    Ok(())
}

fn scalar(ev: CborEvent<'_>) -> TableResult<CborVal> {
    Ok(match ev {
        CborEvent::Unsigned(v) => CborVal::Unsigned(v),
        CborEvent::Negative(v) => CborVal::Negative(v),
        CborEvent::Bytes(bytes) => {
            let mut out = reserve(bytes.len(), bytes.len())?;
            out.extend_from_slice(bytes);
            CborVal::Bytes(out)
        }
        CborEvent::Text(text) => {
            let mut out = String::new();
            out.try_reserve_exact(text.len())
                .map_err(|_| at!(TableError::TooLarge("manifest text".into())))?;
            out.push_str(text);
            CborVal::Text(out)
        }
        CborEvent::Bool(v) => CborVal::Bool(v),
        CborEvent::Null => CborVal::Null,
        CborEvent::Float16(v) => CborVal::Float16(v),
        CborEvent::Float32(v) => CborVal::Float32(v),
        CborEvent::Float64(v) => CborVal::Float64(v),
        _ => {
            return Err(at!(TableError::Corrupt(
                "expected scalar manifest value".into()
            )));
        }
    })
}

fn scalar_map(r: &mut CborReader<'_>) -> TableResult<BTreeMap<String, CborVal>> {
    let mut values = BTreeMap::new();
    while let Some(key) = map_key(r)? {
        values.insert(key.to_owned(), scalar(event(r)?)?);
    }
    Ok(values)
}

fn record(r: &mut CborReader<'_>, schema_field: bool) -> TableResult<BTreeMap<String, CborVal>> {
    if !matches!(event(r)?, CborEvent::Map(_)) {
        return Err(at!(TableError::Corrupt("expected manifest record".into())));
    }
    if !schema_field {
        return scalar_map(r);
    }
    let mut values = BTreeMap::new();
    while let Some(key) = map_key(r)? {
        let value = match (key, event(r)?) {
            ("meta" | "np", CborEvent::Map(_)) => CborVal::Map(scalar_map(r)?),
            ("dec", CborEvent::Array(2)) => {
                let pair = vec![scalar(event(r)?)?, scalar(event(r)?)?];
                end(r)?;
                CborVal::Array(pair)
            }
            (_, value) => scalar(value)?,
        };
        values.insert(key.to_owned(), value);
    }
    Ok(values)
}

fn text_map(values: BTreeMap<String, CborVal>) -> TableResult<BTreeMap<String, String>> {
    values
        .into_iter()
        .map(|(key, value)| match value {
            CborVal::Text(text) => Ok((key, text)),
            _ => Err(at!(TableError::Corrupt(
                "user metadata values must be text".into()
            ))),
        })
        .collect()
}

fn cbor_to_i64(v: &CborVal) -> TableResult<i64> {
    match *v {
        CborVal::Unsigned(u) => {
            i64::try_from(u).map_err(|_| at!(TableError::Corrupt("signed integer overflow".into())))
        }
        CborVal::Negative(n) => {
            if n > i64::MAX as u64 {
                return Err(at!(TableError::Corrupt("negative i64 underflow".into())));
            }
            Ok((-1i128 - i128::from(n)) as i64)
        }
        _ => Err(at!(TableError::Corrupt("expected integer".into()))),
    }
}

fn cbor_to_scalar(v: CborVal, col_type: &ColumnType) -> TableResult<ScalarValue> {
    Ok(match (v, col_type) {
        (
            CborVal::Unsigned(u),
            ColumnType::U8 | ColumnType::U16 | ColumnType::U32 | ColumnType::U64,
        ) => ScalarValue::Unsigned(u),
        (
            v @ (CborVal::Unsigned(_) | CborVal::Negative(_)),
            ColumnType::I8
            | ColumnType::I16
            | ColumnType::I32
            | ColumnType::I64
            | ColumnType::Timestamp { .. }
            | ColumnType::Date32
            | ColumnType::Time64 { .. }
            | ColumnType::Duration { .. }
            | ColumnType::Decimal64 { .. },
        ) => ScalarValue::Signed(cbor_to_i64(&v)?),
        (CborVal::Float16(b), ColumnType::F16) => ScalarValue::F16(b),
        (CborVal::Float16(b), ColumnType::F32) => {
            ScalarValue::F32(f32::from_bits(f16_to_f32_bits(b)))
        }
        (CborVal::Float32(b), ColumnType::F32) => ScalarValue::F32(f32::from_bits(b)),
        (CborVal::Float16(b), ColumnType::F64) => {
            ScalarValue::F64(f64::from(f32::from_bits(f16_to_f32_bits(b))))
        }
        (CborVal::Float32(b), ColumnType::F64) => ScalarValue::F64(f64::from(f32::from_bits(b))),
        (CborVal::Float64(b), ColumnType::F64) => ScalarValue::F64(f64::from_bits(b)),
        (CborVal::Bool(b), ColumnType::Bool) => ScalarValue::Bool(b),
        (CborVal::Text(s), _) => ScalarValue::Utf8(s),
        (CborVal::Bytes(b), ColumnType::Decimal128 { .. }) => {
            let arr: [u8; 16] = b
                .try_into()
                .map_err(|_| at!(TableError::Corrupt("dec128 scalar must be 16 bytes".into())))?;
            ScalarValue::Dec128(i128::from_le_bytes(arr))
        }
        (CborVal::Bytes(b), _) => ScalarValue::Bytes(b),
        (CborVal::Unsigned(u), _) => ScalarValue::Unsigned(u),
        (CborVal::Negative(n), _) => ScalarValue::Signed(cbor_to_i64(&CborVal::Negative(n))?),
        (CborVal::Bool(b), _) => ScalarValue::Bool(b),
        (CborVal::Float16(b), _) => ScalarValue::F16(b),
        (CborVal::Float32(b), _) => ScalarValue::F32(f32::from_bits(b)),
        (CborVal::Float64(b), _) => ScalarValue::F64(f64::from_bits(b)),
        _ => return Err(at!(TableError::Corrupt("invalid scalar CBOR value".into()))),
    })
}

pub(crate) fn f16_to_f32_bits(bits: u16) -> u32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);
    if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xff << 23) | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    }
}

fn req_u64(map: &mut BTreeMap<String, CborVal>, key: &str) -> TableResult<u64> {
    match map.remove(key) {
        Some(CborVal::Unsigned(v)) => Ok(v),
        _ => Err(at!(TableError::Corrupt(format!(
            "missing or invalid unsigned field {key:?}"
        )))),
    }
}

fn opt_u64(map: &mut BTreeMap<String, CborVal>, key: &str) -> TableResult<Option<u64>> {
    match map.remove(key) {
        None => Ok(None),
        Some(CborVal::Unsigned(v)) => Ok(Some(v)),
        _ => Err(at!(TableError::Corrupt(format!(
            "invalid unsigned field {key:?}"
        )))),
    }
}

fn req_text(map: &mut BTreeMap<String, CborVal>, key: &str) -> TableResult<String> {
    match map.remove(key) {
        Some(CborVal::Text(s)) => Ok(s),
        _ => Err(at!(TableError::Corrupt(format!(
            "missing or invalid text field {key:?}"
        )))),
    }
}

fn opt_text(map: &mut BTreeMap<String, CborVal>, key: &str) -> TableResult<Option<String>> {
    match map.remove(key) {
        None => Ok(None),
        Some(CborVal::Text(s)) => Ok(Some(s)),
        _ => Err(at!(TableError::Corrupt(format!(
            "invalid text field {key:?}"
        )))),
    }
}

fn req_array(map: &mut BTreeMap<String, CborVal>, key: &str) -> TableResult<Vec<CborVal>> {
    match map.remove(key) {
        Some(CborVal::Array(v)) => Ok(v),
        _ => Err(at!(TableError::Corrupt(format!(
            "missing or invalid array field {key:?}"
        )))),
    }
}

fn decode_field(mut m: BTreeMap<String, CborVal>) -> TableResult<Field> {
    let id = u16::try_from(req_u64(&mut m, "id")?)
        .map_err(|_| at!(TableError::Corrupt("column id overflow".into())))?;
    let name = req_text(&mut m, "name")?;
    let t = req_text(&mut m, "t")?;
    let tz = opt_text(&mut m, "tz")?;
    let col_type = match t.as_str() {
        "u8" => ColumnType::U8,
        "u16" => ColumnType::U16,
        "u32" => ColumnType::U32,
        "u64" => ColumnType::U64,
        "i8" => ColumnType::I8,
        "i16" => ColumnType::I16,
        "i32" => ColumnType::I32,
        "i64" => ColumnType::I64,
        "f16" => ColumnType::F16,
        "f32" => ColumnType::F32,
        "f64" => ColumnType::F64,
        "bool" => ColumnType::Bool,
        "utf8" => ColumnType::Utf8,
        "binary" => ColumnType::Binary,
        "json" => ColumnType::Json,
        "cbor" => ColumnType::Cbor,
        "dict_utf8" | "dict_binary" => {
            let idx = match opt_text(&mut m, "item")?.as_deref() {
                Some("u8") => DictIndex::U8,
                Some("u16") | None => DictIndex::U16,
                Some("u32") => DictIndex::U32,
                Some(other) => {
                    return Err(at!(TableError::Unsupported(format!(
                        "dictionary index {other:?}"
                    ))));
                }
            };
            ColumnType::Dictionary {
                index: idx,
                binary: t == "dict_binary",
            }
        }
        "ts_s" => ColumnType::Timestamp {
            unit: TimeUnit::Seconds,
            tz,
        },
        "ts_ms" => ColumnType::Timestamp {
            unit: TimeUnit::Millis,
            tz,
        },
        "ts_us" => ColumnType::Timestamp {
            unit: TimeUnit::Micros,
            tz,
        },
        "ts_ns" => ColumnType::Timestamp {
            unit: TimeUnit::Nanos,
            tz,
        },
        "date32" => ColumnType::Date32,
        "time64_us" => ColumnType::Time64 {
            unit: TimeUnit::Micros,
        },
        "time64_ns" => ColumnType::Time64 {
            unit: TimeUnit::Nanos,
        },
        "dur_s" => ColumnType::Duration {
            unit: TimeUnit::Seconds,
        },
        "dur_ms" => ColumnType::Duration {
            unit: TimeUnit::Millis,
        },
        "dur_us" => ColumnType::Duration {
            unit: TimeUnit::Micros,
        },
        "dur_ns" => ColumnType::Duration {
            unit: TimeUnit::Nanos,
        },
        "dec64" | "dec128" => {
            let arr = req_array(&mut m, "dec")?;
            if arr.len() != 2 {
                return Err(at!(TableError::Corrupt("dec must have 2 elements".into())));
            }
            let precision = match arr[0] {
                CborVal::Unsigned(p) => u8::try_from(p)
                    .map_err(|_| at!(TableError::Corrupt("decimal precision overflow".into())))?,
                _ => return Err(at!(TableError::Corrupt("invalid decimal precision".into()))),
            };
            let scale = i8::try_from(cbor_to_i64(&arr[1])?)
                .map_err(|_| at!(TableError::Corrupt("decimal scale overflow".into())))?;
            if t == "dec64" {
                ColumnType::Decimal64 { precision, scale }
            } else {
                ColumnType::Decimal128 { precision, scale }
            }
        }
        "uuid" => ColumnType::Uuid,
        "fixed_bin" => {
            let len = u32::try_from(req_u64(&mut m, "len")?)
                .map_err(|_| at!(TableError::Corrupt("fixed_bin len overflow".into())))?;
            ColumnType::FixedBinary { len }
        }
        "fixed_list" => {
            let len = u32::try_from(req_u64(&mut m, "len")?)
                .map_err(|_| at!(TableError::Corrupt("fixed_list len overflow".into())))?;
            let item = ScalarKind::from_tag(&req_text(&mut m, "item")?)?;
            ColumnType::FixedSizeList { item, len }
        }
        other => {
            return Err(at!(TableError::Unsupported(format!(
                "unknown logical column type {other:?}"
            ))));
        }
    };

    let mut field = Field::new(name, col_type).with_id(id);
    let nullable = match m.remove("null") {
        None => false,
        Some(CborVal::Bool(b)) => b,
        _ => return Err(at!(TableError::Corrupt("invalid null flag".into()))),
    };
    if nullable {
        let policy = if let Some(np_val) = m.remove("np") {
            let CborVal::Map(mut np) = np_val else {
                return Err(at!(TableError::Corrupt("np must be map".into())));
            };
            match req_text(&mut np, "k")?.as_str() {
                "nan" => NullPolicy::Nan,
                "fbits" => NullPolicy::FloatBits(req_u64(&mut np, "v")?),
                "int" => {
                    let v = np
                        .remove("v")
                        .ok_or_else(|| at!(TableError::Corrupt("missing int sentinel v".into())))?;
                    NullPolicy::IntSentinelSigned(cbor_to_i64(&v)?)
                }
                "uint" => NullPolicy::IntSentinelUnsigned(req_u64(&mut np, "v")?),
                "mask" => NullPolicy::MaskPlane,
                other => {
                    return Err(at!(TableError::Unsupported(format!(
                        "unknown null policy {other:?}"
                    ))));
                }
            }
        } else {
            field.col_type().default_null_policy()
        };
        field = field.nullable_with(policy);
    }
    if let Some(u) = opt_text(&mut m, "unit")? {
        field = field.with_unit(u);
    }
    if let Some(meta_val) = m.remove("meta") {
        let CborVal::Map(mm) = meta_val else {
            return Err(at!(TableError::Corrupt("field meta must be map".into())));
        };
        for (k, v) in text_map(mm)? {
            field = field.with_attr(k, v);
        }
    }
    Ok(field)
}

fn decode_row_group(
    reader: &mut CborReader<'_>,
    fields: &BTreeMap<u16, &Field>,
    key_base: u64,
) -> TableResult<RowGroupMeta> {
    if !matches!(event(reader)?, CborEvent::Map(_)) {
        return Err(at!(TableError::Corrupt("row group must be map".into())));
    }
    let mut scalars = BTreeMap::new();
    let mut cols = None;
    while let Some(key) = map_key(reader)? {
        if key == "cols" {
            let count = array_len(event(reader)?)?;
            if count != fields.len() {
                return Err(at!(TableError::Corrupt("row group schema coverage".into())));
            }
            let mut records = reserve(count, fields.len())?;
            for _ in 0..count {
                records.push(record(reader, false)?);
            }
            end(reader)?;
            cols = Some(records);
        } else {
            scalars.insert(key.to_owned(), scalar(event(reader)?)?);
        }
    }
    let id = u32::try_from(req_u64(&mut scalars, "id")?)
        .map_err(|_| at!(TableError::Corrupt("rg id overflow".into())))?;
    let row_offset = req_u64(&mut scalars, "off")?;
    let rows = req_u64(&mut scalars, "rows")?;
    let records =
        cols.ok_or_else(|| at!(TableError::Corrupt("missing row group columns".into())))?;
    let mut cols = reserve(records.len(), fields.len())?;
    for record in records {
        let chunk = decode_col_chunk(record, rows, fields)?;
        if let Some(key) = chunk.blob_key
            && key != chunk_key(key_base, id, chunk.col_id)?
        {
            return Err(at!(TableError::Corrupt(
                "non-deterministic chunk key".into()
            )));
        }
        cols.push(chunk);
    }
    let rg = RowGroupMeta::new(id, row_offset, rows, cols);
    if rg
        .cols
        .windows(2)
        .any(|pair| pair[0].col_id == pair[1].col_id)
    {
        return Err(at!(TableError::Corrupt(
            "duplicate row group column id".into()
        )));
    }
    Ok(rg)
}

fn decode_col_chunk(
    mut m: BTreeMap<String, CborVal>,
    rg_rows: u64,
    fields: &BTreeMap<u16, &Field>,
) -> TableResult<ColChunkMeta> {
    let col_id = u16::try_from(req_u64(&mut m, "id")?)
        .map_err(|_| at!(TableError::Corrupt("chunk col_id overflow".into())))?;
    let field = fields.get(&col_id).ok_or_else(|| {
        at!(TableError::Corrupt(format!(
            "unknown chunk col_id {col_id}"
        )))
    })?;
    let encoding = ChunkEncoding::from_wire(req_u64(&mut m, "enc")?)?;
    let blob_key = opt_u64(&mut m, "k")?;
    let fold_width = opt_u64(&mut m, "fw")?
        .map(|v| u32::try_from(v).map_err(|_| at!(TableError::Corrupt("fw overflow".into()))))
        .transpose()?;
    if encoding.emits_blob() {
        if blob_key.is_none() || fold_width.is_none_or(|width| width == 0) {
            return Err(at!(TableError::Corrupt(
                "blob-backed chunk missing k or fw".into()
            )));
        }
    } else if blob_key.is_some() || fold_width.is_some() {
        return Err(at!(TableError::Corrupt(
            "AllNull/ConstantInline chunk must omit k and fw".into()
        )));
    }
    let compressed_bytes = req_u64(&mut m, "cb")?;
    let raw_bytes = req_u64(&mut m, "rb")?;
    let nulls = req_u64(&mut m, "nulls")?;
    if nulls > rg_rows {
        return Err(at!(TableError::Corrupt("nulls exceed rg rows".into())));
    }
    let nans = opt_u64(&mut m, "nans")?;
    let distinct = opt_u64(&mut m, "dist")?;
    let min = m
        .remove("min")
        .map(|v| cbor_to_scalar(v, field.col_type()))
        .transpose()?;
    let max = m
        .remove("max")
        .filter(|v| !matches!(v, CborVal::Bytes(bytes) if bytes.len() == 32 && bytes.iter().all(|&b| b == u8::MAX)))
        .map(|v| cbor_to_scalar(v, field.col_type()))
        .transpose()?;
    let inline_val = m
        .remove("val")
        .map(|v| cbor_to_scalar(v, field.col_type()))
        .transpose()?;
    if encoding == ChunkEncoding::ConstantInline {
        let too_long = matches!(&inline_val, Some(ScalarValue::Utf8(text)) if text.len() > 256)
            || matches!(&inline_val, Some(ScalarValue::Bytes(bytes)) if bytes.len() > 256);
        if inline_val.is_none() || nulls != 0 || too_long {
            return Err(at!(TableError::Corrupt(
                "ConstantInline requires a bounded val and nulls == 0".into()
            )));
        }
    } else if inline_val.is_some() {
        return Err(at!(TableError::Corrupt(
            "val is only valid on ConstantInline".into()
        )));
    }
    Ok(ColChunkMeta {
        col_id,
        encoding,
        blob_key,
        fold_width,
        compressed_bytes,
        raw_bytes,
        nulls,
        nans,
        distinct,
        min,
        max,
        inline_val,
    })
}
