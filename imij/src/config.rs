//! The encoder configuration: one small `Clone + Send + Sync` value that
//! chooses the coding, the effort and what the decoder will see, used
//! directly by the native entry points and as the zencodec
//! [`EncoderConfig`](zencodec::EncoderConfig) of this crate.
//!
//! Expert knobs for the two coders live behind `Option<Box<_>>` in
//! [`LosslessTuning`] and [`LossyTuning`]; an unset box means "derive from
//! effort and decode speed", and the configuration itself stays small
//! enough to live on the stack and copy freely (see `tests::size_budget`).
use crate::lossy::LossyConfig;
use crate::quick::QuickConfig;
use crate::{
    DecodeSpeed, DecoderMemoryLimit, Error, HashAlgorithm, ImageInfo, ImageRef, LossyQuality,
    Metadata, QuickBitSmarts,
};
use alloc::boxed::Box;
use alloc::vec::Vec;
use zencodec::encode::{Fidelity, LossyTarget};
use zenpixels::PixelView;

/// The effort an untouched configuration encodes at.
pub const DEFAULT_EFFORT: f32 = 7.5;

/// Which coder runs, and so what the file holds.
///
/// `Lossless` reproduces every stored sample bit and scales from maximum ratio
/// (`DecodeSpeed::Compact`/`Balanced`) to 1–3.5 GP/s Fast-LZ (`DecodeSpeed::Fast`/
/// `Fastest`). `Quick` is the minimal-analysis, zero-table streaming coder
/// (best for shifted/replicated 16-bit sensors via [`QuickBitSmarts`] or tiny
/// streaming working memory). `Lossy` aims at a [`LossyQuality`] target.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Coder {
    /// The V4 lossless coder (rANS/Zstd/Fast-LZ by [`DecodeSpeed`]). The default.
    Lossless,
    /// Minimal-analysis streaming lossless coder; see [`QuickBitSmarts`].
    Quick(QuickBitSmarts),
    /// The transform coder, aiming at the given quality.
    Lossy(LossyQuality),
}

impl Coder {
    /// `true` for both lossless coders.
    pub const fn is_lossless(self) -> bool {
        !matches!(self, Self::Lossy(_))
    }
}

/// Row-group streaming encode: the image is coded in horizontal groups of
/// `rows` pixel rows, each split into `columns` pixel columns, with the
/// encoder's working memory kept under `max_working_bytes`. Produces the
/// same container as a whole-image encode; a decoder can start on the first
/// group before the last one is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct RowGroups {
    /// Pixel columns per group; `u32::MAX` for the full width.
    pub columns: u32,
    /// Pixel rows per group.
    pub rows: u32,
    /// Encoder working-memory budget per group, in bytes.
    pub max_working_bytes: usize,
}

impl RowGroups {
    pub const fn new(columns: u32, rows: u32, max_working_bytes: usize) -> Self {
        Self {
            columns,
            rows,
            max_working_bytes,
        }
    }
}

/// Encoder settings. `Default` is exact lossless at effort 7.5, the setting
/// every size and speed claim in this repository's benchmarks is made at.
///
/// ```
/// use imij::{ImiEncoderConfig, LossyQuality, DecodeSpeed};
/// let archival = ImiEncoderConfig::lossless();
/// let web = ImiEncoderConfig::lossy(LossyQuality::Ssim2(80.0))
///     .with_decode_speed(DecodeSpeed::Fast);
/// let bulk = ImiEncoderConfig::quick().with_threads(8);
/// # let _ = (archival, web, bulk);
/// ```
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ImiEncoderConfig {
    coder: Coder,
    effort: f32,
    decode_speed: Option<DecodeSpeed>,
    threads: Option<usize>,
    checksum: bool,
    hash: HashAlgorithm,
    column_groups: Option<u32>,
    decoder_memory_limit: Option<DecoderMemoryLimit>,
    row_groups: Option<RowGroups>,
    prefer_streaming: Option<bool>,
    lossless: Option<Box<LosslessTuning>>,
    lossy: Option<Box<LossyTuning>>,
}

impl Default for ImiEncoderConfig {
    fn default() -> Self {
        Self {
            coder: Coder::Lossless,
            effort: DEFAULT_EFFORT,
            decode_speed: None,
            threads: None,
            checksum: false,
            hash: HashAlgorithm::DEFAULT,
            column_groups: None,
            decoder_memory_limit: None,
            row_groups: None,
            prefer_streaming: None,
            lossless: None,
            lossy: None,
        }
    }
}

impl ImiEncoderConfig {
    /// Exact lossless coding (the default).
    pub fn lossless() -> Self {
        Self::default()
    }

    /// Lossy coding aiming at `quality`: a bare `f32` is the quantizer scale
    /// ([`LossyQuality::Scale`]); [`LossyQuality::Ssim2`] and
    /// [`LossyQuality::Butteraugli`] are calibrated metric targets.
    pub fn lossy(quality: impl Into<LossyQuality>) -> Self {
        Self::default().with_quality(quality)
    }

    /// Restricted writer preset for [`crate::v4::CodingProfile::Fixed8x8Photo`].
    /// Supply an RGB8 still. Keep ordinary 8×8 transforms and turn off
    /// exact overlays and activity AQ in the DC raster. Uniform AC scale
    /// and either entropy coder remain available. Changing transform or
    /// coding controls can take the output outside the profile.
    pub fn lossy_fixed_8x8_photo(quality: impl Into<LossyQuality>) -> Self {
        Self::lossy(quality).tune_lossy(|tuning| {
            tuning.channel_layouts = [crate::LossyChannelLayout::default(); 3];
            tuning.exact_blocks = Some(0.0);
            tuning.adaptive_partitions = false;
            tuning.small_transforms = false;
            tuning.aq_gamma = 0.0;
        })
    }

    /// The low-analysis lossless coder without bit analysis.
    pub fn quick() -> Self {
        Self::default().with_coder(Coder::Quick(QuickBitSmarts::Off))
    }

    /// Sets the coder directly.
    pub fn with_coder(mut self, coder: Coder) -> Self {
        self.coder = coder;
        self
    }

    /// Switches to lossy coding at `quality` (see [`Self::lossy`]).
    pub fn with_quality(mut self, quality: impl Into<LossyQuality>) -> Self {
        self.coder = Coder::Lossy(quality.into());
        self
    }

    /// Switches to the quick lossless coder with the given bit analysis.
    pub fn with_quick(mut self, bits: QuickBitSmarts) -> Self {
        self.coder = Coder::Quick(bits);
        self
    }

    /// Encoder work budget, `0..=10` (validated when encoding; default `7.5`).
    ///
    /// Effort never changes lossless samples and is ignored by the quick coder.
    /// For lossy XYB encoding:
    /// - `< 9.0` (including default `7.5`): fixed quantization (for fixed-8x8
    ///   encodes without effort-priced adaptive partitions, decoded samples are
    ///   identical across efforts `< 9.0`); `>= 7.5` searches entropy table
    ///   counts by coded size.
    /// - `9.0`: enables 1-pass AC trellis, open-loop surrounding-block lambda
    ///   AQ, and 2D-MED DC RDO; [`DecodeSpeed::Compact`] also enables full
    ///   adaptive superblock + 4x4 partitions with 9-context partition-map DP.
    /// - `9.5`: fast mid-tier Pareto rung for adaptive partitions (2-pass
    ///   merged trellis + two-pass empirical pilot + closed-loop seam AQ,
    ///   without per-candidate `trellis_select`).
    /// - `10.0`: 2-pass AC trellis + closed-loop seam AQ (plus per-candidate
    ///   `trellis_select` for adaptive partitions) for maximum compression.
    pub fn with_effort(mut self, effort: f32) -> Self {
        self.effort = effort;
        self
    }

    /// Decode-complexity tier (smallest file to fastest decode). `None`
    /// (default) lets the encoder derive the tier from `effort`.
    ///
    /// For lossy encoding:
    /// - [`DecodeSpeed::Compact`]: smallest files — classic superblocks below
    ///   effort `9.0` and full adaptive superblock + 4x4 partitions from
    ///   effort `9.0` onward (any lossy sample type with longer side `>= 128 px`).
    /// - [`DecodeSpeed::Balanced`] / [`DecodeSpeed::Fast`]: fixed 8x8 XYB
    ///   blocks trading a small amount of file size for faster entropy decode.
    /// - [`DecodeSpeed::Fastest`]: skips XYB in favor of [`crate::LossyColor::QYbr`]
    ///   by default on unsigned integer samples (YCoCg-class decode speed with
    ///   near-XYB perceptual fidelity; falls back to XYB on float samples
    ///   unless a color was set explicitly).
    ///
    /// Setting a tier chooses its default lossy color coding (`Fastest` uses
    /// `QYbr`, the others `Xyb`) unless [`LossyTuning::set_color`] /
    /// [`LossyTuning::with_color`] explicitly selects another color
    /// (`LossyColor::Xyb` or `LossyColor::QYbr`).
    ///
    /// For V4 lossless encoding:
    /// - [`DecodeSpeed::Fastest`]: multi-GP/s V4 Tag-2 zero-alloc LZ77 Fast-LZ
    ///   (`Heavy`/`Light`/`UltraFast` by effort on admitted exact formats; falls
    ///   back to fast SIMD Zstd `L1..=L3` + Baseline on non-Tag-2 formats).
    /// - [`DecodeSpeed::Fast`]: ~1+ GP/s V4 Tag-2 entropy-coded Fast-LZ
    ///   (`Compact`/`CompactFast` by effort on admitted exact formats; falls
    ///   back to fast SIMD Zstd `L4..=L6` + Baseline on non-Tag-2 formats).
    /// - [`DecodeSpeed::Balanced`]: balanced 3-way hybrid (`log_m = 9`, `8`
    ///   contexts, full Zstd `L12..=L15` + shared dictionary, Baseline V4).
    /// - [`DecodeSpeed::Compact`]: maximum-ratio 3-way hybrid (`log_m = 9`,
    ///   `16` contexts, full Zstd `L16..=L19` + shared dictionary, Baseline V4).
    ///
    /// The quick coder ignores this setting.
    pub fn with_decode_speed(mut self, speed: impl Into<Option<DecodeSpeed>>) -> Self {
        self.decode_speed = speed.into();
        self
    }

    /// Maximum encoder workers. Unset, a zencodec job takes the count from
    /// its [`ResourceLimits`](zencodec::ResourceLimits) and the native entry
    /// points encode serially.
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = Some(threads.max(1));
        self
    }

    /// Adds the encoded-file checksum (off by default): a `cSUM` table of
    /// piece digests under [`Self::hash_algorithm`].
    pub fn with_checksum(mut self, enabled: bool) -> Self {
        self.checksum = enabled;
        self
    }

    /// The digest algorithm of every digest this configuration writes: the
    /// file checksum's pieces and frame reference-raster digests. Readers
    /// verify every algorithm they know; default [`HashAlgorithm::DEFAULT`].
    pub fn with_hash_algorithm(mut self, algorithm: HashAlgorithm) -> Self {
        self.hash = algorithm;
        self
    }

    /// Column groups: independent column ranges of this many pixels within
    /// each stripe. `None` (default) = automatic, `Some(0)` = never.
    pub fn with_column_groups(mut self, columns: impl Into<Option<u32>>) -> Self {
        self.column_groups = columns.into();
        self
    }

    /// Shapes the stream so a decoder stays within `limit` (a conservative
    /// encoder estimate; see [`DecoderMemoryLimit`]). Never changes
    /// quantization, color or lossless alpha.
    pub fn with_decoder_memory_limit(
        mut self,
        limit: impl Into<Option<DecoderMemoryLimit>>,
    ) -> Self {
        self.decoder_memory_limit = limit.into();
        self
    }

    /// Encodes in row groups (streaming output and bounded working memory);
    /// see [`RowGroups`]. `None` encodes the whole image at once.
    pub fn with_row_groups(mut self, groups: impl Into<Option<RowGroups>>) -> Self {
        self.row_groups = groups.into();
        self
    }

    /// Expert settings for the lossless coder (unset = derived from effort).
    pub fn with_lossless_tuning(mut self, tuning: LosslessTuning) -> Self {
        self.lossless = Some(Box::new(tuning));
        self
    }

    /// Expert settings for the lossy coder (unset = derived from effort and
    /// decode speed).
    pub fn with_lossy_tuning(mut self, tuning: LossyTuning) -> Self {
        self.lossy = Some(Box::new(tuning));
        self
    }

    /// Adjusts the lossless coder's expert settings in place, starting from
    /// the defaults when none are set:
    /// `cfg.tune_lossless(|t| t.palette = false)`.
    pub fn tune_lossless(mut self, f: impl FnOnce(&mut LosslessTuning)) -> Self {
        f(self.lossless.get_or_insert_with(Default::default));
        self
    }

    /// Adjusts the lossy coder's expert settings in place, starting from the
    /// defaults when none are set:
    /// `cfg.tune_lossy(|t| { t.set_color(LossyColor::QYbr); })`.
    pub fn tune_lossy(mut self, f: impl FnOnce(&mut LossyTuning)) -> Self {
        f(self.lossy.get_or_insert_with(Default::default));
        self
    }

    /// The quantizer scale a lossy coding resolves to for a `width` x
    /// `height` image coded in `color` (a calibrated target depends on both);
    /// `None` for a lossless coder.
    pub fn scale_for(&self, color: crate::LossyColor, width: u32, height: u32) -> Option<f32> {
        match self.coder {
            Coder::Lossy(q) => Some(q.to_scale(color, width, height)),
            _ => None,
        }
    }

    /// The decoder working memory this configuration's file of `info` needs,
    /// a conservative encoder estimate (see [`DecoderMemoryLimit`]).
    pub fn estimated_decoder_memory(&self, info: &ImageInfo) -> Result<u64, Error> {
        match self.lower() {
            Lowered::Lossless(c) => c.estimated_decoder_memory(info),
            Lowered::Lossy(c) => c.estimated_decoder_memory(info),
            Lowered::Quick(_) => Err(Error::Unsupported(
                "decoder memory estimate for quick units",
            )),
        }
    }

    // -- accessors ---------------------------------------------------------

    pub const fn coder(&self) -> Coder {
        self.coder
    }
    pub const fn effort(&self) -> f32 {
        self.effort
    }
    pub const fn decode_speed(&self) -> Option<DecodeSpeed> {
        self.decode_speed
    }
    pub const fn threads(&self) -> Option<usize> {
        self.threads
    }
    pub const fn checksum(&self) -> bool {
        self.checksum
    }
    pub const fn hash_algorithm(&self) -> HashAlgorithm {
        self.hash
    }
    /// The file checksum's algorithm when a checksum is written.
    pub const fn checksum_algorithm(&self) -> Option<HashAlgorithm> {
        if self.checksum { Some(self.hash) } else { None }
    }
    pub const fn column_groups(&self) -> Option<u32> {
        self.column_groups
    }
    pub const fn decoder_memory_limit(&self) -> Option<DecoderMemoryLimit> {
        self.decoder_memory_limit
    }
    pub const fn row_groups(&self) -> Option<RowGroups> {
        self.row_groups
    }
    pub fn lossless_tuning(&self) -> Option<&LosslessTuning> {
        self.lossless.as_deref()
    }
    pub fn lossy_tuning(&self) -> Option<&LossyTuning> {
        self.lossy.as_deref()
    }

    /// `true` when decoding reproduces every stored sample bit: a lossless
    /// coding without a near-lossless error bound.
    pub fn is_exact(&self) -> bool {
        match self.coder {
            Coder::Lossy(_) => false,
            // Whole-image Quick ignores the prior coder's error bounds.
            // Fixed row groups still check them during admission.
            Coder::Quick(_) if self.row_groups.is_none() => true,
            Coder::Lossless | Coder::Quick(_) => self
                .lossless
                .as_deref()
                .is_none_or(|t| t.max_error == [0; 4]),
        }
    }

    /// zencodec's streaming preference, resolved into [`RowGroups`] at
    /// `job()` time when the coding allows it.
    pub(crate) const fn prefer_streaming(&self) -> Option<bool> {
        self.prefer_streaming
    }
    pub(crate) fn set_prefer_streaming(&mut self, prefer: Option<bool>) {
        self.prefer_streaming = prefer;
    }

    // -- lowering to the coders' own settings -----------------------------

    /// The lossless coder's settings for this configuration.
    pub(crate) fn lossless_config(&self) -> crate::v1::EncodeConfig {
        let mut cfg = match &self.lossless {
            Some(t) => t.lowered(),
            None => crate::v1::EncodeConfig::default(),
        };
        cfg.effort = self.effort;
        cfg.decode_speed = self.decode_speed;
        cfg.threads = self.threads.unwrap_or(1);
        cfg.checksum = self.checksum;
        cfg.hash = self.hash;
        cfg.column_groups = self.column_groups;
        cfg.decoder_memory_limit = self.decoder_memory_limit;
        cfg
    }

    /// The lossy coder's settings for this configuration. The quality is
    /// the `Lossy` target, or the default scale for a lossless coding.
    pub(crate) fn lossy_config(&self) -> LossyConfig {
        let mut cfg = match &self.lossy {
            Some(t) => t.lowered(),
            None => LossyConfig::default(),
        };
        if let Coder::Lossy(quality) = self.coder {
            cfg = cfg.with_quality(quality);
        }
        cfg.effort = self.effort;
        cfg.threads = self.threads.unwrap_or(1);
        let color_explicit = self.lossy.as_ref().is_some_and(|t| t.color_explicit);
        cfg.color_explicit = color_explicit;
        if let Some(speed) = self.decode_speed {
            // The tier chooses the default color unless the caller explicitly
            // selected one via `LossyTuning::set_color` / `with_color`.
            cfg.decode_speed = Some(speed);
            if !color_explicit {
                cfg.color = if speed == DecodeSpeed::Fastest {
                    crate::LossyColor::QYbr
                } else {
                    crate::LossyColor::Xyb
                };
            }
        }
        cfg.checksum = self.checksum;
        cfg.hash = self.hash;
        cfg.column_groups = self.column_groups;
        cfg.decoder_memory_limit = self.decoder_memory_limit;
        cfg
    }

    /// The quick coder's settings for this configuration.
    pub(crate) fn quick_config(&self) -> QuickConfig {
        let mut cfg = QuickConfig::default();
        if let Coder::Quick(bits) = self.coder {
            cfg.bit_smarts = bits;
        }
        if let Some(t) = &self.lossless
            && let Some(rows) = t.stripe_rows
        {
            cfg.stripe_rows = rows;
        }
        cfg.column_groups = self.column_groups.unwrap_or(0);
        cfg.threads = self.threads.unwrap_or(1);
        cfg.checksum = self.checksum;
        cfg.hash = self.hash;
        cfg
    }

    // -- encoding ---------------------------------------------------------

    /// Encodes one image to a complete IMI file.
    ///
    /// The pixel description (layout, sample type, alpha, CICP) comes from
    /// `pixels`; `meta` carries everything else. An ICC profile in the
    /// pixels' color context is embedded when `meta` has none. For
    /// cancellation, progress, resource limits and streaming output use the
    /// zencodec job: `config.job()`.
    pub fn encode(
        &self,
        pixels: &PixelView<'_>,
        meta: &Metadata,
    ) -> Result<Vec<u8>, crate::At<Error>> {
        self.encode_raw(pixels, meta)
            .map_err(|error| error.traced())
    }

    pub(crate) fn encode_raw(
        &self,
        pixels: &PixelView<'_>,
        meta: &Metadata,
    ) -> Result<Vec<u8>, Error> {
        let (info, meta) = crate::codec::native_description(pixels, meta)?;
        let (bytes, stride) = pixels.to_strided_bytes().map_err(|_| Error::TooLarge)?;
        self.encode_samples_raw(ImageRef::new(&bytes, stride, &info), &meta)
    }

    /// [`Self::encode`] plus preview layers (for example a 50% downscale
    /// made by the caller), each stored as a complete stream before the
    /// main image so a reader can show it from a prefix of the file.
    /// Previews are coded with the lossless coder.
    pub fn encode_with_previews(
        &self,
        pixels: &PixelView<'_>,
        meta: &Metadata,
        previews: &[PixelView<'_>],
    ) -> Result<Vec<u8>, crate::At<Error>> {
        self.encode_with_previews_raw(pixels, meta, previews)
            .map_err(|error| error.traced())
    }

    pub(crate) fn encode_with_previews_raw(
        &self,
        pixels: &PixelView<'_>,
        meta: &Metadata,
        previews: &[PixelView<'_>],
    ) -> Result<Vec<u8>, Error> {
        let (info, meta) = crate::codec::native_description(pixels, meta)?;
        let (bytes, stride) = pixels.to_strided_bytes().map_err(|_| Error::TooLarge)?;
        let infos = previews
            .iter()
            .map(ImageInfo::from_pixels)
            .collect::<Result<Vec<_>, _>>()?;
        let preview_bufs = previews
            .iter()
            .map(|p| p.to_strided_bytes().map_err(|_| Error::TooLarge))
            .collect::<Result<Vec<_>, _>>()?;
        let views: Vec<ImageRef<'_>> = preview_bufs
            .iter()
            .zip(&infos)
            .map(|((b, s), i)| ImageRef::new(b, *s, i))
            .collect();
        self.encode_samples_with_previews_raw(ImageRef::new(&bytes, stride, &info), &meta, &views)
    }

    /// [`Self::encode`] for raw samples described by an [`ImageInfo`].
    pub fn encode_samples(
        &self,
        image: ImageRef<'_>,
        meta: &Metadata,
    ) -> Result<Vec<u8>, crate::At<Error>> {
        self.encode_samples_raw(image, meta)
            .map_err(|error| error.traced())
    }

    pub(crate) fn encode_samples_raw(
        &self,
        image: ImageRef<'_>,
        meta: &Metadata,
    ) -> Result<Vec<u8>, Error> {
        self.encode_samples_with_progress_raw(image, meta, &how_far::NoPulse)
    }

    /// Encode an exact V4 image with checked per-channel float guarantees.
    /// Guarantees are verified against the native sample bits before encoding.
    /// Pass masks in stored channel order, with zero masks for unused slots.
    pub fn encode_samples_with_float_guarantees(
        &self,
        image: ImageRef<'_>,
        meta: &Metadata,
        guarantees: [crate::FloatGuarantees; 4],
    ) -> Result<Vec<u8>, crate::At<Error>> {
        self.encode_samples_with_float_guarantees_raw(image, meta, guarantees)
            .map_err(|error| error.traced())
    }

    pub(crate) fn encode_samples_with_float_guarantees_raw(
        &self,
        image: ImageRef<'_>,
        meta: &Metadata,
        guarantees: [crate::FloatGuarantees; 4],
    ) -> Result<Vec<u8>, Error> {
        use crate::float_guarantees as domain;
        if guarantees == domain::EMPTY {
            return self.encode_samples_raw(image, meta);
        }
        if !self.is_exact() {
            return Err(Error::Unsupported(
                "float guarantees require exact encoding",
            ));
        }
        domain::check_declaration(image.info, guarantees)?;
        domain::verify_source(image, guarantees)?;
        let file = self
            .clone()
            .with_checksum(false)
            .encode_samples_raw(image, meta)?;
        let file = domain::write_header(file, image.info, guarantees)?;
        crate::checksum::finish_file(file, self.checksum_algorithm())
    }

    /// [`Self::encode_samples`] reporting progress through `pulse`.
    pub fn encode_samples_with_progress(
        &self,
        image: ImageRef<'_>,
        meta: &Metadata,
        pulse: &dyn how_far::Pulse,
    ) -> Result<Vec<u8>, crate::At<Error>> {
        self.encode_samples_with_progress_raw(image, meta, pulse)
            .map_err(|error| error.traced())
    }

    pub(crate) fn encode_samples_with_progress_raw(
        &self,
        image: ImageRef<'_>,
        meta: &Metadata,
        pulse: &dyn how_far::Pulse,
    ) -> Result<Vec<u8>, Error> {
        if let Some(groups) = self.row_groups {
            return crate::stream_encode::encode_row_groups(
                image.pixels,
                image.stride,
                image.info,
                meta,
                self,
                groups,
                pulse,
            );
        }
        self.encode_whole_v4(image.pixels, image.stride, image.info, meta, pulse)
    }

    /// [`Self::encode_with_previews`] for raw samples.
    pub fn encode_samples_with_previews(
        &self,
        image: ImageRef<'_>,
        meta: &Metadata,
        previews: &[ImageRef<'_>],
    ) -> Result<Vec<u8>, crate::At<Error>> {
        self.encode_samples_with_previews_raw(image, meta, previews)
            .map_err(|error| error.traced())
    }

    pub(crate) fn encode_samples_with_previews_raw(
        &self,
        image: ImageRef<'_>,
        meta: &Metadata,
        previews: &[ImageRef<'_>],
    ) -> Result<Vec<u8>, Error> {
        if previews.is_empty() {
            return self.encode_samples_raw(image, meta);
        }
        if !matches!(self.coder, Coder::Lossless) || self.row_groups.is_some() {
            return Err(Error::Unsupported(
                "previews require whole-image lossless coding",
            ));
        }
        crate::v1::encode_v4_with_previews(
            image.pixels,
            image.stride,
            image.info,
            meta,
            &self.lossless_config(),
            previews,
        )
    }

    /// The whole-image V4 encode of the selected coder (row groups ignored).
    pub(crate) fn encode_whole_v4(
        &self,
        pixels: &[u8],
        stride: usize,
        info: &ImageInfo,
        meta: &Metadata,
        pulse: &dyn how_far::Pulse,
    ) -> Result<Vec<u8>, Error> {
        match self.lower() {
            Lowered::Lossless(c) => {
                crate::v1::encode_v4_with_progress(pixels, stride, info, meta, &c, pulse)
            }
            Lowered::Quick(c) => {
                crate::quick::encode_v4_with_progress(pixels, stride, info, meta, &c, pulse)
            }
            Lowered::Lossy(c) => {
                crate::lossy::encode_lossy_v4_with_progress(pixels, stride, info, meta, &c, pulse)
            }
        }
    }

    /// The selected coder with its complete settings.
    pub(crate) fn lower(&self) -> Lowered {
        match self.coder {
            Coder::Lossless => Lowered::Lossless(self.lossless_config()),
            Coder::Quick(_) => Lowered::Quick(self.quick_config()),
            Coder::Lossy(_) => Lowered::Lossy(self.lossy_config()),
        }
    }

    /// zencodec's view of the target: `Lossless` for an exact coding, the
    /// lossy target where zencodec has a name for it, `None` for a
    /// near-lossless bound or a target zencodec cannot express (the
    /// butteraugli 3-norm).
    pub fn fidelity(&self) -> Option<Fidelity> {
        match self.coder {
            Coder::Lossless | Coder::Quick(_) => self.is_exact().then_some(Fidelity::Lossless),
            Coder::Lossy(LossyQuality::Ssim2(q)) => {
                Some(Fidelity::Lossy(LossyTarget::ApproxSsim2(q)))
            }
            Coder::Lossy(LossyQuality::Butteraugli {
                distance,
                norm: crate::ButteraugliNorm::Max,
            }) => Some(Fidelity::Lossy(LossyTarget::ApproxButteraugli(distance))),
            Coder::Lossy(LossyQuality::Scale(q)) => {
                Some(Fidelity::Lossy(LossyTarget::CodecSpecificQuality(q)))
            }
            Coder::Lossy(_) => None,
        }
    }
}

/// A coder and its complete settings, as the kernels read them. Lab builds
/// make the lossy variant large; the value lives for one encode call.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "lab", allow(clippy::large_enum_variant))]
pub(crate) enum Lowered {
    Quick(QuickConfig),
    Lossless(crate::v1::EncodeConfig),
    Lossy(LossyConfig),
}

/// Expert settings of the lossless coder. Every field has the default the
/// coder would derive on its own; set only what you mean to override.
///
/// Fields are added over time: write literals as
/// `LosslessTuning::default().with_palette(false)`, or use
/// [`ImiEncoderConfig::tune_lossless`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct LosslessTuning {
    /// Rows per stripe; `None` = automatic.
    pub(crate) stripe_rows: Option<u32>,
    /// rANS lanes per stripe; `None` = automatic.
    pub(crate) lanes: Option<u32>,
    /// Golomb parameter for samples of 8 bits or fewer.
    pub(crate) k_low: u32,
    /// Golomb parameter for wider samples.
    pub(crate) k_high: u32,
    /// Context-model mixing parameter.
    pub(crate) m: u32,
    /// Minimum run length for run coding.
    pub(crate) run_min: u32,
    /// Context count cap.
    pub(crate) max_ctx: usize,
    /// Cross-channel context modelling.
    pub(crate) ctx_cross: bool,
    /// Allowed color decorrelation modes, one bit each: bits 0..=3 are the
    /// fixed residual modes (none, R-G/B-G, R-G/B-R, R-G/B-avg(R,G)) and bit 4
    /// (`0x10`) is per-lane adaptive pixel color transform (8-bit RGB/RGBA).
    pub(crate) decor_mask: u8,
    /// Allowed spatial predictors, one bit each.
    pub(crate) predictor_mask: u8,
    /// Try palette coding for images with few distinct colors.
    pub(crate) palette: bool,
    /// Near-lossless bound: the largest absolute error allowed per channel
    /// (memory order). All zero (default) is exact; anything else is lossy
    /// and reported so by [`ImiEncoderConfig::is_exact`].
    pub(crate) max_error: [u32; 4],
    /// Shift float samples to their significant bits before coding.
    pub(crate) float_shift: bool,
    /// Try value-table coding for sparse sample alphabets.
    pub(crate) value_tables: bool,
    /// Allow V4 `ClusteredRes` adaptive rANS lossless models (`FEATURE_ADAPTIVE_MODELS`).
    pub(crate) allow_rans_v2: bool,
    /// Allow V4 bounded single-segment Zstd filter groups (`FEATURE_ZSTD_GROUPS`).
    pub(crate) allow_zstd_groups: bool,
    /// Optional V4 fast-LZ tier (`FEATURE_FAST_LZ`). When set on exact lossless
    /// admitted formats, overrides `DecodeSpeed` and emits a fast-LZ V4 stream.
    pub(crate) fast_lz: Option<crate::v4::FastLzPreset>,
    /// Wire backend selector for V4 fast-LZ groups (`Auto`, `Misa77`, `Minlz`).
    pub(crate) fast_lz_backend: crate::v4::FastLzBackend,
    /// Per-group byte-filter search policy for V4 fast-LZ groups.
    pub(crate) fast_lz_filters: crate::v4::FastLzFilterSearch,
    /// Use V4 north-context rANS for exact Gray, RGB and RGBA U8/U16/F16 images.
    ///
    /// With a Fast LZ preset, the writer chooses the smaller body in each group.
    pub(crate) rans_nctx: bool,
    /// Try per-lane adaptive color lifting on North-context RGB8 and RGBA8 groups.
    pub(crate) rans_nctx_adaptive_color: bool,
    /// Encoder-only hint for non-image `U8` byte planes (UTF-8 strings, JSON,
    /// CBOR, opaque binary): skips 2D spatial pixel predictors (`Sub`/`Up`/
    /// `Paeth`/`RowMix`/`PGD`) and emits raw bytes directly into Zstd or
    /// Fast LZ (zero wire-format change).
    pub(crate) raw_bytes_only: bool,
    #[cfg(feature = "lab")]
    #[doc(hidden)]
    pub(crate) guide: Option<alloc::sync::Arc<Vec<Vec<u16>>>>,
    #[cfg(feature = "lab")]
    #[doc(hidden)]
    /// Lab bank identity; zero disables selection. No policy bits are packed here.
    pub(crate) seed_bank: u64,
    #[cfg(feature = "lab")]
    #[doc(hidden)]
    /// Compare explicit candidates before choosing the smallest complete file.
    pub(crate) seed_exact: bool,
}

impl Default for LosslessTuning {
    fn default() -> Self {
        let d = crate::v1::EncodeConfig::default();
        Self {
            stripe_rows: d.stripe_rows,
            lanes: d.lanes,
            k_low: d.k_low,
            k_high: d.k_high,
            m: d.m,
            run_min: d.run_min,
            max_ctx: d.max_ctx,
            ctx_cross: d.ctx_cross,
            decor_mask: d.decor_mask,
            predictor_mask: d.predictor_mask,
            palette: d.palette,
            max_error: d.max_error,
            float_shift: d.float_shift,
            value_tables: d.value_tables,
            allow_rans_v2: d.allow_rans_v2,
            allow_zstd_groups: d.allow_zstd_groups,
            fast_lz: d.fast_lz,
            fast_lz_backend: d.fast_lz_backend,
            fast_lz_filters: d.fast_lz_filters,
            rans_nctx: d.rans_nctx,
            rans_nctx_adaptive_color: d.rans_nctx_adaptive_color,
            raw_bytes_only: d.raw_bytes_only,
            #[cfg(feature = "lab")]
            guide: d.guide,
            #[cfg(feature = "lab")]
            seed_bank: d.seed_bank,
            #[cfg(feature = "lab")]
            seed_exact: d.seed_exact,
        }
    }
}

impl LosslessTuning {
    pub fn stripe_rows(&self) -> Option<u32> {
        self.stripe_rows
    }

    pub fn set_stripe_rows(&mut self, stripe_rows: Option<u32>) {
        self.stripe_rows = stripe_rows;
    }

    pub fn lanes(&self) -> Option<u32> {
        self.lanes
    }

    pub fn set_lanes(&mut self, lanes: Option<u32>) {
        self.lanes = lanes;
    }

    pub fn k_low(&self) -> u32 {
        self.k_low
    }

    pub fn set_k_low(&mut self, k_low: u32) {
        self.k_low = k_low;
    }

    pub fn k_high(&self) -> u32 {
        self.k_high
    }

    pub fn set_k_high(&mut self, k_high: u32) {
        self.k_high = k_high;
    }

    pub fn m(&self) -> u32 {
        self.m
    }

    pub fn set_m(&mut self, m: u32) {
        self.m = m;
    }

    pub fn run_min(&self) -> u32 {
        self.run_min
    }

    pub fn set_run_min(&mut self, run_min: u32) {
        self.run_min = run_min;
    }

    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    pub fn set_max_ctx(&mut self, max_ctx: usize) {
        self.max_ctx = max_ctx;
    }

    pub fn ctx_cross(&self) -> bool {
        self.ctx_cross
    }

    pub fn set_ctx_cross(&mut self, ctx_cross: bool) {
        self.ctx_cross = ctx_cross;
    }

    pub fn decor_mask(&self) -> u8 {
        self.decor_mask
    }

    pub fn set_decor_mask(&mut self, decor_mask: u8) {
        self.decor_mask = decor_mask;
    }

    pub fn predictor_mask(&self) -> u8 {
        self.predictor_mask
    }

    pub fn set_predictor_mask(&mut self, predictor_mask: u8) {
        self.predictor_mask = predictor_mask;
    }

    pub fn palette(&self) -> bool {
        self.palette
    }

    pub fn set_palette(&mut self, palette: bool) {
        self.palette = palette;
    }

    pub fn max_error(&self) -> [u32; 4] {
        self.max_error
    }

    pub fn set_max_error(&mut self, max_error: [u32; 4]) {
        self.max_error = max_error;
    }

    pub fn float_shift(&self) -> bool {
        self.float_shift
    }

    pub fn set_float_shift(&mut self, float_shift: bool) {
        self.float_shift = float_shift;
    }

    pub fn value_tables(&self) -> bool {
        self.value_tables
    }

    pub fn set_value_tables(&mut self, value_tables: bool) {
        self.value_tables = value_tables;
    }

    pub fn allow_rans_v2(&self) -> bool {
        self.allow_rans_v2
    }

    pub fn set_allow_rans_v2(&mut self, allow_rans_v2: bool) {
        self.allow_rans_v2 = allow_rans_v2;
    }

    pub fn allow_zstd_groups(&self) -> bool {
        self.allow_zstd_groups
    }

    pub fn set_allow_zstd_groups(&mut self, allow_zstd_groups: bool) {
        self.allow_zstd_groups = allow_zstd_groups;
    }

    pub fn fast_lz(&self) -> Option<crate::v4::FastLzPreset> {
        self.fast_lz
    }

    pub fn set_fast_lz(&mut self, fast_lz: Option<crate::v4::FastLzPreset>) {
        self.fast_lz = fast_lz;
    }

    pub fn fast_lz_backend(&self) -> crate::v4::FastLzBackend {
        self.fast_lz_backend
    }

    pub fn set_fast_lz_backend(&mut self, fast_lz_backend: crate::v4::FastLzBackend) {
        self.fast_lz_backend = fast_lz_backend;
    }

    pub fn fast_lz_filters(&self) -> crate::v4::FastLzFilterSearch {
        self.fast_lz_filters
    }

    pub fn set_fast_lz_filters(&mut self, fast_lz_filters: crate::v4::FastLzFilterSearch) {
        self.fast_lz_filters = fast_lz_filters;
    }

    pub fn rans_nctx(&self) -> bool {
        self.rans_nctx
    }

    pub fn set_rans_nctx(&mut self, rans_nctx: bool) {
        self.rans_nctx = rans_nctx;
    }

    pub fn rans_nctx_adaptive_color(&self) -> bool {
        self.rans_nctx_adaptive_color
    }

    pub fn set_rans_nctx_adaptive_color(&mut self, rans_nctx_adaptive_color: bool) {
        self.rans_nctx_adaptive_color = rans_nctx_adaptive_color;
    }

    pub fn raw_bytes_only(&self) -> bool {
        self.raw_bytes_only
    }

    pub fn set_raw_bytes_only(&mut self, raw_bytes_only: bool) {
        self.raw_bytes_only = raw_bytes_only;
    }

    #[cfg(feature = "lab")]
    pub fn guide(&self) -> Option<&alloc::sync::Arc<Vec<Vec<u16>>>> {
        self.guide.as_ref()
    }

    #[cfg(feature = "lab")]
    pub fn set_guide(&mut self, guide: Option<alloc::sync::Arc<Vec<Vec<u16>>>>) {
        self.guide = guide;
    }

    #[cfg(feature = "lab")]
    pub fn seed_bank(&self) -> u64 {
        self.seed_bank
    }

    #[cfg(feature = "lab")]
    pub fn set_seed_bank(&mut self, seed_bank: u64) {
        self.seed_bank = seed_bank;
    }

    #[cfg(feature = "lab")]
    pub fn seed_exact(&self) -> bool {
        self.seed_exact
    }

    #[cfg(feature = "lab")]
    pub fn set_seed_exact(&mut self, seed_exact: bool) {
        self.seed_exact = seed_exact;
    }

    /// One error bound for every channel; see [`Self::max_error`].
    pub fn with_max_error(mut self, max_error: u32) -> Self {
        self.max_error = [max_error; 4];
        self
    }
    pub fn with_channel_max_errors(mut self, max_error: [u32; 4]) -> Self {
        self.max_error = max_error;
        self
    }
    pub fn with_stripe_rows(mut self, rows: Option<u32>) -> Self {
        self.stripe_rows = rows;
        self
    }
    pub fn with_lanes(mut self, lanes: Option<u32>) -> Self {
        self.lanes = lanes;
        self
    }
    pub fn with_palette(mut self, enabled: bool) -> Self {
        self.palette = enabled;
        self
    }
    pub fn with_predictor_mask(mut self, mask: u8) -> Self {
        self.predictor_mask = mask;
        self
    }
    pub fn with_decor_mask(mut self, mask: u8) -> Self {
        self.decor_mask = mask;
        self
    }
    /// Allow or disallow V4 L1-tight 16-lane rANS V2 lossless groups.
    pub fn with_allow_rans_v2(mut self, enabled: bool) -> Self {
        self.allow_rans_v2 = enabled;
        self
    }
    /// Allow or disallow V4 bounded single-segment Zstd filter groups.
    pub fn with_allow_zstd_groups(mut self, enabled: bool) -> Self {
        self.allow_zstd_groups = enabled;
        self
    }
    /// Select a V4 fast-LZ lossless preset (`None` lets `DecodeSpeed` decide).
    pub fn with_fast_lz(mut self, preset: Option<crate::v4::FastLzPreset>) -> Self {
        self.fast_lz = preset;
        self
    }

    /// Select the V4 fast-LZ wire backend (`Auto`, `Misa77`, or `Minlz`).
    pub fn with_fast_lz_backend(mut self, backend: crate::v4::FastLzBackend) -> Self {
        self.fast_lz_backend = backend;
        self
    }

    /// Select the V4 fast-LZ per-group byte-filter search policy.
    pub fn with_fast_lz_filters(mut self, filters: crate::v4::FastLzFilterSearch) -> Self {
        self.fast_lz_filters = filters;
        self
    }

    /// Select V4 north-context rANS for supported exact samples.
    pub fn with_rans_nctx(mut self, enabled: bool) -> Self {
        self.rans_nctx = enabled;
        self
    }

    /// Compare adaptive color lifting with SubGreen for each North-context RGB8 or RGBA8 group.
    pub fn with_rans_nctx_adaptive_color(mut self, enabled: bool) -> Self {
        self.rans_nctx_adaptive_color = enabled;
        self
    }

    /// Skip 2D spatial pixel predictors on non-image 1-channel `U8` byte planes
    /// (encoder-only hint; zero wire-format change).
    pub fn with_raw_bytes_only(mut self, enabled: bool) -> Self {
        self.raw_bytes_only = enabled;
        self
    }

    pub(crate) fn lowered(&self) -> crate::v1::EncodeConfig {
        let t = self.clone();
        crate::v1::EncodeConfig {
            stripe_rows: t.stripe_rows,
            lanes: t.lanes,
            k_low: t.k_low,
            k_high: t.k_high,
            m: t.m,
            run_min: t.run_min,
            max_ctx: t.max_ctx,
            ctx_cross: t.ctx_cross,
            decor_mask: t.decor_mask,
            predictor_mask: t.predictor_mask,
            palette: t.palette,
            max_error: t.max_error,
            float_shift: t.float_shift,
            value_tables: t.value_tables,
            allow_rans_v2: t.allow_rans_v2,
            allow_zstd_groups: t.allow_zstd_groups,
            fast_lz: t.fast_lz,
            fast_lz_backend: t.fast_lz_backend,
            fast_lz_filters: t.fast_lz_filters,
            rans_nctx: t.rans_nctx,
            rans_nctx_adaptive_color: t.rans_nctx_adaptive_color,
            raw_bytes_only: t.raw_bytes_only,
            #[cfg(feature = "lab")]
            guide: t.guide,
            #[cfg(feature = "lab")]
            seed_bank: t.seed_bank,
            #[cfg(feature = "lab")]
            seed_exact: t.seed_exact,
            ..crate::v1::EncodeConfig::default()
        }
    }
}

/// Expert settings of the lossy coder. Every field has the default the
/// coder would derive from effort and decode speed on its own.
///
/// Fields are added over time: write literals as
/// `LossyTuning::default().with_color(LossyColor::QYbr)`, or use
/// [`ImiEncoderConfig::tune_lossy`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct LossyTuning {
    /// Color coding: XYB (default) or QYbr.
    pub(crate) color: crate::LossyColor,
    /// Whether `color` was explicitly chosen (prevents `DecodeSpeed` from overriding it).
    pub(crate) color_explicit: bool,
    /// Per-color-plane transform and sampling.
    pub(crate) channel_layouts: [crate::LossyChannelLayout; 3],
    /// Compact rANS restart states where smaller (default on).
    pub(crate) compact_streams: bool,
    /// Stripe height in block rows; 0 (default) = automatic per decode speed.
    pub(crate) stripe_block_rows: u32,
    /// AC entropy coding (ignored when a decode speed is set).
    pub(crate) entropy: crate::LossyEntropy,
    /// Exact-block ratio; `None` = the decode-speed tier decides (`Compact`
    /// selects exact blocks automatically — at effort `>= 9.0`, only for
    /// quality scale `>= 60`; set `Some(ratio)` to force or `Some(0.0)` to
    /// disable).
    pub(crate) exact_blocks: Option<f32>,
    /// Explicit 4x4 sub-block transforms for `Compact` U8 stills below effort
    /// `9.0` (rejected at effort `>= 9.0`, where [`DecodeSpeed::Compact`] and
    /// [`Self::with_adaptive_partitions`] enable 4x4 splits automatically).
    pub(crate) small_transforms: bool,
    /// Frequency-dependent dead-zone quantization bias (`0.46` at low AC
    /// frequencies tapering to `0.33` at high AC frequencies).
    pub(crate) freq_zero_bias: bool,
    /// Joint rate-distortion selection of `16x16`/`16x8`/`8x16` superblocks
    /// and `4x4` transforms with 9-context partition-map DP across all efforts
    /// and entropy modes (`RunLevel` and `SplitHuf`). [`DecodeSpeed::Compact`]
    /// enables the same adaptive RDO ladder automatically at effort `>= 9.0`.
    pub(crate) adaptive_partitions: bool,
    /// Explicit `QYbr` parameters (`None` = auto-derived from CICP).
    pub(crate) qybr_params: Option<crate::QYbrParams>,
    /// Uniform AC step multiplier, leaving DC steps unchanged (`0.25`, `0.5`,
    /// `1`, `2`, or `4`; default `1.0`).
    pub(crate) ac_scale: f32,
    /// Opt into independent ANS AC-unit models (Lossy 0.5; default `false`).
    pub(crate) local_ans_contexts: bool,
    /// Re-express existing lossy transform choices through scoped defaults.
    pub(crate) coding_defaults: bool,
    /// Opt into typed independent DC/AC model references.
    pub(crate) model_references: bool,
    /// Consecutive AC-stripe counts covered by each DC rectangle.
    pub(crate) dc_coverage: Option<Vec<Vec<u32>>>,
    pub(crate) round: f32,
    pub(crate) max_ac_tables: usize,
    pub(crate) channel_mul: Option<[f32; 3]>,
    pub(crate) aq_gamma: f32,
    pub(crate) aq_r0: f32,
    pub(crate) matrix: u8,
    #[cfg(feature = "lab")]
    #[doc(hidden)]
    pub(crate) lab: Box<LossyLab>,
}

/// Lab-only lossy switches, boxed so a `lab` build does not change the
/// size of [`LossyTuning`] by more than one pointer.
#[cfg(feature = "lab")]
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct LossyLab {
    pub lf_pred: u8,
    pub rdoq_lambda: f32,
    pub rdoq_policy: u8,
    pub trellis: Option<crate::LossyTrellis>,
    pub aq_map: Option<alloc::sync::Arc<[u8]>>,
    pub aq_field: Option<crate::LossyAqField>,
    /// Lab bank identity; zero disables selection. No policy bits are packed here.
    pub seed_bank: u64,
    #[cfg(feature = "lab")]
    #[doc(hidden)]
    /// Compare explicit candidates before choosing the smallest complete file.
    pub seed_exact: bool,
    pub switches: crate::LossyLabSwitches,
}

impl Default for LossyTuning {
    fn default() -> Self {
        let d = LossyConfig::default();
        Self {
            color: d.color,
            color_explicit: false,
            channel_layouts: d.channel_layouts,
            compact_streams: d.compact_streams,
            stripe_block_rows: d.stripe_block_rows,
            entropy: d.entropy,
            exact_blocks: d.exact_blocks,
            small_transforms: d.small_transforms,
            freq_zero_bias: d.freq_zero_bias,
            adaptive_partitions: d.adaptive_partitions,
            qybr_params: d.qybr_params,
            ac_scale: d.ac_scale,
            local_ans_contexts: d.local_ans_contexts,
            coding_defaults: d.coding_defaults,
            model_references: d.model_references,
            dc_coverage: d.dc_coverage,
            round: d.round,
            max_ac_tables: d.max_ac_tables,
            channel_mul: d.channel_mul,
            aq_gamma: d.aq_gamma,
            aq_r0: d.aq_r0,
            matrix: d.matrix,
            #[cfg(feature = "lab")]
            lab: Box::new(LossyLab {
                lf_pred: d.lf_pred,
                rdoq_lambda: d.rdoq_lambda,
                rdoq_policy: d.rdoq_policy,
                trellis: d.trellis,
                aq_map: d.aq_map,
                aq_field: d.aq_field,
                seed_bank: d.seed_bank,
                #[cfg(feature = "lab")]
                seed_exact: d.seed_exact,
                switches: d.lab,
            }),
        }
    }
}

impl LossyTuning {
    pub fn color(&self) -> crate::LossyColor {
        self.color
    }

    pub fn set_color(&mut self, color: crate::LossyColor) {
        self.color = color;
        self.color_explicit = true;
    }

    pub fn channel_layouts(&self) -> [crate::LossyChannelLayout; 3] {
        self.channel_layouts
    }

    pub fn set_channel_layouts(&mut self, channel_layouts: [crate::LossyChannelLayout; 3]) {
        self.channel_layouts = channel_layouts;
    }

    pub fn compact_streams(&self) -> bool {
        self.compact_streams
    }

    pub fn set_compact_streams(&mut self, compact_streams: bool) {
        self.compact_streams = compact_streams;
    }

    pub fn stripe_block_rows(&self) -> u32 {
        self.stripe_block_rows
    }

    pub fn set_stripe_block_rows(&mut self, stripe_block_rows: u32) {
        self.stripe_block_rows = stripe_block_rows;
    }

    pub fn entropy(&self) -> crate::LossyEntropy {
        self.entropy
    }

    pub fn set_entropy(&mut self, entropy: crate::LossyEntropy) {
        self.entropy = entropy;
    }

    pub fn exact_blocks(&self) -> Option<f32> {
        self.exact_blocks
    }

    pub fn set_exact_blocks(&mut self, exact_blocks: Option<f32>) {
        self.exact_blocks = exact_blocks;
    }

    pub fn small_transforms(&self) -> bool {
        self.small_transforms
    }

    pub fn set_small_transforms(&mut self, small_transforms: bool) {
        self.small_transforms = small_transforms;
    }

    pub fn freq_zero_bias(&self) -> bool {
        self.freq_zero_bias
    }

    pub fn set_freq_zero_bias(&mut self, freq_zero_bias: bool) {
        self.freq_zero_bias = freq_zero_bias;
    }

    pub fn adaptive_partitions(&self) -> bool {
        self.adaptive_partitions
    }

    pub fn set_adaptive_partitions(&mut self, adaptive_partitions: bool) {
        self.adaptive_partitions = adaptive_partitions;
    }

    pub fn qybr_params(&self) -> Option<crate::QYbrParams> {
        self.qybr_params
    }

    pub fn set_qybr_params(&mut self, params: Option<crate::QYbrParams>) {
        self.qybr_params = params;
    }

    pub fn set_ac_scale(&mut self, ac_scale: f32) {
        self.ac_scale = ac_scale;
    }

    pub fn set_local_ans_contexts(&mut self, local_ans_contexts: bool) {
        self.local_ans_contexts = local_ans_contexts;
    }

    pub fn coding_defaults(&self) -> bool {
        self.coding_defaults
    }

    pub fn set_coding_defaults(&mut self, coding_defaults: bool) {
        self.coding_defaults = coding_defaults;
    }

    pub fn model_references(&self) -> bool {
        self.model_references
    }

    pub fn set_model_references(&mut self, model_references: bool) {
        self.model_references = model_references;
    }

    pub fn dc_coverage(&self) -> Option<&[Vec<u32>]> {
        self.dc_coverage.as_deref()
    }

    pub fn set_dc_coverage(&mut self, dc_coverage: Option<Vec<Vec<u32>>>) {
        self.dc_coverage = dc_coverage;
    }

    #[cfg(feature = "lab")]
    pub fn lab(&self) -> &LossyLab {
        &self.lab
    }

    #[cfg(feature = "lab")]
    pub fn lab_mut(&mut self) -> &mut LossyLab {
        &mut self.lab
    }

    pub fn with_color(mut self, color: crate::LossyColor) -> Self {
        self.color = color;
        self.color_explicit = true;
        self
    }
    /// Override [`crate::LossyColor::QYbr`] parameters (`None` auto-derives from CICP).
    pub fn with_qybr_params(mut self, params: Option<crate::QYbrParams>) -> Self {
        self.qybr_params = params;
        self
    }
    pub fn with_channel_layouts(mut self, layouts: [crate::LossyChannelLayout; 3]) -> Self {
        self.channel_layouts = layouts;
        self
    }
    pub fn with_compact_streams(mut self, enabled: bool) -> Self {
        self.compact_streams = enabled;
        self
    }
    pub fn with_stripe_block_rows(mut self, rows: u32) -> Self {
        self.stripe_block_rows = rows;
        self
    }
    pub fn with_entropy(mut self, entropy: crate::LossyEntropy) -> Self {
        self.entropy = entropy;
        self
    }
    pub fn with_exact_blocks(mut self, ratio: Option<f32>) -> Self {
        self.exact_blocks = ratio;
        self
    }
    pub fn with_small_transforms(mut self, enabled: bool) -> Self {
        self.small_transforms = enabled;
        self
    }
    pub fn with_freq_zero_bias(mut self, enabled: bool) -> Self {
        self.freq_zero_bias = enabled;
        self
    }
    pub fn with_adaptive_partitions(mut self, enabled: bool) -> Self {
        self.adaptive_partitions = enabled;
        self
    }
    /// Uniform AC step multiplier (`0.25`, `0.5`, `1`, `2`, or `4`; default `1.0`).
    pub fn with_ac_scale(mut self, scale: f32) -> Self {
        self.ac_scale = scale;
        self
    }
    /// The uniform AC step multiplier (default `1.0`).
    pub const fn ac_scale(&self) -> f32 {
        self.ac_scale
    }
    /// Opt into independent ANS AC-unit models (Lossy 0.5; default `false`).
    pub fn with_local_ans_contexts(mut self, enabled: bool) -> Self {
        self.local_ans_contexts = enabled;
        self
    }
    /// Whether independent ANS AC-unit models are enabled (default `false`).
    pub const fn local_ans_contexts(&self) -> bool {
        self.local_ans_contexts
    }
    /// Re-express existing lossy transform choices through scoped defaults.
    pub fn with_coding_defaults(mut self, enabled: bool) -> Self {
        self.coding_defaults = enabled;
        self
    }
    /// Opt into typed independent DC/AC model references.
    pub fn with_model_references(mut self, enabled: bool) -> Self {
        self.model_references = enabled;
        self
    }
    /// Consecutive AC-stripe counts covered by each DC rectangle.
    pub fn with_dc_coverage(mut self, counts: Vec<Vec<u32>>) -> Self {
        self.dc_coverage = Some(counts);
        self
    }
    #[doc(hidden)]
    pub fn with_round(mut self, round: f32) -> Self {
        self.round = round;
        self
    }
    #[doc(hidden)]
    pub fn set_round(&mut self, round: f32) -> &mut Self {
        self.round = round;
        self
    }
    #[doc(hidden)]
    pub const fn round(&self) -> f32 {
        self.round
    }
    #[doc(hidden)]
    pub fn with_max_ac_tables(mut self, max_ac_tables: usize) -> Self {
        self.max_ac_tables = max_ac_tables;
        self
    }
    #[doc(hidden)]
    pub fn set_max_ac_tables(&mut self, max_ac_tables: usize) -> &mut Self {
        self.max_ac_tables = max_ac_tables;
        self
    }
    #[doc(hidden)]
    pub fn with_channel_mul(mut self, channel_mul: Option<[f32; 3]>) -> Self {
        self.channel_mul = channel_mul;
        self
    }
    #[doc(hidden)]
    pub fn set_channel_mul(&mut self, channel_mul: Option<[f32; 3]>) -> &mut Self {
        self.channel_mul = channel_mul;
        self
    }
    #[doc(hidden)]
    pub fn with_aq_gamma(mut self, aq_gamma: f32) -> Self {
        self.aq_gamma = aq_gamma;
        self
    }
    #[doc(hidden)]
    pub fn set_aq_gamma(&mut self, aq_gamma: f32) -> &mut Self {
        self.aq_gamma = aq_gamma;
        self
    }
    #[doc(hidden)]
    pub const fn aq_gamma(&self) -> f32 {
        self.aq_gamma
    }
    #[doc(hidden)]
    pub fn with_aq_r0(mut self, aq_r0: f32) -> Self {
        self.aq_r0 = aq_r0;
        self
    }
    #[doc(hidden)]
    pub fn set_aq_r0(&mut self, aq_r0: f32) -> &mut Self {
        self.aq_r0 = aq_r0;
        self
    }
    #[doc(hidden)]
    pub fn with_matrix(mut self, matrix: u8) -> Self {
        self.matrix = matrix;
        self
    }
    #[doc(hidden)]
    pub fn set_matrix(&mut self, matrix: u8) -> &mut Self {
        self.matrix = matrix;
        self
    }

    pub(crate) fn lowered(&self) -> LossyConfig {
        let t = self.clone();
        LossyConfig {
            color: t.color,
            channel_layouts: t.channel_layouts,
            compact_streams: t.compact_streams,
            stripe_block_rows: t.stripe_block_rows,
            entropy: t.entropy,
            exact_blocks: t.exact_blocks,
            small_transforms: t.small_transforms,
            freq_zero_bias: t.freq_zero_bias,
            adaptive_partitions: t.adaptive_partitions,
            qybr_params: t.qybr_params,
            ac_scale: t.ac_scale,
            local_ans_contexts: t.local_ans_contexts,
            coding_defaults: t.coding_defaults,
            model_references: t.model_references,
            dc_coverage: t.dc_coverage,
            round: t.round,
            max_ac_tables: t.max_ac_tables,
            channel_mul: t.channel_mul,
            aq_gamma: t.aq_gamma,
            aq_r0: t.aq_r0,
            matrix: t.matrix,
            #[cfg(feature = "lab")]
            lf_pred: t.lab.lf_pred,
            #[cfg(feature = "lab")]
            rdoq_lambda: t.lab.rdoq_lambda,
            #[cfg(feature = "lab")]
            rdoq_policy: t.lab.rdoq_policy,
            #[cfg(feature = "lab")]
            trellis: t.lab.trellis,
            #[cfg(feature = "lab")]
            aq_map: t.lab.aq_map,
            #[cfg(feature = "lab")]
            aq_field: t.lab.aq_field,
            #[cfg(feature = "lab")]
            seed_bank: t.lab.seed_bank,
            #[cfg(feature = "lab")]
            seed_exact: t.lab.seed_exact,
            #[cfg(feature = "lab")]
            lab: t.lab.switches,
            ..LossyConfig::default()
        }
    }
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;

    /// The configuration is a stack value; boxed tuning keeps it that way in
    /// every feature combination.
    #[test]
    fn size_budget() {
        assert!(
            core::mem::size_of::<ImiEncoderConfig>() <= 128,
            "ImiEncoderConfig is {} bytes",
            core::mem::size_of::<ImiEncoderConfig>()
        );
        assert!(core::mem::size_of::<Coder>() <= 16);
    }

    /// Lowering an untouched configuration gives the coders' own defaults,
    /// so the byte gate's default encodes are unchanged.
    #[test]
    fn lowering_defaults_are_the_coders_defaults() {
        let cfg = ImiEncoderConfig::default();
        assert_eq!(cfg.lossless_config(), crate::v1::EncodeConfig::default());
        assert_eq!(cfg.lossy_config(), LossyConfig::default());
        assert_eq!(cfg.quick_config(), QuickConfig::default());
        let tuned = ImiEncoderConfig::default()
            .with_lossless_tuning(LosslessTuning::default())
            .with_lossy_tuning(LossyTuning::default());
        assert_eq!(tuned.lossless_config(), crate::v1::EncodeConfig::default());
        assert_eq!(tuned.lossy_config(), LossyConfig::default());
    }

    #[test]
    fn quality_switches_to_lossy() {
        let cfg = ImiEncoderConfig::default().with_quality(80.0);
        assert!(matches!(cfg.coder(), Coder::Lossy(LossyQuality::Scale(q)) if q == 80.0));
        assert!(!cfg.is_exact());
        assert!(cfg.with_coder(Coder::Lossless).is_exact());
        let near = ImiEncoderConfig::lossless()
            .with_lossless_tuning(LosslessTuning::default().with_max_error(2));
        assert!(!near.is_exact());
    }
}
