//! zencodec configuration and jobs for encoding and decoding.
//!
//! Pixels are passed through with their native stride and sample bits; this
//! adapter performs no color conversion or alpha ablation. Gray/GA/RGB/RGBA
//! accept all eleven full-width sample types for lossless coding. Decoding
//! beyond U8/U16/F16 requires `extended`. Native Oklab/OklabAlpha F32, CMYK
//! U8 and all four shared alpha modes are supported. Other layouts return
//! `Unsupported` instead of being relabelled.
//!
//! Default executors use the existing whole-image encoders. Cancellation is checked
//! within lossless pixel/unit and lossy transform/unit pipelines. Long refinement
//! kernels and finalizers check at boundaries. Adaptive lossless stills admit a
//! conservative owned-capacity plan before analysis. Lossy and animation jobs
//! refuse working-memory caps. For
//! bounded, caller-driven output use `crate::stream_encode::GroupEncodeSession`.
//! `ImiEncoderConfig::with_row_groups` exposes this fixed lossless backend
//! through zencodec row push while retaining the encoded output required
//! by the trait.

#[cfg(feature = "std")]
#[cfg(feature = "encode")]
mod bounded;
mod decode;
#[cfg(all(feature = "encode", feature = "zenpsy"))]
pub(crate) use decode::pixel_format_for;
#[cfg(feature = "encode")]
mod encode;
#[cfg(feature = "encode")]
mod groups;
#[cfg(feature = "encode")]
mod memory;
#[cfg(all(feature = "std", feature = "encode"))]
mod retained;
#[cfg(feature = "encode")]
mod rows;
mod timing;
#[cfg(feature = "std")]
#[cfg(feature = "encode")]
pub use bounded::Scratch;
pub use decode::{
    AnimationDecoder, BufferedPullDecoder, DecodeConfig, DecodeError, DecodeRequest,
    DecodedFrameMetadata, DecodedMetadata, DecodedRaster, ImageDecoder, RowDecoder,
};
#[cfg(feature = "std")]
pub use decode::{FeedDecoder, FeedStatus};
#[cfg(feature = "encode")]
pub use encode::AnimationEncoder;
#[cfg(feature = "encode")]
pub use groups::GroupEncoder;

#[cfg(feature = "encode")]
use crate::Metadata;
use crate::{Channels, Error, ImageInfo, SampleType};
#[cfg(feature = "encode")]
use crate::{Coder, ImiEncoderConfig, LossyQuality, RowGroups};
#[cfg(feature = "encode")]
use how_far::Stop;
use zencodec::advanced::ImageFormatDefinition;
#[cfg(feature = "encode")]
use zencodec::encode::{
    EncodeCapabilities, EncodeDeclaration, EncodeJob, EncodeOutput, EncodePlan, Encoder,
    EncoderConfig, Fidelity, InputRetention, LossyTarget, OutputTiming, RowEncoder,
};
#[cfg(feature = "encode")]
use zencodec::output_patch::OutputFinish;
#[cfg(feature = "encode")]
use zencodec::{ImageFormat, ResourceLimits};
use zenpixels::{
    AlphaMode, BitPacking, ChannelOrder, ColorSpace, PixelFormat, PixelView, SampleLayout,
    SignalRange, Transfer,
};

/// IMI registration for zencodec's downstream format extension point.
/// The identifier stays `imij`, the crate's name; `image/x-imij` remains an
/// accepted MIME type.
pub static FORMAT: ImageFormatDefinition = ImageFormatDefinition::new(
    "imij",
    None,
    "IMI",
    "imi",
    &["imi", "imij"],
    "image/x-imi",
    &["image/x-imi", "image/x-imij"],
    true,
    true,
    true,
    true,
    8,
    |data| data.starts_with(b"\x89IMI\r\n\x1a\n"),
);

const GRAY_SRGB_ALPHA: ColorSpace =
    ColorSpace::gray(Transfer::Srgb, SignalRange::Full, AlphaMode::Straight, None);
const GRAY_LINEAR_ALPHA: ColorSpace = ColorSpace::gray(
    Transfer::Linear,
    SignalRange::Full,
    AlphaMode::Straight,
    None,
);
const CMYK_NO_ICC: ColorSpace = ColorSpace::cmyk(false, AlphaMode::None, None);

const BASELINE_FORMATS: usize = 13;
// Keep the baseline prefix and preference order stable. Each additional
// full-width storage type supports the same four linear layouts.
macro_rules! pixel_formats {
    ($($sample:ident),*) => {
        &[
            PixelFormat::GRAY8_SRGB,
            PixelFormat::GRAYA8_SRGB,
            PixelFormat::RGB8_SRGB,
            PixelFormat::RGBA8_SRGB,
            PixelFormat::GRAY16_SRGB,
            PixelFormat::new_const(SampleLayout::GRAYA16, GRAY_SRGB_ALPHA),
            PixelFormat::RGB16_SRGB,
            PixelFormat::RGBA16_SRGB,
            PixelFormat::new_const(SampleLayout::GRAYF16, ColorSpace::GRAY_LINEAR),
            PixelFormat::new_const(SampleLayout::GRAYAF16, GRAY_LINEAR_ALPHA),
            PixelFormat::RGBF16_LINEAR,
            PixelFormat::RGBAF16_LINEAR,
            PixelFormat::new_const(SampleLayout::CMYK8, CMYK_NO_ICC),
            PixelFormat::GRAYF32_LINEAR,
            PixelFormat::new_const(SampleLayout::GRAYAF32, GRAY_LINEAR_ALPHA),
            PixelFormat::RGBF32_LINEAR,
            PixelFormat::RGBAF32_LINEAR,
            PixelFormat::OKLAB_F32,
            PixelFormat::OKLABA_F32,
            $(
                linear(zenpixels::SampleType::$sample, ChannelOrder::Gray, ColorSpace::GRAY_LINEAR),
                linear(zenpixels::SampleType::$sample, ChannelOrder::GrayAlpha, GRAY_LINEAR_ALPHA),
                linear(zenpixels::SampleType::$sample, ChannelOrder::Rgb, ColorSpace::LINEAR_SRGB),
                linear(zenpixels::SampleType::$sample, ChannelOrder::Rgba, ColorSpace::LINEAR_SRGB_ALPHA),
            )*
        ]
    };
}

const fn linear(
    sample: zenpixels::SampleType,
    order: ChannelOrder,
    color: ColorSpace,
) -> PixelFormat {
    PixelFormat::new_const(SampleLayout::new(sample, order), color)
}

const PIXEL_FORMATS: &[PixelFormat] = pixel_formats!(I8, I16, I32, I64, U32, U64, F64);

#[cfg(feature = "encode")]
const ENCODE_CAPS: EncodeCapabilities = EncodeCapabilities::new()
    .with_animation(true)
    .with_push_rows(true)
    // Row groups (`group_rows`, `quick_rows*`) stream; see `EncodeJob::row_encoder`.
    .with_streaming_output(true)
    .with_icc(true)
    .with_exif(true)
    .with_xmp(true)
    .with_cicp(true)
    .with_lossy(true)
    .with_lossless(true)
    .with_native_gray(true)
    .with_native_16bit(true)
    .with_native_f32(true)
    .with_native_alpha(true)
    .with_enforces_max_pixels(true)
    .with_effort_range(0, 10)
    .with_quality_range(0.0, 100.0);

/// The working allowance `with_prefer_streaming` gives the row groups it
/// selects.
#[cfg(feature = "encode")]
const PREFERRED_GROUP_WORKING_BYTES: usize = 64 << 20;

#[cfg(feature = "encode")]
fn set_lossless_mode(config: ImiEncoderConfig, lossless: bool) -> ImiEncoderConfig {
    if lossless {
        let tuning = config
            .lossless_tuning()
            .filter(|t| t.max_error != [0; 4])
            .map(|t| t.clone().with_channel_max_errors([0; 4]));
        let cfg = config.with_coder(Coder::Lossless);
        match tuning {
            Some(t) => cfg.with_lossless_tuning(t),
            None => cfg,
        }
    } else if config.coder().is_lossless() {
        config.with_quality(LossyQuality::Scale(80.0))
    } else {
        config
    }
}

#[cfg(feature = "encode")]
#[track_caller]
fn trace_encode_result<T>(
    run: impl FnOnce() -> Result<T, crate::At<Error>>,
) -> Result<T, crate::At<Error>> {
    run().map_err(|error| {
        if error.frame_count() == 0 {
            error.set_crate_info(crate::at_crate_info()).at()
        } else {
            error
        }
    })
}

/// Generic quality maps to IMI's calibrated SSIMULACRA2 target and switches
/// the coder to lossy; the codec-specific target is IMI's quantizer scale. A
/// zensim target has no IMI calibration: it keeps the configuration's lossy
/// target (the default scale when the coder was lossless), visible through
/// `resolved_target_fidelity`, as zencodec's best-effort API requires.
#[cfg(feature = "encode")]
impl EncoderConfig for ImiEncoderConfig {
    type Error = crate::At<Error>;
    type Job = EncodeRequest;

    fn format() -> ImageFormat {
        ImageFormat::Custom(&FORMAT)
    }
    fn supported_pixel_formats() -> &'static [PixelFormat] {
        PIXEL_FORMATS
    }
    fn capabilities() -> &'static EncodeCapabilities {
        &ENCODE_CAPS
    }
    fn with_generic_effort(self, effort: i32) -> Self {
        self.with_effort(effort as f32)
    }
    fn with_fidelity(self, fidelity: Fidelity) -> Self {
        match fidelity {
            Fidelity::Lossless => set_lossless_mode(self, true),
            Fidelity::Lossy(LossyTarget::ApproxSsim2(q)) => {
                self.with_quality(LossyQuality::Ssim2(q))
            }
            Fidelity::Lossy(LossyTarget::ApproxButteraugli(distance)) => {
                self.with_quality(LossyQuality::Butteraugli {
                    distance,
                    norm: crate::ButteraugliNorm::Max,
                })
            }
            Fidelity::Lossy(LossyTarget::CodecSpecificQuality(q)) => {
                self.with_quality(LossyQuality::Scale(q))
            }
            _ => set_lossless_mode(self, false),
        }
    }
    /// With `true`, an exact lossless configuration at the default effort
    /// and without row groups of its own encodes whole-width, one-row
    /// groups whose output streams after `row_encoder`. Applied when the job is
    /// created. Row groups refuse effort tuning and lossy targets, which keep
    /// the whole-image encoder.
    fn with_prefer_streaming(mut self, prefer: bool) -> Self {
        self.set_prefer_streaming(Some(prefer));
        self
    }
    fn prefers_streaming(&self) -> Option<bool> {
        self.prefer_streaming()
    }
    fn generic_effort(&self) -> Option<i32> {
        Some(self.effort() as i32)
    }
    fn resolved_target_fidelity(&self) -> Option<Fidelity> {
        self.fidelity()
    }
    fn job(mut self) -> EncodeRequest {
        if self.prefer_streaming() == Some(true)
            && self.row_groups().is_none()
            && self.coder() == Coder::Lossless
            && self.is_exact()
            && self.effort() == crate::config::DEFAULT_EFFORT
        {
            self = self.with_row_groups(Some(RowGroups::new(
                u32::MAX,
                1,
                PREFERRED_GROUP_WORKING_BYTES,
            )));
        }
        EncodeRequest {
            config: self,
            #[cfg(feature = "std")]
            scratch: None,
            #[cfg(feature = "std")]
            prepared: std::sync::Mutex::new(None),
            progress: None,
            limits: ResourceLimits::none(),
            metadata: zencodec::Metadata::none(),
            color_origin: None,
            policy: zencodec::encode::EncodePolicy::none(),
            canvas: None,
            loop_count: None,
            input_format: None,
        }
    }
}

/// Per-operation limits, pulse and retained metadata.
#[cfg(feature = "encode")]
pub struct EncodeRequest {
    config: ImiEncoderConfig,
    /// Bounded lossy encoding ([`Self::with_scratch`]): where its scratch lives.
    #[cfg(feature = "std")]
    scratch: Option<Scratch>,
    #[cfg(feature = "std")]
    prepared: std::sync::Mutex<Option<alloc::boxed::Box<retained::Prepared>>>,
    progress: Option<how_far::SharedPulse>,
    limits: ResourceLimits,
    metadata: zencodec::Metadata,
    color_origin: Option<zenpixels::ColorOrigin>,
    policy: zencodec::encode::EncodePolicy,
    canvas: Option<(u32, u32)>,
    loop_count: Option<u32>,
    input_format: Option<PixelFormat>,
}

#[cfg(feature = "encode")]
impl EncodeJob for EncodeRequest {
    type Error = crate::At<Error>;
    type Enc = ImageEncoder;
    type RowEnc = RowPushEncoder;
    type AnimationFrameEnc = AnimationEncoder;

    fn with_pulse(mut self, pulse: how_far::SharedPulse) -> Self {
        self.invalidate_preparation();
        self.progress = Some(pulse);
        self
    }
    fn with_limits(mut self, limits: ResourceLimits) -> Self {
        self.invalidate_preparation();
        self.limits = limits;
        self
    }
    fn resource_limits(&self) -> Option<ResourceLimits> {
        Some(self.limits)
    }
    fn try_set_policy(
        &mut self,
        policy: zencodec::encode::EncodePolicy,
    ) -> Result<(), zencodec::UnsupportedOperation> {
        if policy == zencodec::encode::EncodePolicy::none() {
            return Ok(());
        }
        if policy.strict.is_some()
            || policy
                .color
                .is_some_and(|p| p != zencodec::ColorEmitPolicy::Verbatim)
        {
            return Err(zencodec::UnsupportedOperation::EncodePolicy);
        }
        self.invalidate_preparation();
        self.policy = policy;
        Ok(())
    }
    fn with_unfiltered_metadata(mut self, metadata: zencodec::Metadata) -> Self {
        self.invalidate_preparation();
        self.metadata = metadata;
        self
    }
    fn with_canvas_size(mut self, width: u32, height: u32) -> Self {
        self.invalidate_preparation();
        self.canvas = Some((width, height));
        self
    }
    fn with_loop_count(mut self, count: Option<u32>) -> Self {
        self.invalidate_preparation();
        self.loop_count = count;
        self
    }
    #[cfg(feature = "std")]
    fn plan_encode(
        &self,
        declaration: &EncodeDeclaration,
    ) -> Result<EncodePlan, zencodec::encode::BoxedError> {
        self.plan_retained(declaration)
            .map_err(|e| alloc::boxed::Box::new(e) as zencodec::encode::BoxedError)
    }

    fn encoder(self) -> Result<ImageEncoder, crate::At<Error>> {
        trace_encode_result(|| {
            self.validate()?;
            Ok(ImageEncoder { job: self })
        })
    }
    fn row_encoder(
        mut self,
        declaration: &EncodeDeclaration,
    ) -> Result<RowPushEncoder, crate::At<Error>> {
        trace_encode_result(|| {
            self.validate()?;
            declaration
                .validate_format()
                .map_err(|_| Error::InvalidInput("invalid pixel format declaration"))?;
            declaration
                .validate_exact_depth()
                .map_err(|_| Error::Unsupported("exact-depth declaration"))?;
            let width = declaration.width;
            let height = declaration.height;
            if width == 0 || height == 0 {
                return Err(Error::InvalidInput("zero image width or height").into());
            }
            if self.canvas.is_some_and(|c| c != (width, height)) {
                return Err(Error::InvalidInput("row canvas mismatch").into());
            }
            if self
                .input_format
                .as_ref()
                .is_some_and(|f| f != &declaration.pixel_format)
            {
                return Err(Error::InvalidInput("input format mismatch").into());
            }

            #[cfg(feature = "std")]
            if self.is_bounded() {
                let has_prepared = self
                    .prepared
                    .get_mut()
                    .unwrap_or_else(|e| e.into_inner())
                    .is_some();
                if has_prepared {
                    let (plan, active) = self.take_retained(declaration)?;
                    return Ok(RowPushEncoder {
                        job: self,
                        plan,
                        rows: None,
                        spool: None,
                        retained: Some(active),
                        failed: None,
                    });
                }
                self.canvas = Some((width, height));
                self.input_format = Some(declaration.pixel_format.clone());
                self.configure_threads();
                let spool = bounded::RowSpool::declared(&self, declaration.pixel_format.clone())?;
                let plan = EncodePlan::rows(OutputTiming::AT_FINISH)
                    .with_retention(InputRetention::FullFrame);
                return Ok(RowPushEncoder {
                    job: self,
                    plan,
                    rows: None,
                    spool: Some(spool),
                    retained: None,
                    failed: None,
                });
            }

            if self.config.row_groups().is_none() {
                return Err(Error::Unsupported(
                    zencodec::UnsupportedOperation::RowLevelEncode.name(),
                )
                .into());
            }
            self.canvas = Some((width, height));
            self.input_format = Some(declaration.pixel_format.clone());
            let rows = rows::RowEncoder::declared(&self, declaration.pixel_format.clone(), 0)?;
            let plan = EncodePlan::rows(OutputTiming::streaming(0))
                .with_retention(InputRetention::BoundedStrip { max_rows: 1 });
            Ok(RowPushEncoder {
                job: self,
                plan,
                rows: Some(rows),
                #[cfg(feature = "std")]
                spool: None,
                #[cfg(feature = "std")]
                retained: None,
                failed: None,
            })
        })
    }
    fn animation_frame_encoder(mut self) -> Result<AnimationEncoder, crate::At<Error>> {
        trace_encode_result(|| {
            self.invalidate_preparation();
            AnimationEncoder::new(self).map_err(|error| error.traced())
        })
    }
}

#[cfg(feature = "encode")]
impl EncodeRequest {
    fn invalidate_preparation(&mut self) {
        #[cfg(feature = "std")]
        {
            *self.prepared.get_mut().unwrap_or_else(|e| e.into_inner()) = None;
        }
    }

    #[cfg(feature = "std")]
    pub fn with_scratch(mut self, scratch: Scratch) -> Self {
        self.invalidate_preparation();
        self.scratch = Some(scratch);
        self
    }

    pub(crate) fn group_config(
        &self,
        name: &'static str,
    ) -> Result<crate::stream_encode::GroupEncodeConfig, Error> {
        let groups = self.config.row_groups().ok_or(Error::Unsupported(name))?;
        crate::stream_encode::GroupEncodeConfig::from_config(&self.config, groups)
    }

    #[cfg(feature = "std")]
    pub(crate) fn is_bounded(&self) -> bool {
        self.scratch.is_some()
    }
    #[cfg(not(feature = "std"))]
    pub(crate) fn is_bounded(&self) -> bool {
        false
    }

    /// Retain historical color independently of current pixel color/ICC.
    /// This is per-job metadata persisted in the ancillary `cORg` chunk.
    pub fn with_color_origin(mut self, origin: zenpixels::ColorOrigin) -> Self {
        self.invalidate_preparation();
        self.color_origin = Some(origin);
        self
    }

    /// Describe the rows supplied to [`Self::group_encoder`].
    pub fn with_input_format(mut self, format: PixelFormat) -> Self {
        self.invalidate_preparation();
        self.input_format = Some(format);
        self
    }

    /// Observe encoding through how-far phases and completed work.
    pub fn with_progress(mut self, pulse: how_far::SharedPulse) -> Self {
        self.invalidate_preparation();
        self.progress = Some(pulse);
        self
    }

    fn validate(&self) -> Result<(), Error> {
        self.check_stop()?;
        let bounded = self.is_bounded();
        if bounded && self.config.coder().is_lossless() {
            return Err(Error::Unsupported("bounded lossy encoding is lossy"));
        }
        if self.limits.max_memory_bytes.is_some() && self.config.row_groups().is_none() && !bounded
        {
            match self.config.coder() {
                Coder::Lossy(_) => {
                    return Err(Error::Unsupported("lossy encoder working-memory limit"));
                }
                Coder::Lossless => memory::supported(&self.config.lossless_config())?,
            }
        }
        if let Some(groups) = self.config.row_groups() {
            if groups.columns == 0 {
                return Err(Error::InvalidInput("zero row group width"));
            }
            if !self.config.coder().is_lossless()
                || self.config.effort() != crate::config::DEFAULT_EFFORT
            {
                return Err(Error::Unsupported(
                    "lossy fidelity or effort tuning in group row encoder",
                ));
            }
        }
        if self
            .policy
            .color
            .is_some_and(|p| p != zencodec::ColorEmitPolicy::Verbatim)
        {
            return Err(Error::Unsupported("color-carrier rewriting in IMI adapter"));
        }
        Ok(())
    }
    fn configure_threads(&mut self) {
        if self.config.threads().is_some() {
            return;
        }
        let threads = if self.limits.threading.is_parallel() {
            #[cfg(feature = "rayon")]
            {
                rayon::current_num_threads()
            }
            #[cfg(not(feature = "rayon"))]
            {
                1
            }
        } else {
            1
        };
        self.config = self.config.clone().with_threads(threads);
    }
    fn check_stop(&self) -> Result<(), Error> {
        if self.progress.as_ref().is_some_and(|p| p.check().is_err()) {
            Err(Error::Cancelled)
        } else {
            Ok(())
        }
    }
}

/// zencodec operations by [`name`](zencodec::UnsupportedOperation::name),
/// for [`Error::source`](core::error::Error::source): refusals carry the name
/// as `Error::Unsupported` and stay typed for zencodec callers.
static OPERATIONS: [zencodec::UnsupportedOperation; 17] = {
    use zencodec::UnsupportedOperation as Op;
    [
        Op::RowLevelEncode,
        Op::PullEncode,
        Op::FinishPatches,
        Op::AnimationEncode,
        Op::AnimationTiming,
        Op::DecodePolicy,
        Op::EncodePolicy,
        Op::PushDecode,
        Op::RowLevelDecode,
        Op::AnimationDecode,
        Op::PixelFormat,
        Op::MultiImageDecode,
        Op::GainMapEncode,
        Op::Inventory,
        Op::IncrementalDecode,
        Op::SeekableDecode,
        Op::EncodePlanning,
    ]
};

/// The zencodec operation whose `name()` is `name`.
pub(crate) fn operation(name: &str) -> Option<&'static zencodec::UnsupportedOperation> {
    OPERATIONS.iter().find(|op| op.name() == name)
}

impl zencodec::errors::CategorizedError for Error {
    fn codec_name(&self) -> Option<&'static str> {
        Some("imij")
    }
    fn category(&self) -> zencodec::ErrorCategory {
        use zencodec::enough::StopReason;
        use zencodec::errors::{
            CodecIoKind, ErrorCategory, ImageError, InvalidKind, RequestError, ResourceError,
            UnsupportedImageKind,
        };
        match self {
            Error::NotImij => {
                ErrorCategory::Image(ImageError::Unsupported(UnsupportedImageKind::Type))
            }
            Error::Corrupt(msg) if msg.starts_with("truncated") => {
                ErrorCategory::Image(ImageError::UnexpectedEof)
            }
            Error::Corrupt(_) => ErrorCategory::Image(ImageError::Malformed),
            Error::Unsupported(name) => {
                if let Some(&op) = operation(name) {
                    ErrorCategory::Request(RequestError::Unsupported(op))
                } else {
                    ErrorCategory::Image(ImageError::Unsupported(UnsupportedImageKind::Feature))
                }
            }
            Error::TooLarge => ErrorCategory::Resource(ResourceError::OutOfMemory),
            Error::InvalidInput(_) => {
                ErrorCategory::Request(RequestError::Invalid(InvalidKind::Parameters))
            }
            Error::Read => ErrorCategory::Io(CodecIoKind::opaque()),
            Error::Cancelled => ErrorCategory::Stopped(StopReason::Cancelled),
        }
    }
}

/// Whole-image one-shot executor; no hidden row buffer or I/O is introduced.
#[cfg(feature = "encode")]
pub struct ImageEncoder {
    job: EncodeRequest,
}

/// Streaming row-level / declared-pull executor created by [`EncodeJob::row_encoder`].
#[cfg(feature = "encode")]
pub struct RowPushEncoder {
    job: EncodeRequest,
    plan: EncodePlan,
    rows: Option<rows::RowEncoder>,
    #[cfg(feature = "std")]
    spool: Option<bounded::RowSpool>,
    #[cfg(feature = "std")]
    retained: Option<alloc::boxed::Box<retained::Active>>,
    failed: Option<Error>,
}

#[cfg(feature = "encode")]
impl RowEncoder for RowPushEncoder {
    type Error = crate::At<Error>;

    fn reject(op: zencodec::UnsupportedOperation) -> crate::At<Error> {
        Error::Unsupported(op.name()).traced()
    }
    fn plan(&self) -> &EncodePlan {
        &self.plan
    }
    fn preferred_strip_height(&self) -> u32 {
        1
    }
    fn push_rows(&mut self, pixels: PixelView<'_>) -> Result<(), crate::At<Error>> {
        trace_encode_result(|| {
            if let Some(error) = &self.failed {
                return Err(error.clone().traced());
            }
            #[cfg(feature = "std")]
            if self.retained.take().is_some() {
                let error = Error::InvalidInput("push after declared pull");
                self.failed = Some(error.clone());
                return Err(error.traced());
            }
            self.job.invalidate_preparation();
            let result = (|| {
                self.job.check_stop()?;
                #[cfg(feature = "std")]
                if self.job.is_bounded() {
                    return self.push_bounded(&pixels);
                }
                let rows = self
                    .rows
                    .as_mut()
                    .ok_or(Error::InvalidInput("missing row encoder"))?;
                rows.push(&self.job, pixels, 0)
            })();
            if let Err(error) = &result {
                #[cfg(feature = "std")]
                {
                    self.spool = None;
                }
                self.failed = Some(error.clone());
            }
            result.map_err(|error| error.traced())
        })
    }
    #[cfg(feature = "std")]
    fn pull_rows(
        &mut self,
        rows: &mut dyn zencodec::encode::EncodeRows,
        pulse: Option<&dyn zencodec::Pulse>,
    ) -> Result<zencodec::encode::PullProgress, crate::At<Error>> {
        trace_encode_result(|| {
            self.pull_retained(rows, pulse)
                .map_err(|error| error.traced())
        })
    }
    fn pending_output(&self) -> &[u8] {
        #[cfg(feature = "std")]
        if let Some(active) = self.retained.as_ref() {
            return active.pending_output();
        }
        self.rows.as_ref().map_or(&[], |r| r.pending())
    }
    fn consume_output(&mut self, n: usize) {
        #[cfg(feature = "std")]
        if let Some(active) = self.retained.as_mut() {
            active.consume_output(n);
            return;
        }
        if let Some(rows) = self.rows.as_mut() {
            rows.consume(n);
        }
    }
    fn take_output(&mut self, into: &mut alloc::vec::Vec<u8>) {
        #[cfg(feature = "std")]
        if let Some(active) = self.retained.as_mut() {
            active.take_output(into);
            return;
        }
        if let Some(rows) = self.rows.as_mut() {
            rows.take(into);
        }
    }
    fn finish_output(mut self) -> Result<OutputFinish<EncodeOutput>, crate::At<Error>> {
        trace_encode_result(|| {
            if let Some(error) = self.failed {
                return Err(error.traced());
            }
            self.job.check_stop()?;
            #[cfg(feature = "std")]
            if let Some(active) = self.retained.take() {
                return (*active)
                    .finish()
                    .map(OutputFinish::forward)
                    .map_err(|error| error.traced());
            }
            #[cfg(feature = "std")]
            if self.job.is_bounded() {
                let spool = self.spool.take().ok_or(Error::InvalidInput("no rows"))?;
                let data = spool.finish(&self.job)?;
                self.job.check_stop()?;
                return Ok(OutputFinish::forward(EncodeOutput::new(
                    data,
                    ImageFormat::Custom(&FORMAT),
                )));
            }
            let data = self
                .rows
                .take()
                .ok_or(Error::InvalidInput("no rows"))?
                .finish()?;
            self.job.check_stop()?;
            Ok(OutputFinish::forward(EncodeOutput::new(
                data,
                ImageFormat::Custom(&FORMAT),
            )))
        })
    }
}

#[cfg(feature = "encode")]
impl Encoder for ImageEncoder {
    type Error = crate::At<Error>;
    fn reject(op: zencodec::UnsupportedOperation) -> crate::At<Error> {
        Error::Unsupported(op.name()).traced()
    }
    fn encode(mut self, pixels: PixelView<'_>) -> Result<EncodeOutput, crate::At<Error>> {
        trace_encode_result(|| {
            self.job.invalidate_preparation();
            if self.job.config.row_groups().is_some() {
                if self
                    .job
                    .canvas
                    .is_some_and(|c| c != (pixels.width(), pixels.height()))
                {
                    return Err(Error::InvalidInput("row canvas mismatch").into());
                }
                let decl = EncodeDeclaration::new(
                    pixels.width(),
                    pixels.height(),
                    pixels.format().clone(),
                );
                let mut row_enc = self.job.row_encoder(&decl)?;
                row_enc.push_rows(pixels)?;
                return row_enc.finish();
            }
            let job = &mut self.job;
            job.check_stop()?;
            job.limits
                .check_dimensions(pixels.width(), pixels.height())
                .map_err(|_| Error::TooLarge)?;
            job.limits
                .check_total_pixels(u64::from(pixels.width()) * u64::from(pixels.height()))
                .map_err(|_| Error::TooLarge)?;
            job.limits.check_frames(1).map_err(|_| Error::TooLarge)?;
            let (strided, stride) = pixels.to_strided_bytes().map_err(|_| Error::TooLarge)?;
            job.limits
                .check_input_size(strided.len() as u64)
                .map_err(|_| Error::TooLarge)?;
            job.configure_threads();
            #[cfg(feature = "std")]
            if job.is_bounded() {
                let data = job.encode_bounded_slice(&pixels)?;
                job.check_stop()?;
                return Ok(EncodeOutput::new(data, ImageFormat::Custom(&FORMAT)));
            }
            if let Some(limit) = job.limits.max_memory_bytes {
                let (channels, sample) = encode_storage(pixels.format())?;
                let shape = ImageInfo::new(pixels.width(), pixels.height(), channels, sample);
                let context_icc = format_icc(pixels.format());
                let metadata_bytes = [
                    job.metadata.icc_profile.as_deref(),
                    job.metadata.exif.as_deref(),
                    job.metadata.xmp.as_deref(),
                    context_icc,
                    job.color_origin
                        .as_ref()
                        .and_then(|o| o.icc())
                        .map(AsRef::as_ref),
                ]
                .iter()
                .flatten()
                .map(|v| v.len() as u128)
                .sum();
                let planned = u128::from(memory::lossless_bytes(
                    &shape,
                    &job.config.lossless_config(),
                    metadata_bytes,
                )?);
                if planned > u128::from(limit) {
                    return Err(Error::TooLarge.into());
                }
            }
            let (info, meta) = encode_description(
                &pixels,
                &job.metadata,
                &job.policy,
                job.color_origin.as_ref(),
            )?;
            let pulse = job
                .progress
                .as_ref()
                .map_or(&how_far::NoPulse as &dyn how_far::Pulse, |p| p.as_pulse());
            let data = job.config.encode_samples_with_progress_raw(
                crate::ImageRef::new(&strided, stride, &info),
                &meta,
                pulse,
            )?;
            job.check_stop()?;
            job.limits
                .check_output_size(data.len() as u64)
                .map_err(|_| Error::TooLarge)?;
            Ok(EncodeOutput::new(data, ImageFormat::Custom(&FORMAT)))
        })
    }
}

#[cfg(feature = "encode")]
pub(crate) fn format_icc(format: &PixelFormat) -> Option<&[u8]> {
    match format.color() {
        ColorSpace::Icc { profile, .. } => Some(profile.as_ref()),
        ColorSpace::Cmyk { icc: Some(icc), .. } => Some(icc.as_ref()),
        _ => None,
    }
}

#[cfg(feature = "encode")]
fn encode_description(
    pixels: &PixelView<'_>,
    meta: &zencodec::Metadata,
    policy: &zencodec::encode::EncodePolicy,
    origin: Option<&zenpixels::ColorOrigin>,
) -> Result<(ImageInfo, Metadata), Error> {
    encode_description_for(
        pixels.format(),
        (pixels.width(), pixels.height()),
        meta,
        policy,
        origin,
    )
}

fn encode_storage(format: &PixelFormat) -> Result<(Channels, SampleType), Error> {
    let layout = format.layout();
    if layout.packing() != BitPacking::Full {
        return Err(Error::Unsupported("packed pixel layout in IMI adapter"));
    }
    let channels = match layout.order() {
        ChannelOrder::Gray => Channels::Gray,
        ChannelOrder::GrayAlpha => Channels::GrayAlpha,
        ChannelOrder::Rgb => Channels::Rgb,
        ChannelOrder::Rgba | ChannelOrder::Rgbx => Channels::Rgba,
        ChannelOrder::Oklab => Channels::Oklab,
        ChannelOrder::OklabA => Channels::OklabAlpha,
        ChannelOrder::Cmyk => Channels::Cmyk,
        ChannelOrder::Generic(1) => Channels::Scalar,
        _ => return Err(Error::Unsupported("pixel channel layout in IMI adapter")),
    };
    let sample = match layout.sample() {
        zenpixels::SampleType::U8 => SampleType::U8,
        zenpixels::SampleType::U16 => SampleType::U16,
        zenpixels::SampleType::F16 => SampleType::F16,
        zenpixels::SampleType::F32 => SampleType::F32,
        zenpixels::SampleType::I8 => SampleType::I8,
        zenpixels::SampleType::I16 => SampleType::I16,
        zenpixels::SampleType::I32 => SampleType::I32,
        zenpixels::SampleType::I64 => SampleType::I64,
        zenpixels::SampleType::U32 => SampleType::U32,
        zenpixels::SampleType::U64 => SampleType::U64,
        zenpixels::SampleType::F64 => SampleType::F64,
        _ => return Err(Error::Unsupported("pixel sample type in IMI adapter")),
    };
    Ok((channels, sample))
}

#[cfg(feature = "encode")]
fn copy_metadata(bytes: &[u8]) -> Result<alloc::vec::Vec<u8>, Error> {
    let mut out = alloc::vec::Vec::new();
    out.try_reserve_exact(bytes.len())
        .map_err(|_| Error::TooLarge)?;
    out.extend_from_slice(bytes);
    Ok(out)
}

/// The IMI description of pixels: layout, sample type, alpha and the CICP
/// labels (from `meta_cicp` or the pixel format's color space).
pub(crate) fn image_info_for(
    format: &PixelFormat,
    dimensions: (u32, u32),
    meta_cicp: Option<zencodec::Cicp>,
) -> Result<ImageInfo, Error> {
    let (channels, sample) = encode_storage(format)?;
    let alpha_mode = match (channels.has_alpha(), format.alpha()) {
        (false, AlphaMode::None) => AlphaMode::Straight,
        (
            true,
            mode @ (AlphaMode::Straight
            | AlphaMode::Premultiplied
            | AlphaMode::Opaque
            | AlphaMode::Undefined),
        ) => mode,
        _ => {
            return Err(Error::Unsupported(
                "pixel alpha interpretation in IMI adapter",
            ));
        }
    };
    let cicp = match format.color() {
        ColorSpace::Rgb {
            primaries,
            transfer,
            range,
            ..
        } => {
            if channels.is_native_model() {
                return Err(Error::InvalidInput(
                    "RGB color labels on native pixel model",
                ));
            }
            let p_code = primaries.to_cicp();
            let t_code = transfer.to_cicp();
            let full_range = matches!(range, SignalRange::Full);
            let cicp = meta_cicp.unwrap_or_else(|| {
                zencodec::Cicp::new(p_code.unwrap_or(2), t_code.unwrap_or(2), 0, full_range)
            });
            if cicp.matrix_coefficients != 0
                || p_code.is_some_and(|v| v != cicp.color_primaries)
                || t_code.is_some_and(|v| v != cicp.transfer_characteristics)
                || cicp.full_range != full_range
            {
                return Err(Error::InvalidInput(
                    "CICP does not describe supplied pixels",
                ));
            }
            cicp
        }
        ColorSpace::Gray {
            transfer, range, ..
        } => {
            if channels.is_native_model() {
                return Err(Error::InvalidInput(
                    "Gray color labels on native pixel model",
                ));
            }
            let t_code = transfer.to_cicp();
            let full_range = matches!(range, SignalRange::Full);
            let cicp = meta_cicp
                .unwrap_or_else(|| zencodec::Cicp::new(2, t_code.unwrap_or(2), 0, full_range));
            if cicp.matrix_coefficients != 0
                || t_code.is_some_and(|v| v != cicp.transfer_characteristics)
                || cicp.full_range != full_range
            {
                return Err(Error::InvalidInput(
                    "CICP does not describe supplied pixels",
                ));
            }
            cicp
        }
        ColorSpace::Oklab { .. } => {
            let def = channels.default_cicp();
            let expected = zencodec::Cicp::new(
                def.color_primaries,
                def.transfer_characteristics,
                0,
                def.full_range,
            );
            if meta_cicp.is_some_and(|c| c != expected) {
                return Err(Error::InvalidInput(
                    "CICP does not describe native pixel model",
                ));
            }
            expected
        }
        ColorSpace::Cmyk { inverted, .. } => {
            if *inverted {
                return Err(Error::Unsupported("inverted CMYK in IMI adapter"));
            }
            let def = channels.default_cicp();
            let expected = zencodec::Cicp::new(
                def.color_primaries,
                def.transfer_characteristics,
                0,
                def.full_range,
            );
            if meta_cicp.is_some_and(|c| c != expected) {
                return Err(Error::InvalidInput(
                    "CICP does not describe native pixel model",
                ));
            }
            expected
        }
        ColorSpace::Icc { .. } | ColorSpace::Untagged { .. } => {
            let cicp = meta_cicp.unwrap_or(zencodec::Cicp::new(2, 2, 0, true));
            if channels == Channels::Scalar && cicp != zencodec::Cicp::new(2, 2, 0, true) {
                return Err(Error::InvalidInput(
                    "CICP does not describe native pixel model",
                ));
            }
            if cicp.matrix_coefficients != 0 {
                return Err(Error::InvalidInput(
                    "CICP does not describe supplied pixels",
                ));
            }
            cicp
        }
        _ => {
            return Err(Error::Unsupported("color space in IMI adapter"));
        }
    };
    let mut info = ImageInfo::new(dimensions.0, dimensions.1, channels, sample);
    info.alpha_mode = alpha_mode;
    info.cicp = crate::Cicp {
        color_primaries: cicp.color_primaries,
        transfer_characteristics: cicp.transfer_characteristics,
        matrix_coefficients: 0,
        full_range: cicp.full_range,
    };
    Ok(info)
}

/// The native entry points' description: `info` from the pixels and `meta`
/// as given, with the pixel format's ICC profile when `meta` has none.
#[cfg(feature = "encode")]
pub(crate) fn native_description(
    pixels: &PixelView<'_>,
    meta: &Metadata,
) -> Result<(ImageInfo, Metadata), Error> {
    let info = ImageInfo::from_pixels(pixels)?;
    let context_icc = format_icc(pixels.format());
    let mut meta = meta.clone();
    match (&meta.icc, context_icc) {
        (Some(a), Some(b)) if a.as_slice() != b => {
            return Err(Error::InvalidInput("metadata and pixel ICC disagree"));
        }
        (None, Some(b)) => meta.icc = Some(copy_metadata(b)?),
        _ => {}
    }
    Ok((info, meta))
}

impl ImageInfo {
    /// The IMI description of a [`PixelView`]: its layout, sample type,
    /// alpha mode and CICP. Fails for layouts and sample types IMI does not store.
    pub fn from_pixels(pixels: &PixelView<'_>) -> Result<Self, Error> {
        image_info_for(pixels.format(), (pixels.width(), pixels.height()), None)
    }
}

#[cfg(feature = "encode")]
fn encode_description_for(
    format: &PixelFormat,
    dimensions: (u32, u32),
    meta: &zencodec::Metadata,
    policy: &zencodec::encode::EncodePolicy,
    origin: Option<&zenpixels::ColorOrigin>,
) -> Result<(ImageInfo, Metadata), Error> {
    let info = image_info_for(format, dimensions, meta.cicp)?;
    let format_white = format.diffuse_white();
    if meta
        .diffuse_white
        .zip(format_white)
        .is_some_and(|(a, b)| a != b)
    {
        return Err(Error::InvalidInput(
            "metadata and pixel diffuse white disagree",
        ));
    }
    let fmt_icc = format_icc(format);
    if meta
        .icc_profile
        .as_deref()
        .zip(fmt_icc)
        .is_some_and(|(a, b)| a != b)
    {
        return Err(Error::InvalidInput("metadata and pixel ICC disagree"));
    }
    let icc = meta.icc_profile.as_deref().or(fmt_icc);
    let _ = policy;
    let mut output = Metadata {
        diffuse_white: meta.diffuse_white.or(format_white),
        icc: icc.map(copy_metadata).transpose()?,
        exif: meta.exif.as_deref().map(copy_metadata).transpose()?,
        xmp: meta.xmp.as_deref().map(copy_metadata).transpose()?,
        orientation: meta.orientation as u8,
        ..Metadata::default()
    };
    output.set_color_origin(origin)?;
    if let Some(cll) = meta.content_light_level {
        let mut bytes = [0; 8];
        bytes[..4]
            .copy_from_slice(&(u32::from(cll.max_content_light_level) * 10_000).to_be_bytes());
        bytes[4..].copy_from_slice(
            &(u32::from(cll.max_frame_average_light_level) * 10_000).to_be_bytes(),
        );
        output.content_light_level = Some(bytes);
    }
    if let Some(m) = meta.mastering_display {
        let mut bytes = [0; 24];
        for (i, value) in m
            .primaries_xy
            .into_iter()
            .flatten()
            .chain(m.white_point_xy)
            .enumerate()
        {
            let scaled = scaled_metadata(value, 50_000.0, u16::MAX as u64)? as u16;
            bytes[i * 2..i * 2 + 2].copy_from_slice(&scaled.to_be_bytes());
        }
        bytes[16..20].copy_from_slice(
            &(scaled_metadata(m.max_luminance, 10_000.0, u32::MAX as u64)? as u32).to_be_bytes(),
        );
        bytes[20..24].copy_from_slice(
            &(scaled_metadata(m.min_luminance, 10_000.0, u32::MAX as u64)? as u32).to_be_bytes(),
        );
        output.mastering_display = Some(bytes);
    }
    Ok((info, output))
}

#[cfg(feature = "encode")]
fn scaled_metadata(value: f32, scale: f64, max: u64) -> Result<u64, Error> {
    let value = f64::from(value) * scale + 0.5;
    if !value.is_finite() || value < 0.5 || value >= (max as f64 + 1.0) {
        return Err(Error::InvalidInput("HDR metadata out of range"));
    }
    Ok(value as u64)
}
