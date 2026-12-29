use crate::{Error, ImageInfo, Metadata, SampleType};
use alloc::{borrow::Cow, sync::Arc, vec::Vec};
use how_far::Stop;
use zencodec::decode::{
    Decode, DecodeCapabilities, DecodeJob, DecodeOutput, DecodeRowSink, DecoderConfig, OutputInfo,
    RowStrip, StreamingDecode,
};
use zencodec::{ImageFormat, ResourceLimits};
use zenpixels::{AlphaMode, ColorSpace, PixelBuf, PixelFormat, Primaries, SignalRange, Transfer};
mod animation;
#[cfg(feature = "std")]
mod feed;
mod rows;
pub use animation::{AnimationDecoder, DecodedFrameMetadata};
#[cfg(feature = "std")]
pub use feed::{FeedDecoder, FeedStatus};
pub use rows::RowDecoder;

/// Codec failures and original caller-owned sink errors.
#[derive(Debug)]
#[non_exhaustive]
pub enum DecodeError {
    Codec(Error),
    Sink(zencodec::decode::SinkError),
}
impl From<Error> for DecodeError {
    fn from(error: Error) -> Self {
        Self::Codec(error)
    }
}
impl From<Error> for crate::At<DecodeError> {
    #[track_caller]
    fn from(error: Error) -> Self {
        whereat::at!(DecodeError::Codec(error))
    }
}

impl core::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Codec(e) => e.fmt(f),
            Self::Sink(e) => e.fmt(f),
        }
    }
}
impl core::error::Error for DecodeError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        Some(match self {
            Self::Codec(e) => e,
            Self::Sink(e) => e.as_ref(),
        })
    }
}
impl zencodec::errors::CategorizedError for DecodeError {
    fn codec_name(&self) -> Option<&'static str> {
        Some("imij")
    }
    fn category(&self) -> zencodec::ErrorCategory {
        match self {
            Self::Codec(e) => e.category(),
            Self::Sink(_) => zencodec::ErrorCategory::Io(zencodec::errors::CodecIoKind::opaque()),
        }
    }
}

/// Native information retained in `DecodeOutput::extras::<DecodedMetadata>()`.
/// This preserves significant bits and fractional/wide HDR light levels that
/// the common zencodec metadata types cannot express exactly. Metadata policy
/// exclusions apply here too.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct DecodedMetadata {
    pub image: ImageInfo,
    pub metadata: Metadata,
}

/// An exact decoded raster with its active Zenpixels format and native IMI description.
#[derive(Debug)]
pub struct DecodedRaster {
    pixels: PixelBuf,
    native: DecodedMetadata,
}

impl DecodedRaster {
    /// Wrap tightly packed native-endian samples after reconstruction. The length and
    /// format are checked. An aligned allocation is adopted without copying it.
    /// Native metadata keeps descriptors that cannot be expressed in the pixel format.
    pub fn from_native(
        image: ImageInfo,
        pixels: Vec<u8>,
        metadata: Metadata,
    ) -> Result<Self, crate::At<Error>> {
        Self::wrap(image, pixels, metadata).map_err(|error| error.traced())
    }

    fn wrap(image: ImageInfo, pixels: Vec<u8>, metadata: Metadata) -> Result<Self, Error> {
        if image.checked_buffer_len() != Some(pixels.len()) {
            return Err(Error::InvalidInput("native raster length"));
        }
        let format = if image.cicp.matrix_coefficients == 0
            && !image.parametric_cicp().is_some_and(|params| {
                params.white_point().is_some() || params.hlg_rendering().is_some()
            }) {
            match common_info(&image, &metadata) {
                Ok((_, format)) => Some(format),
                Err(Error::Unsupported(_)) => None,
                Err(error) => return Err(error),
            }
        } else {
            None
        };
        let format = match format {
            Some(format) => format,
            None => {
                // Keep unsupported native descriptions as untagged data. The
                // original channel and color declarations remain in `native`.
                let count = image.channels.count() as u8;
                let layout = zenpixels::SampleLayout::try_new(
                    native_sample_type(image.sample),
                    zenpixels::ChannelOrder::Generic(count),
                )
                .map_err(|_| Error::Unsupported("native raster sample layout"))?;
                PixelFormat::new(layout, ColorSpace::untagged(count, AlphaMode::None))
                    .map_err(|_| Error::Unsupported("native raster color layout"))?
            }
        };
        let icc = match format.color() {
            ColorSpace::Icc { profile, .. }
            | ColorSpace::Cmyk {
                icc: Some(profile), ..
            } => Some(Arc::clone(profile)),
            _ => metadata.icc().map(Arc::from),
        };
        let mut pixels = PixelBuf::from_bytes(pixels, image.width, image.height, format)
            .map_err(|_| Error::TooLarge)?;
        let cicp = image.cicp();
        let cicp = image.has_specified_cicp().then_some(zenpixels::Cicp::new(
            cicp.color_primaries,
            cicp.transfer_characteristics,
            cicp.matrix_coefficients,
            cicp.full_range,
        ));
        if let Some(origin) = zenpixels::ColorOrigin::from_icc_cicp(icc, cicp) {
            pixels = pixels.with_origin(origin);
        }
        Ok(Self {
            pixels,
            native: DecodedMetadata { image, metadata },
        })
    }

    /// Borrow the exact stored samples with their active color interpretation.
    pub fn pixels(&self) -> zenpixels::PixelView<'_> {
        self.pixels.as_view()
    }

    /// Borrow the source IMI description and metadata for exact native output.
    pub fn native(&self) -> &DecodedMetadata {
        &self.native
    }
}

/// Reusable primary-image and animation settings, with native admission budgets.
/// Executors use the serial cancellable session and preserve stored orientation.
#[derive(Clone, Default)]
pub struct DecodeConfig {
    admission: crate::decode_resources::DecodePolicy,
}
impl DecodeConfig {
    /// Override codec work, metadata, unit and working-capacity budgets.
    /// Job limits are additionally enforced; neither setting relaxes the other.
    pub fn with_admission(mut self, policy: crate::decode_resources::DecodePolicy) -> Self {
        self.admission = policy;
        self
    }

    /// Enable or disable optional image integrity verification. Enabled by default.
    /// Explicitly required scoped checks and sequence reference bindings still apply.
    pub fn with_integrity_checks(mut self, verify: bool) -> Self {
        self.admission = self.admission.with_integrity_checks(verify);
        self
    }
}
static FORMATS: [ImageFormat; 1] = [ImageFormat::Custom(&super::FORMAT)];
const CAPS: DecodeCapabilities = DecodeCapabilities::new()
    .with_animation(true)
    .with_streaming(true)
    .with_icc(true)
    .with_exif(true)
    .with_xmp(true)
    .with_cicp(true)
    .with_stop(true)
    .with_native_gray(true)
    .with_native_16bit(true)
    .with_native_f32(cfg!(feature = "extended"))
    .with_native_alpha(true)
    .with_enforces_max_pixels(true)
    .with_enforces_max_input_bytes(true)
    .with_enforces_max_memory(true)
    .with_threads_supported_range(
        1,
        if cfg!(all(
            feature = "std",
            any(not(target_family = "wasm"), feature = "rayon")
        )) {
            64
        } else {
            1
        },
    );
impl DecoderConfig for DecodeConfig {
    type Error = crate::At<DecodeError>;
    type Job<'a> = DecodeRequest;
    fn formats() -> &'static [ImageFormat] {
        &FORMATS
    }
    fn supported_pixel_formats() -> &'static [PixelFormat] {
        if cfg!(feature = "extended") {
            super::PIXEL_FORMATS
        } else {
            // Extended samples and Oklab occupy the tail of the shared list.
            super::PIXEL_FORMATS.split_at(super::BASELINE_FORMATS).0
        }
    }
    fn capabilities() -> &'static DecodeCapabilities {
        &CAPS
    }
    fn job<'a>(self) -> Self::Job<'a> {
        DecodeRequest {
            config: self,
            pulse: None,
            limits: ResourceLimits::none(),
            policy: zencodec::decode::DecodePolicy::none(),
        }
    }
}

/// Per-operation decode, animation and metadata inspection.
/// Input is a complete borrowed or owned encoded slice. Push output retains one
/// row plus codec working buffers, never a hidden whole-image pixel buffer.
/// The common streaming factory also retains one output row. Consume the last
/// row successfully to complete any enabled primary bitmap checksum.
pub struct DecodeRequest {
    config: DecodeConfig,
    /// Progress and cancellation for primary-image, row, and animation decode.
    pulse: Option<how_far::SharedPulse>,
    limits: ResourceLimits,
    policy: zencodec::decode::DecodePolicy,
}
struct Description {
    native: ImageInfo,
    metadata: Metadata,
    info: zencodec::ImageInfo,
    format: PixelFormat,
    retained: u64,
}
impl Description {
    fn output(&self) -> OutputInfo {
        OutputInfo::full_decode(self.native.width, self.native.height, self.format.clone())
    }
}
impl DecodeRequest {
    /// Decode the complete primary raster and yield it as one owned batch.
    /// Use the common streaming factory when only a row at a time is needed.
    pub fn buffered_pull_decoder(
        self,
        data: Cow<'_, [u8]>,
        preferred: &[PixelFormat],
    ) -> Result<BufferedPullDecoder, crate::At<DecodeError>> {
        let pulse = self.pulse.clone();
        let output = self.decoder(data, preferred)?.decode()?;
        Ok(BufferedPullDecoder {
            output,
            pulse,
            yielded: false,
        })
    }

    fn check(&self) -> Result<(), Error> {
        if self.pulse.as_ref().is_some_and(|p| p.check().is_err()) {
            Err(Error::Cancelled)
        } else {
            Ok(())
        }
    }
    fn header(&self, data: &[u8]) -> Result<crate::Header, Error> {
        self.check()?;
        self.limits
            .check_input_size(data.len() as u64)
            .map_err(|_| Error::TooLarge)?;
        let parsed = crate::parse::header::read_header_sized(&mut crate::ByteReader::new(data))?;
        self.config
            .admission
            .check_probe(&parsed.header.info, parsed.len, data.len())?;
        let h = parsed.header;
        self.limits
            .check_dimensions(h.info.width, h.info.height)
            .map_err(|_| Error::TooLarge)?;
        self.limits
            .check_total_pixels(u64::from(h.info.width) * u64::from(h.info.height))
            .map_err(|_| Error::TooLarge)?;
        self.limits.check_frames(1).map_err(|_| Error::TooLarge)?;
        Ok(h)
    }
    fn session(
        &self,
        reserved: u64,
    ) -> Result<crate::decode_resources::DecodeSession<impl Fn() -> bool + Sync + '_>, Error> {
        let mut policy = self.config.admission;
        if !self.limits.threading.is_parallel() {
            policy = policy.with_threads(1);
        }
        if let Some(cap) = self.limits.max_memory_bytes {
            policy = policy.cap_working(cap.checked_sub(reserved).ok_or(Error::TooLarge)?);
        }
        Ok(crate::decode_resources::DecodeSession::with_cancel(
            policy,
            || self.check().is_err(),
        ))
    }
    fn describe(&self, data: &[u8], preferred: &[PixelFormat]) -> Result<Description, Error> {
        self.describe_reserved(data, preferred, 0)
    }
    fn describe_reserved(
        &self,
        data: &[u8],
        preferred: &[PixelFormat],
        reserved: u64,
    ) -> Result<Description, Error> {
        let hdr = self.header(data)?;
        let icc_authoritative = hdr.info.is_icc_authoritative(true);
        let mut session = self.session(reserved)?;
        let crate::decode_resources::Inspection {
            info: native,
            metadata,
            kind,
            count,
            loop_count,
        } = session.inspect(data, |tag| {
            Ok(match &tag {
                b"iCCP" if !self.policy.resolve_icc(true) => {
                    if icc_authoritative {
                        return Err(Error::Unsupported(
                            "dropping authoritative ICC without color conversion",
                        ));
                    }
                    false
                }
                b"cORg" => self.policy.resolve_icc(true),
                b"eXIf" => self.policy.resolve_exif(true),
                b"xMPp" => self.policy.resolve_xmp(true),
                _ => true,
            })
        })?;
        self.limits
            .check_frames(u32::try_from(count).map_err(|_| Error::TooLarge)?)
            .map_err(|_| Error::TooLarge)?;
        let retained = session
            .usage()
            .metadata_bytes
            .checked_mul(2)
            .and_then(|v| v.checked_add(session.usage().peak_planned_working_bytes))
            .ok_or(Error::TooLarge)?;
        self.limits
            .check_memory(retained.checked_add(reserved).ok_or(Error::TooLarge)?)
            .map_err(|_| Error::TooLarge)?;
        let (mut info, format) = common_info(&native, &metadata)?;
        info.sequence = match kind {
            crate::FrameKind::Still => zencodec::ImageSequence::Single,
            crate::FrameKind::Animation => zencodec::ImageSequence::Animation {
                frame_count: Some(u32::try_from(count).map_err(|_| Error::TooLarge)?),
                loop_count: Some(loop_count),
                random_access: false,
            },
            _ => zencodec::ImageSequence::Multi {
                image_count: Some(u32::try_from(count).map_err(|_| Error::TooLarge)?),
                random_access: false,
            },
        };
        let format = preferred
            .iter()
            .find(|f| *f == &format)
            .cloned()
            .unwrap_or(format);
        self.check()?;
        Ok(Description {
            native,
            metadata,
            info,
            format,
            retained,
        })
    }
}

fn alpha_mode_has_alpha(mode: AlphaMode) -> bool {
    matches!(mode, AlphaMode::Straight | AlphaMode::Premultiplied)
}

#[expect(
    clippy::ptr_arg,
    reason = "only the owned input has capacity to charge"
)]
fn owned_input_capacity(data: &Cow<'_, [u8]>) -> u64 {
    match data {
        Cow::Borrowed(_) => 0,
        Cow::Owned(bytes) => bytes.capacity() as u64,
    }
}

impl<'a> DecodeJob<'a> for DecodeRequest {
    type Error = crate::At<DecodeError>;
    type Dec = ImageDecoder<'a>;
    type StreamDec = RowDecoder<'a>;
    type AnimationFrameDec = AnimationDecoder;

    fn with_pulse(mut self, pulse: how_far::SharedPulse) -> Self {
        self.pulse = Some(pulse);
        self
    }
    fn with_limits(mut self, limits: ResourceLimits) -> Self {
        self.limits = limits;
        self
    }
    fn try_set_policy(
        &mut self,
        policy: zencodec::decode::DecodePolicy,
    ) -> Result<(), zencodec::UnsupportedOperation> {
        self.policy = policy;
        Ok(())
    }
    fn probe(&self, data: &[u8]) -> Result<zencodec::ImageInfo, crate::At<DecodeError>> {
        let header = self.header(data)?;
        let mut info = zencodec::ImageInfo::new(
            header.info.width,
            header.info.height,
            ImageFormat::Custom(&super::FORMAT),
        )
        .with_alpha(
            header.info.channels.has_alpha() && alpha_mode_has_alpha(header.info.alpha_mode),
        )
        .with_bit_depth(header.info.sample.depth() as u8)
        .with_channel_count(header.info.channels.count() as u8)
        .with_orientation(zencodec::Orientation::from_exif(header.orientation).unwrap_or_default());
        info.warnings
            .push("header-only probe; color authority and sequence require probe_full".into());
        Ok(info)
    }
    fn probe_full(&self, data: &[u8]) -> Result<zencodec::ImageInfo, crate::At<DecodeError>> {
        Ok(self.describe(data, &[])?.info)
    }
    fn output_info(&self, data: &[u8]) -> Result<OutputInfo, crate::At<DecodeError>> {
        Ok(self.describe(data, &[])?.output())
    }
    fn decoder(
        self,
        data: Cow<'a, [u8]>,
        preferred: &[PixelFormat],
    ) -> Result<ImageDecoder<'a>, crate::At<DecodeError>> {
        let description = self.describe_reserved(&data, preferred, owned_input_capacity(&data))?;
        Ok(ImageDecoder {
            job: self,
            data,
            description,
        })
    }
    fn wrap_sink_error(err: zencodec::decode::SinkError) -> crate::At<DecodeError> {
        whereat::at!(DecodeError::Sink(err))
    }
    fn push_decoder(
        self,
        data: Cow<'a, [u8]>,
        sink: &mut dyn DecodeRowSink,
        preferred: &[PixelFormat],
    ) -> Result<OutputInfo, crate::At<DecodeError>> {
        let input_capacity = owned_input_capacity(&data);
        let description = self.describe_reserved(&data, preferred, input_capacity)?;
        let native = &description.native;
        let row_bytes = (native.width as usize)
            .checked_mul(native.bytes_per_pixel())
            .ok_or(Error::TooLarge)?;
        let reserved = description
            .retained
            .checked_add(row_bytes as u64)
            .and_then(|v| v.checked_add(input_capacity))
            .ok_or(Error::TooLarge)?;
        let mut session = self.session(reserved)?;
        let mut row = Vec::new();
        row.try_reserve_exact(row_bytes)
            .map_err(|_| Error::TooLarge)?;
        row.resize(row_bytes, 0);
        let format = description.format.clone();
        self.check()?;
        let mut sink_error = None;
        let pulse = self.pulse.as_ref().map(|p| p.as_pulse());
        let decoded = session.decode_rows_raw(&data, &mut row, |_, y, bytes| {
            if y == 0 {
                if let Err(e) = sink.begin(native.width, native.height, format.clone()) {
                    sink_error = Some(e);
                    return Err(Error::Read);
                }
                self.check()?;
            }
            let mut out = match sink.provide_next_buffer(RowStrip::new(y, native.width, 1), &format)
            {
                Ok(out) => out,
                Err(e) => {
                    sink_error = Some(e);
                    return Err(Error::Read);
                }
            };
            if out.width() != native.width || out.height() < 1 || out.format() != &format {
                return Err(Error::InvalidInput("row sink output description"));
            }
            self.check()?;
            out.row_mut(0).copy_from_slice(bytes);
            if let Some(pulse) = pulse {
                pulse.advance(1);
            }
            Ok(())
        });
        if let Some(e) = sink_error {
            return Err(whereat::at!(DecodeError::Sink(e)));
        }
        decoded?;
        self.check()?;
        sink.finish().map_err(DecodeError::Sink)?;
        self.check()?;
        Ok(description.output())
    }
    fn streaming_decoder(
        self,
        data: Cow<'a, [u8]>,
        preferred: &[PixelFormat],
    ) -> Result<Self::StreamDec, crate::At<DecodeError>> {
        self.rows_from(data, preferred)
            .map_err(|error| whereat::at!(error))
    }
    fn animation_frame_decoder(
        self,
        data: Cow<'a, [u8]>,
        preferred: &[PixelFormat],
    ) -> Result<Self::AnimationFrameDec, crate::At<DecodeError>> {
        AnimationDecoder::new(self, data, preferred).map_err(|error| whereat::at!(error))
    }
}

/// A zencodec pull executor that owns one complete decoded primary image.
pub struct BufferedPullDecoder {
    output: DecodeOutput,
    pulse: Option<how_far::SharedPulse>,
    yielded: bool,
}
impl BufferedPullDecoder {
    pub fn output(&self) -> &DecodeOutput {
        &self.output
    }
}
impl StreamingDecode for BufferedPullDecoder {
    type Error = crate::At<DecodeError>;
    fn next_batch(
        &mut self,
    ) -> Result<Option<(u32, zenpixels::PixelView<'_>)>, crate::At<DecodeError>> {
        if self.pulse.as_ref().is_some_and(|p| p.check().is_err()) {
            return Err(Error::Cancelled.into());
        }
        if self.yielded {
            return Ok(None);
        }
        self.yielded = true;
        Ok(Some((0, self.output.pixels())))
    }
    fn info(&self) -> &zencodec::ImageInfo {
        self.output.info()
    }
}

/// Owned or borrowed compressed input and a primary-image decode job.
pub struct ImageDecoder<'a> {
    job: DecodeRequest,
    data: Cow<'a, [u8]>,
    description: Description,
}
impl Decode for ImageDecoder<'_> {
    type Error = crate::At<DecodeError>;
    fn decode(self) -> Result<DecodeOutput, crate::At<DecodeError>> {
        let d = self.description;
        let layout = d.format.layout();
        let bytes = layout
            .aligned_stride(d.native.width, zenpixels::RowAlign::Tight)
            .map_err(|_| Error::TooLarge)?
            .checked_mul(d.native.height as usize)
            .and_then(|n| n.checked_add(layout.min_alignment() - 1))
            .ok_or(Error::TooLarge)?;
        let reserved = d
            .retained
            .checked_add(bytes as u64)
            .and_then(|v| v.checked_add(owned_input_capacity(&self.data)))
            .ok_or(Error::TooLarge)?;
        let mut session = self.job.session(reserved)?;
        self.job.check()?;
        let mut pixels = PixelBuf::new(d.native.width, d.native.height, d.format.clone())
            .map_err(|_| Error::TooLarge)?;
        let (target, stride) = pixels
            .as_strided_mut()
            .ok_or(Error::InvalidInput("banded pixel buffer"))?;
        match &self.job.pulse {
            Some(pulse) => {
                session.decode_into_observed(&self.data, target, stride, pulse.as_pulse())?
            }
            None => session.decode_into_raw(&self.data, target, stride)?,
        };
        self.job.check()?;
        Ok(
            DecodeOutput::new(pixels, d.info).with_extras(DecodedMetadata {
                image: d.native,
                metadata: d.metadata,
            }),
        )
    }
}

fn native_sample_type(sample: SampleType) -> zenpixels::SampleType {
    match sample {
        SampleType::U8 => zenpixels::SampleType::U8,
        SampleType::U16 => zenpixels::SampleType::U16,
        SampleType::F16 => zenpixels::SampleType::F16,
        SampleType::F32 => zenpixels::SampleType::F32,
        SampleType::I8 => zenpixels::SampleType::I8,
        SampleType::I16 => zenpixels::SampleType::I16,
        SampleType::I32 => zenpixels::SampleType::I32,
        SampleType::I64 => zenpixels::SampleType::I64,
        SampleType::U32 => zenpixels::SampleType::U32,
        SampleType::U64 => zenpixels::SampleType::U64,
        SampleType::F64 => zenpixels::SampleType::F64,
    }
}

fn native_sample_layout(
    channels: crate::Channels,
    sample: SampleType,
    alpha_mode: AlphaMode,
) -> Result<zenpixels::SampleLayout, Error> {
    let order = match channels {
        crate::Channels::Gray => zenpixels::ChannelOrder::Gray,
        crate::Channels::GrayAlpha => zenpixels::ChannelOrder::GrayAlpha,
        crate::Channels::Rgb => zenpixels::ChannelOrder::Rgb,
        crate::Channels::Rgba if alpha_mode == AlphaMode::Undefined => {
            zenpixels::ChannelOrder::Rgbx
        }
        crate::Channels::Rgba => zenpixels::ChannelOrder::Rgba,
        crate::Channels::Oklab => zenpixels::ChannelOrder::Oklab,
        crate::Channels::OklabAlpha => zenpixels::ChannelOrder::OklabA,
        crate::Channels::Cmyk => zenpixels::ChannelOrder::Cmyk,
        crate::Channels::Scalar => zenpixels::ChannelOrder::Generic(1),
        crate::Channels::Perceptual => zenpixels::ChannelOrder::Perceptual3,
        crate::Channels::PerceptualAlpha => zenpixels::ChannelOrder::Perceptual4,
    };
    if channels.is_native_model()
        && !matches!(
            (channels, sample),
            (
                crate::Channels::Oklab
                    | crate::Channels::OklabAlpha
                    | crate::Channels::Perceptual
                    | crate::Channels::PerceptualAlpha,
                SampleType::F32
            ) | (crate::Channels::Cmyk, SampleType::U8)
                | (crate::Channels::Scalar, _)
        )
    {
        return Err(Error::Unsupported("zencodec native model sample type"));
    }
    zenpixels::SampleLayout::try_new(native_sample_type(sample), order)
        .map_err(|_| Error::Unsupported("zencodec pixel sample layout"))
}

fn common_color(
    native: &ImageInfo,
    metadata: &Metadata,
) -> Result<(PixelFormat, zencodec::SourceColor), Error> {
    let layout = native_sample_layout(native.channels, native.sample, native.alpha_mode)?;
    let cicp = zencodec::Cicp::new(
        native.cicp.color_primaries,
        native.cicp.transfer_characteristics,
        native.cicp.matrix_coefficients,
        native.cicp.full_range,
    );
    if cicp.matrix_coefficients != 0 {
        return Err(Error::Unsupported(
            "non-identity pixel matrix in zencodec adapter",
        ));
    }
    if native.channels.is_native_model() && native.cicp != native.channels.default_cicp() {
        return Err(Error::Unsupported(
            "CICP does not describe native pixel model",
        ));
    }
    let icc_authoritative = native.is_icc_authoritative(metadata.icc.is_some());
    let alpha = if native.channels.has_alpha() {
        native.alpha_mode
    } else {
        AlphaMode::None
    };
    let range = if native.cicp.full_range {
        SignalRange::Full
    } else {
        SignalRange::Narrow
    };
    let diffuse_white = metadata.diffuse_white.or_else(|| {
        (!icc_authoritative && matches!(native.cicp.transfer_characteristics, 16 | 18))
            .then_some(zenpixels::hdr::DiffuseWhite::BT2408)
    });
    let icc_arc = metadata.icc.as_deref().map(Arc::from);
    let params = native.parametric_cicp();
    let transfer = params
        .and_then(crate::ParametricCicp::custom_gamma)
        .and_then(|gamma| zenpixels::Gamma::new(gamma.exponent()))
        .map(Transfer::Gamma)
        .or_else(|| Transfer::from_cicp(cicp.transfer_characteristics))
        .unwrap_or(Transfer::Unknown);
    let format = match native.channels {
        crate::Channels::Oklab | crate::Channels::OklabAlpha => {
            PixelFormat::new(layout, ColorSpace::oklab(alpha))
        }
        crate::Channels::Scalar => {
            PixelFormat::new(layout, ColorSpace::untagged(1, AlphaMode::None))
        }
        crate::Channels::Perceptual | crate::Channels::PerceptualAlpha => {
            use crate::PerceptualSpace as Native;
            use zenpixels::PerceptualSpace;
            let space = match params.and_then(crate::ParametricCicp::perceptual_space) {
                Some(Native::Oklch) => PerceptualSpace::Oklch,
                Some(Native::CieLab) => PerceptualSpace::CieLab,
                Some(Native::CieLch) => PerceptualSpace::CieLch,
                Some(Native::Jzazbz) => PerceptualSpace::Jzazbz,
                Some(Native::Jzczhz) => PerceptualSpace::Jzczhz,
                Some(Native::Hsl) => PerceptualSpace::Hsl,
                Some(Native::Hsv) => PerceptualSpace::Hsv,
                None => return Err(Error::Corrupt("missing perceptual color descriptor")),
            };
            PixelFormat::new(layout, ColorSpace::perceptual(space, alpha))
        }
        crate::Channels::Cmyk => {
            PixelFormat::new(layout, ColorSpace::cmyk(false, alpha, icc_arc.clone()))
                .or_else(|_| PixelFormat::new(layout, ColorSpace::cmyk(false, alpha, None)))
        }
        _ if icc_authoritative => {
            let color_ch = if matches!(
                native.channels,
                crate::Channels::Gray | crate::Channels::GrayAlpha
            ) {
                1
            } else {
                3
            };
            PixelFormat::new(
                layout,
                ColorSpace::icc(
                    icc_arc.clone().unwrap(),
                    color_ch,
                    alpha,
                    zenpixels::RenderingIntent::Perceptual,
                ),
            )
            .or_else(|_| {
                let fallback = if color_ch == 1 {
                    ColorSpace::gray(Transfer::Unknown, range, alpha, diffuse_white)
                } else {
                    ColorSpace::rgb(
                        Primaries::Unknown,
                        Transfer::Unknown,
                        range,
                        alpha,
                        diffuse_white,
                    )
                };
                PixelFormat::new(layout, fallback)
            })
        }
        crate::Channels::Gray | crate::Channels::GrayAlpha => PixelFormat::new(
            layout,
            ColorSpace::gray(transfer, range, alpha, diffuse_white),
        ),
        _ => {
            let primaries =
                Primaries::from_cicp(cicp.color_primaries).unwrap_or(Primaries::Unknown);
            let color = if let Some(custom) =
                params.and_then(crate::ParametricCicp::custom_primaries)
            {
                let primaries = zenpixels::CustomPrimaries::from_s15fixed16(custom.to_s15fixed16())
                    .ok_or(Error::Unsupported("parametric RGB primaries"))?;
                ColorSpace::rgb_custom(primaries, transfer, range, alpha, diffuse_white)
            } else {
                ColorSpace::rgb(primaries, transfer, range, alpha, diffuse_white)
            };
            PixelFormat::new(layout, color)
        }
    }
    .map_err(|_| Error::Unsupported("pixel format color/layout combination"))?;

    let mut color = zencodec::SourceColor::default()
        .with_cicp(cicp)
        .with_bit_depth(native.sample.depth() as u8)
        .with_channel_count(native.channels.count() as u8)
        .with_color_authority(if icc_authoritative {
            zencodec::color::ColorAuthority::Icc
        } else {
            zencodec::color::ColorAuthority::Cicp
        });
    if let Some(icc) = icc_arc {
        color.icc_profile = Some(icc);
    }
    color.diffuse_white = diffuse_white;
    Ok((format, color))
}

#[cfg(all(feature = "encode", feature = "zenpsy"))]
pub(crate) fn pixel_format_for(
    native: &ImageInfo,
    metadata: &Metadata,
) -> Result<PixelFormat, Error> {
    common_color(native, metadata).map(|(format, _)| format)
}

fn common_info(
    native: &ImageInfo,
    metadata: &Metadata,
) -> Result<(zencodec::ImageInfo, PixelFormat), Error> {
    let (format, mut color) = common_color(native, metadata)?;
    let mut info = zencodec::ImageInfo::new(
        native.width,
        native.height,
        ImageFormat::Custom(&super::FORMAT),
    )
    .with_alpha(native.channels.has_alpha() && alpha_mode_has_alpha(native.alpha_mode))
    .with_orientation(zencodec::Orientation::from_exif(metadata.orientation).unwrap_or_default());
    if let Some(cll) = metadata.content_light_level {
        let cll = u32::from_be_bytes(cll[..4].try_into().unwrap());
        let fall = u32::from_be_bytes(
            metadata.content_light_level.unwrap()[4..]
                .try_into()
                .unwrap(),
        );
        if cll % 10_000 == 0
            && fall % 10_000 == 0
            && cll / 10_000 <= u16::MAX as u32
            && fall / 10_000 <= u16::MAX as u32
        {
            color.content_light_level = Some(zencodec::ContentLightLevel {
                max_content_light_level: (cll / 10_000) as u16,
                max_frame_average_light_level: (fall / 10_000) as u16,
            });
        } else {
            info.warnings
                .push("fractional/wide content light level retained in DecodedMetadata".into());
        }
    }
    if let Some(m) = metadata.mastering_display {
        let xy = |i| f32::from(u16::from_be_bytes([m[i], m[i + 1]])) / 50_000.0;
        color.mastering_display = Some(zencodec::MasteringDisplay::new(
            [[xy(0), xy(2)], [xy(4), xy(6)], [xy(8), xy(10)]],
            [xy(12), xy(14)],
            (u32::from_be_bytes(m[16..20].try_into().unwrap()) as f32) / 10_000.0,
            (u32::from_be_bytes(m[20..24].try_into().unwrap()) as f32) / 10_000.0,
        ));
    }
    info.source_color = color;
    if let Some(ref exif) = metadata.exif {
        info.embedded_metadata.exif = Some(Arc::from(exif.as_slice()));
    }
    if let Some(ref xmp) = metadata.xmp {
        info.embedded_metadata.xmp = Some(Arc::from(xmp.as_slice()));
    }
    Ok((info, format))
}

#[cfg(test)]
mod raster_tests {
    use super::*;
    use crate::{Channels, Cicp, ParametricCicp};

    fn rgb_profile() -> Vec<u8> {
        let mut icc = alloc::vec![0; 132];
        icc[..4].copy_from_slice(&132u32.to_be_bytes());
        icc[12..20].copy_from_slice(b"mntrRGB ");
        icc[36..40].copy_from_slice(b"acsp");
        icc
    }

    #[test]
    fn typed_raster_binds_authoritative_icc_to_the_samples() {
        let info = ImageInfo::new(1, 1, Channels::Rgb, SampleType::U8).with_cicp(Cicp::UNSPECIFIED);
        let pixels = alloc::vec![1, 127, 255];
        let ptr = pixels.as_ptr();
        let profile = rgb_profile();
        let image =
            DecodedRaster::from_native(info, pixels, Metadata::default().with_icc(profile.clone()))
                .unwrap();
        let view = image.pixels();
        let ColorSpace::Icc {
            profile: active, ..
        } = view.format().color()
        else {
            panic!("missing active ICC");
        };
        assert_eq!(active.as_ref(), &profile);
        assert_eq!(view.origin().unwrap().icc().unwrap(), active);
        assert_eq!(view.row(0), &[1, 127, 255]);
        assert_eq!(view.row(0).as_ptr(), ptr);
    }

    #[test]
    fn preserves_native_layout_when_shared_format_cannot_label_it() {
        let info = ImageInfo::new(1, 1, Channels::GrayAlpha, SampleType::U8)
            .with_alpha_mode(AlphaMode::Undefined);
        let raster =
            DecodedRaster::from_native(info.clone(), alloc::vec![1, 255], Metadata::default())
                .unwrap();
        assert_eq!(raster.native().image, info);
        let pixels = raster.pixels();
        assert_eq!(
            pixels.format().layout().order(),
            zenpixels::ChannelOrder::Generic(2)
        );
        assert!(matches!(
            pixels.format().color(),
            ColorSpace::Untagged { .. }
        ));
        assert_eq!(pixels.row(0), &[1, 255]);
    }

    #[test]
    fn typed_raster_distinguishes_science_and_parametric_color() {
        let info = ImageInfo::new(2, 1, Channels::Scalar, SampleType::F64);
        let bytes: Vec<_> = [0x8000_0000_0000_0000u64, 0x7ff8_0000_0000_1234]
            .into_iter()
            .flat_map(u64::to_ne_bytes)
            .collect();
        let image = DecodedRaster::from_native(info, bytes.clone(), Metadata::default()).unwrap();
        let pixels = image.pixels();
        assert_eq!(
            pixels.format().layout().sample(),
            zenpixels::SampleType::F64
        );
        assert!(matches!(
            pixels.format().color(),
            ColorSpace::Untagged { .. }
        ));
        assert_eq!(pixels.row(0), bytes);

        let gamma = ParametricCicp::from_gamma(crate::Gamma::GAMMA_2_2);
        let info = ImageInfo::new(1, 1, Channels::Rgb, SampleType::U8)
            .with_cicp(Cicp::UNSPECIFIED)
            .with_parametric_cicp(gamma);
        let image =
            DecodedRaster::from_native(info, alloc::vec![1, 2, 3], Metadata::default()).unwrap();
        assert_eq!(image.native().image.parametric_cicp(), Some(&gamma));
        assert!(matches!(
            image.pixels().format().color(),
            ColorSpace::Rgb {
                transfer: Transfer::Gamma(_),
                ..
            }
        ));
    }
}
