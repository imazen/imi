//! Retain the actual native preparation across shared job admission.
//!
//! Ordinary output uses the budgeted seekable buffer and appears at finish.
//! The opt-in lab one-pass profile publishes completed bands before acquiring
//! later input. Drained prefixes leave the retained buffer; final validation
//! remains separate from provisional output publication.

use super::bounded::{Budget, Memory, Store, codec_error};
use super::{
    EncodeRequest, FORMAT, RowPushEncoder, encode_description_for, format_icc, image_info_for,
};
use crate::Error;
use crate::stream_encode::{
    BoundedLossyPlan, BoundedLossySession, BoundedLossyStep, BoundedStream,
};
use alloc::boxed::Box;
use std::io::{Read, Seek, SeekFrom, Write};
use zencodec::encode::{
    ColorCarriers, EncodeDeclaration, EncodeOutput, EncodePlan, EncodeRows, OutputPhase,
    OutputTiming, PullProgress, RowDemand, SourcePasses,
};
use zenpixels::{PixelFormat, PixelView, PixelViewMut, sample::ExactDepth};

// This is the native coding pass in lossy/bounded.rs, not a generic scheduler
// interpretation of RowDemand::label. Every other native traversal precedes it.
const CODING_PASS: u8 = 2;

struct Declaration {
    width: u32,
    height: u32,
    pixel_format: PixelFormat,
    access: zencodec::output_patch::OutputAccess,
    exact_depth: Option<ExactDepth>,
}
impl Declaration {
    fn new(d: &EncodeDeclaration) -> Self {
        Self {
            width: d.width,
            height: d.height,
            pixel_format: d.pixel_format.clone(),
            access: d.access,
            exact_depth: d.exact_depth,
        }
    }
    fn matches(&self, d: &EncodeDeclaration) -> bool {
        self.width == d.width
            && self.height == d.height
            && self.pixel_format == d.pixel_format
            && self.access == d.access
            && self.exact_depth == d.exact_depth
    }
}

pub(super) struct Prepared {
    declaration: Declaration,
    native: BoundedLossyPlan,
    facts: EncodePlan,
    budget: Budget,
    streaming: bool,
}

impl EncodeRequest {
    pub(super) fn plan_retained(&self, d: &EncodeDeclaration) -> Result<EncodePlan, Error> {
        self.validate()?;
        if !self.is_bounded() {
            return Err(Error::Unsupported(
                zencodec::UnsupportedOperation::EncodePlanning.name(),
            ));
        }
        // No caller cancellation callback runs under this private cache lock.
        let mut cache = self
            .prepared
            .lock()
            .map_err(|_| Error::InvalidInput("poisoned preparation"))?;
        if let Some(p) = cache.as_ref() {
            return if p.declaration.matches(d) {
                Ok(p.facts.clone())
            } else {
                Err(Error::InvalidInput(
                    "encode declaration changed after planning",
                ))
            };
        }
        d.validate_format()
            .map_err(|_| Error::InvalidInput("invalid pixel format declaration"))?;
        d.validate_exact_depth()
            .map_err(|_| Error::Unsupported("exact-depth declaration"))?;
        if d.width == 0 || d.height == 0 {
            return Err(Error::InvalidInput("empty image"));
        }
        if self.canvas.is_some_and(|c| c != (d.width, d.height))
            || self
                .input_format
                .as_ref()
                .is_some_and(|p| p != &d.pixel_format)
        {
            return Err(Error::InvalidInput("job and encode declaration disagree"));
        }
        self.limits
            .check_dimensions(d.width, d.height)
            .map_err(|_| Error::TooLarge)?;
        self.limits
            .check_total_pixels(u64::from(d.width) * u64::from(d.height))
            .map_err(|_| Error::TooLarge)?;
        self.limits.check_frames(1).map_err(|_| Error::TooLarge)?;
        let bytes = u64::from(d.width)
            .checked_mul(u64::from(d.height))
            .and_then(|v| v.checked_mul(d.pixel_format.bytes_per_pixel() as u64))
            .ok_or(Error::TooLarge)?;
        self.limits
            .check_input_size(bytes)
            .map_err(|_| Error::TooLarge)?;

        let fmt = &d.pixel_format;
        let layout = fmt.layout();
        let valid_color = match fmt.color() {
            zenpixels::ColorSpace::Rgb {
                primaries: zenpixels::Primaries::Bt709,
                transfer: zenpixels::Transfer::Srgb,
                range: zenpixels::SignalRange::Full,
                alpha,
                ..
            } => matches!(
                alpha,
                zenpixels::AlphaMode::None | zenpixels::AlphaMode::Straight
            ),
            zenpixels::ColorSpace::Gray {
                transfer: zenpixels::Transfer::Srgb,
                range: zenpixels::SignalRange::Full,
                alpha,
                ..
            } => matches!(
                alpha,
                zenpixels::AlphaMode::None | zenpixels::AlphaMode::Straight
            ),
            _ => false,
        };
        if layout.packing() != zenpixels::BitPacking::Full
            || !matches!(
                layout.sample(),
                zenpixels::SampleType::U8 | zenpixels::SampleType::U16
            )
            || !matches!(
                layout.order(),
                zenpixels::ChannelOrder::Gray
                    | zenpixels::ChannelOrder::GrayAlpha
                    | zenpixels::ChannelOrder::Rgb
                    | zenpixels::ChannelOrder::Rgba
            )
            || !valid_color
            || format_icc(fmt).is_some()
            || self.metadata.icc_profile.is_some()
        {
            return Err(Error::Unsupported(
                "declared bounded input requires sRGB U8/U16 without ICC",
            ));
        }
        // Current color comes from the declaration, never from job metadata.
        let current = image_info_for(fmt, (d.width, d.height), None)?;
        let signaled = image_info_for(fmt, (d.width, d.height), self.metadata.cicp)?;
        if current != signaled
            || self
                .metadata
                .diffuse_white
                .is_some_and(|white| fmt.diffuse_white() != Some(white))
        {
            return Err(Error::InvalidInput(
                "job metadata would override current color",
            ));
        }
        if self.limits.max_memory_bytes.is_some() {
            return Err(Error::Unsupported("retained session working-memory limit"));
        }
        let budget = Budget::new(u64::MAX);
        let limit = u64::MAX;
        let (info, metadata) = encode_description_for(
            fmt,
            (d.width, d.height),
            &self.metadata,
            &self.policy,
            self.color_origin.as_ref(),
        )?;
        #[cfg(feature = "lab")]
        let streaming = self.config.prefer_streaming() == Some(true);
        #[cfg(not(feature = "lab"))]
        let streaming = false;
        #[cfg(feature = "lab")]
        let native = if streaming {
            BoundedLossyPlan::one_pass(info, metadata, &self.config, limit, limit)
        } else {
            BoundedLossyPlan::new(info, metadata, &self.config, limit)
        };
        #[cfg(not(feature = "lab"))]
        let native = BoundedLossyPlan::new(info, metadata, &self.config, limit);
        let native = native.map_err(codec_error)?;
        let passes = native.passes();
        let info = native.info();
        // Inspect the actual owner after metadata/policy/origin lowering. Input
        // ICC absence alone cannot prove what a lowering step will emit. This
        // route has no qualified active-ICC transform, so refuse if one appears.
        if native.metadata().icc.is_some() {
            return Err(Error::Unsupported(
                "declared bounded output contains active ICC",
            ));
        }
        // Historical cORg remains ancillary; it is not an active ICC carrier.
        let carriers = ColorCarriers::new(
            None,
            Some(zencodec::Cicp::new(
                info.cicp.color_primaries,
                info.cicp.transfer_characteristics,
                info.cicp.matrix_coefficients,
                info.cicp.full_range,
            )),
        );
        let facts = EncodePlan::replay(
            SourcePasses::new(passes.min, Some(passes.max))
                .map_err(|_| Error::InvalidInput("native source pass range"))?,
            if streaming {
                OutputTiming::streaming(passes.band_rows)
            } else {
                OutputTiming::AT_FINISH
            },
            OutputPhase::FinalPass,
        )
        .with_carriers(carriers);
        facts
            .validate(d)
            .map_err(|_| Error::InvalidInput("encode plan declaration"))?;
        *cache = Some(Box::new(Prepared {
            declaration: Declaration::new(d),
            native,
            facts: facts.clone(),
            budget,
            streaming,
        }));
        Ok(facts)
    }
}

pub(super) struct Active {
    declaration: Declaration,
    prepared: Option<BoundedLossyPlan>,
    session: Option<BoundedLossySession>,
    index: Store,
    checksum: Option<Store>,
    output: Memory,
    output_len: u64,
    published: u64,
    streaming: bool,
    pending_source: bool,
    max_output: Option<u64>,
    label: Option<u8>,
    ordinal: u32,
    done: bool,
}

impl EncodeRequest {
    pub(super) fn take_retained(
        &mut self,
        d: &EncodeDeclaration,
    ) -> Result<(EncodePlan, Box<Active>), Error> {
        self.check_stop()?;
        let cache = self
            .prepared
            .get_mut()
            .map_err(|_| Error::InvalidInput("poisoned preparation"))?;
        let p = cache.as_ref().ok_or(Error::Unsupported(
            zencodec::UnsupportedOperation::EncodePlanning.name(),
        ))?;
        if !p.declaration.matches(d) {
            return Err(Error::InvalidInput("startup declaration differs from plan"));
        }
        let scratch = self
            .scratch
            .as_ref()
            .ok_or(Error::InvalidInput("missing scratch"))?;
        let index = Store::open(scratch, p.budget.clone())?;
        let checksum = if self.config.checksum() {
            Some(Store::open(scratch, p.budget.clone())?)
        } else {
            None
        };
        let output = Memory::new(p.budget.clone());
        let p = *cache
            .take()
            .ok_or(Error::InvalidInput("missing preparation"))?;
        let facts = p.facts;
        let active = Box::new(Active {
            declaration: p.declaration,
            prepared: Some(p.native),
            session: None,
            index,
            checksum,
            output,
            output_len: 0,
            published: 0,
            streaming: p.streaming,
            pending_source: false,
            max_output: self.limits.max_output_bytes,
            label: None,
            ordinal: 0,
            done: false,
        });
        Ok((facts, active))
    }
}

impl RowPushEncoder {
    pub(super) fn pull_retained(
        &mut self,
        rows: &mut dyn EncodeRows,
        pulse: Option<&dyn zencodec::Pulse>,
    ) -> Result<PullProgress, Error> {
        // This is additional per-call cancellation. The retained job is checked
        // independently below and remains attached to the native session.
        let pulse = pulse.unwrap_or(&how_far::NoPulse);
        if let Some(e) = &self.failed {
            return Err(e.clone());
        }
        let mut active = self.retained.take().ok_or(Error::Unsupported(
            zencodec::UnsupportedOperation::PullEncode.name(),
        ))?;
        // On unwind, active drops its native state and scratch; the executor
        // stays terminal. No caller code runs while holding the preparation lock.
        self.failed = Some(Error::InvalidInput("declared pull interrupted"));
        let result: Result<PullProgress, Error> = (|| {
            self.job.check_stop()?;
            pulse.check().map_err(|_| Error::Cancelled)?;
            let result = active.pull(rows, pulse, &self.job)?;
            self.job.check_stop()?;
            pulse.check().map_err(|_| Error::Cancelled)?;
            Ok(result)
        })();
        match result {
            Ok(progress) => {
                self.failed = None;
                self.retained = Some(active);
                Ok(progress)
            }
            Err(e) => {
                self.failed = Some(e.clone());
                Err(e)
            }
        }
    }
}

impl Active {
    fn pull(
        &mut self,
        rows: &mut dyn EncodeRows,
        pulse: &dyn zencodec::Pulse,
        job: &EncodeRequest,
    ) -> Result<PullProgress, Error> {
        if self.done {
            return Ok(PullProgress::Done);
        }
        if let Some(prepared) = self.prepared.take() {
            self.session = Some(
                prepared
                    .start_checked(|| {
                        job.check_stop()?;
                        pulse.check().map_err(|_| Error::Cancelled)
                    })
                    .map_err(codec_error)?,
            );
        }
        let session = self
            .session
            .as_mut()
            .ok_or(Error::InvalidInput("missing native session"))?;
        let mut filled = false;
        loop {
            job.check_stop()?;
            pulse.check().map_err(|_| Error::Cancelled)?;
            let step = if self.pending_source {
                self.pending_source = false;
                session
                    .pending_rows()
                    .ok_or(Error::InvalidInput("missing pending source"))?
            } else {
                session.step().map_err(codec_error)?
            };
            match step {
                BoundedLossyStep::Rows {
                    pass,
                    y0,
                    rows: bytes,
                } => {
                    if filled {
                        // The preceding fill has been completely coded. Return
                        // to the caller for publication before touching this
                        // next source request; step() would falsely answer it.
                        self.pending_source = true;
                        return Ok(PullProgress::Filled);
                    }
                    if self.label != Some(pass) {
                        if self.label.is_some() {
                            self.ordinal += 1;
                        }
                        self.label = Some(pass);
                    }
                    let d = &self.declaration;
                    let stride = (d.width as usize)
                        .checked_mul(d.pixel_format.bytes_per_pixel())
                        .ok_or(Error::TooLarge)?;
                    if stride == 0 || bytes.len() % stride != 0 {
                        return Err(Error::InvalidInput("native band layout"));
                    }
                    let count = u32::try_from(bytes.len() / stride).map_err(|_| Error::TooLarge)?;
                    let view =
                        PixelViewMut::new(bytes, d.width, count, stride, d.pixel_format.clone())
                            .map_err(|_| Error::InvalidInput("native band layout"))?;
                    rows.fill(
                        RowDemand::new(self.ordinal, y0, view)
                            .with_label(pass)
                            .with_final_pass(pass == CODING_PASS),
                    )
                    .map_err(|_| Error::Read)?;
                    job.check_stop()?;
                    pulse.check().map_err(|_| Error::Cancelled)?;
                    // Raw trait callers must not be able to bypass this assertion
                    // by providing a filler which ignores ExactDepth. The checked
                    // driver still retains its own more detailed typed cause.
                    if let Some(exact) = d.exact_depth {
                        let view =
                            PixelView::new(bytes, d.width, count, stride, d.pixel_format.clone())
                                .map_err(|_| Error::InvalidInput("native band layout"))?;
                        if !exact
                            .holds_for(&view)
                            .map_err(|_| Error::Unsupported("exact-depth verification"))?
                        {
                            return Err(Error::InvalidInput(
                                "source contradicts exact-depth declaration",
                            ));
                        }
                    }
                    filled = true;
                }
                BoundedLossyStep::Write {
                    stream: BoundedStream::Output,
                    offset,
                    bytes,
                } => {
                    let end = offset
                        .checked_add(bytes.len() as u64)
                        .ok_or(Error::TooLarge)?;
                    if offset > self.output_len || (self.streaming && offset != self.output_len) {
                        return Err(Error::InvalidInput("native output order"));
                    }
                    if self.max_output.is_some_and(|cap| end > cap) {
                        return Err(Error::TooLarge);
                    }
                    self.output
                        .seek(SeekFrom::Start(
                            offset
                                .checked_sub(self.published)
                                .ok_or(Error::InvalidInput("write before consumed output"))?,
                        ))
                        .map_err(io_error)?;
                    self.output.write_all(bytes).map_err(io_error)?;
                    self.output_len = self.output_len.max(end);
                }
                BoundedLossyStep::Write {
                    stream,
                    offset,
                    bytes,
                } => {
                    let store = match stream {
                        BoundedStream::IndexScratch => &mut self.index,
                        BoundedStream::ChecksumScratch => self
                            .checksum
                            .as_mut()
                            .ok_or(Error::InvalidInput("missing checksum scratch"))?,
                        _ => return Err(Error::InvalidInput("native scratch stream")),
                    };
                    store.seek(SeekFrom::Start(offset)).map_err(io_error)?;
                    store.write_all(bytes).map_err(io_error)?;
                }
                BoundedLossyStep::Read {
                    stream,
                    offset,
                    buf,
                } => {
                    let store = match stream {
                        BoundedStream::IndexScratch => &mut self.index,
                        BoundedStream::ChecksumScratch => self
                            .checksum
                            .as_mut()
                            .ok_or(Error::InvalidInput("missing checksum scratch"))?,
                        _ => return Err(Error::InvalidInput("native scratch stream")),
                    };
                    store.seek(SeekFrom::Start(offset)).map_err(io_error)?;
                    store.read_exact(buf).map_err(io_error)?;
                }
                BoundedLossyStep::Done { len } => {
                    if len != self.output_len {
                        return Err(Error::InvalidInput("native output length"));
                    }
                    self.session = None;
                    self.done = true;
                    return Ok(if filled {
                        PullProgress::Filled
                    } else {
                        PullProgress::Done
                    });
                }
            }
        }
    }

    pub(super) fn pending_output(&self) -> &[u8] {
        if self.streaming {
            self.output.as_bytes()
        } else {
            &[]
        }
    }

    pub(super) fn consume_output(&mut self, count: usize) {
        if self.streaming {
            self.published += self.output.consume_prefix(count) as u64;
        }
    }

    pub(super) fn take_output(&mut self, into: &mut alloc::vec::Vec<u8>) {
        into.extend_from_slice(self.pending_output());
        self.consume_output(self.pending_output().len());
    }

    pub(super) fn finish(self) -> Result<EncodeOutput, Error> {
        if !self.done {
            return Err(Error::InvalidInput("incomplete declared passes"));
        }
        Ok(EncodeOutput::new(
            self.output.into_vec(),
            zencodec::ImageFormat::Custom(&FORMAT),
        ))
    }
}

fn io_error(e: std::io::Error) -> Error {
    if e.kind() == std::io::ErrorKind::OutOfMemory {
        Error::TooLarge
    } else {
        Error::Read
    }
}

#[cfg(test)]
mod tests;
