//! Row adapters around the caller-driven group writer and bounded lossy spool.

use super::{EncodeRequest, RowPushEncoder, encode_description, encode_description_for};
use crate::stream_encode::GroupEncodeSession;
use crate::{Error, ImageInfo, Metadata};
use alloc::vec::Vec;
use how_far::Report;
use zenpixels::{PixelFormat, PixelView};

pub(super) struct RowEncoder {
    session: GroupEncodeSession,
    format: PixelFormat,
    info: ImageInfo,
    metadata: Metadata,
    /// Encoded bytes not yet returned; `output[..sent]` were handed out
    /// through `pending`.
    output: Vec<u8>,
    sent: usize,
    /// Bytes handed out and dropped from `output`, for the output limit.
    emitted: u64,
    /// Exposes incremental bytes through `pending`.
    streaming: bool,
    row: u32,
    input: u64,
}

fn memory(job: &EncodeRequest, output: usize, extra: usize) -> Result<(), Error> {
    let group = job.group_config("row_level_encode")?;
    let planned = (group.max_working_bytes as u128)
        + output as u128
        + extra as u128
        + core::mem::size_of::<RowPushEncoder>() as u128;
    if job
        .limits
        .max_memory_bytes
        .is_some_and(|cap| planned > u128::from(cap))
    {
        return Err(Error::TooLarge);
    }
    Ok(())
}

impl RowEncoder {
    /// Start from a declaration: color comes from the pixel format and job metadata.
    pub(super) fn declared(
        job: &EncodeRequest,
        format: PixelFormat,
        extra: usize,
    ) -> Result<Self, Error> {
        let canvas = job.canvas.ok_or(Error::InvalidInput(
            "row encoding requires canvas dimensions",
        ))?;
        let description = encode_description_for(
            &format,
            canvas,
            &job.metadata,
            &job.policy,
            job.color_origin.as_ref(),
        )?;
        let mut this = Self::start(job, format, description, extra)?;
        this.streaming = true;
        Ok(this)
    }

    fn start(
        job: &EncodeRequest,
        format: PixelFormat,
        (mut info, metadata): (ImageInfo, Metadata),
        extra: usize,
    ) -> Result<Self, Error> {
        job.check_stop()?;
        let cfg = job.group_config("row_level_encode")?;
        let (width, height) = job.canvas.ok_or(Error::InvalidInput(
            "row encoding requires canvas dimensions",
        ))?;
        if width == 0 || height == 0 {
            return Err(Error::InvalidInput("zero image width or height"));
        }
        job.limits
            .check_dimensions(width, height)
            .map_err(|_| Error::TooLarge)?;
        job.limits
            .check_total_pixels(u64::from(width) * u64::from(height))
            .map_err(|_| Error::TooLarge)?;
        job.limits.check_frames(1).map_err(|_| Error::TooLarge)?;
        memory(job, 0, extra)?;
        info.height = height;
        let session = GroupEncodeSession::with_groups(info.clone(), &metadata, cfg)?;
        let mut this = Self {
            session,
            format,
            info,
            metadata,
            output: Vec::new(),
            sent: 0,
            emitted: 0,
            streaming: false,
            row: 0,
            input: 0,
        };
        this.drain(job, extra)?;
        Ok(this)
    }

    fn drain(&mut self, job: &EncodeRequest, extra: usize) -> Result<(), Error> {
        job.check_stop()?;
        let bytes = self.session.output();
        let length = self
            .output
            .len()
            .checked_add(bytes.len())
            .ok_or(Error::TooLarge)?;
        job.limits
            .check_output_size(self.emitted.saturating_add(length as u64))
            .map_err(|_| Error::TooLarge)?;
        let capacity = self.output.capacity();
        if length > capacity {
            let doubled = length.max(capacity.saturating_mul(2));
            let target = match capacity.checked_add(doubled) {
                Some(both) if memory(job, both, extra).is_ok() => doubled,
                _ => {
                    memory(
                        job,
                        capacity.checked_add(length).ok_or(Error::TooLarge)?,
                        extra,
                    )?;
                    length
                }
            };
            self.output
                .try_reserve_exact(target - self.output.len())
                .map_err(|_| Error::TooLarge)?;
        }
        memory(job, self.output.capacity(), extra)?;
        self.output.extend_from_slice(bytes);
        self.session.consume_output(bytes.len())?;
        Ok(())
    }

    pub(super) fn push(
        &mut self,
        job: &EncodeRequest,
        pixels: PixelView<'_>,
        extra: usize,
    ) -> Result<(), Error> {
        job.check_stop()?;
        let end = self
            .row
            .checked_add(pixels.height())
            .ok_or(Error::TooLarge)?;
        if pixels.height() == 0
            || end > self.info.height
            || pixels.width() != self.info.width
            || pixels.format() != &self.format
        {
            return Err(Error::InvalidInput("row count or format mismatch"));
        }
        let (mut info, metadata) = encode_description(
            &pixels,
            &job.metadata,
            &job.policy,
            job.color_origin.as_ref(),
        )?;
        info.height = self.info.height;
        if info != self.info || metadata != self.metadata {
            return Err(Error::InvalidInput("row description changed"));
        }
        let (strided, _) = pixels.to_strided_bytes().map_err(|_| Error::TooLarge)?;
        let input = self
            .input
            .checked_add(strided.len() as u64)
            .ok_or(Error::TooLarge)?;
        job.limits
            .check_input_size(input)
            .map_err(|_| Error::TooLarge)?;
        let bpp = self.info.bytes_per_pixel();
        for y in 0..pixels.height() {
            let row = pixels.row(y);
            while let Some(rect) = self.session.next_group() {
                if rect.y != self.row + y {
                    break;
                }
                job.check_stop()?;
                let start = (rect.x as usize).checked_mul(bpp).ok_or(Error::TooLarge)?;
                let length = (rect.width as usize)
                    .checked_mul(bpp)
                    .ok_or(Error::TooLarge)?;
                self.session
                    .push_group(&row[start..start + length], length)?;
                self.drain(job, extra)?;
            }
            if let Some(progress) = &job.progress {
                progress.advance(1);
            }
            job.check_stop()?;
        }
        job.check_stop()?;
        self.row = end;
        self.input = input;
        Ok(())
    }

    pub(super) fn finish(mut self) -> Result<Vec<u8>, Error> {
        if self.row != self.info.height {
            return Err(Error::InvalidInput("incomplete rows"));
        }
        self.session.finish()?;
        self.output.drain(..self.sent);
        Ok(self.output)
    }

    pub(super) fn pending(&self) -> &[u8] {
        if self.streaming {
            &self.output[self.sent..]
        } else {
            &[]
        }
    }

    pub(super) fn take(&mut self, into: &mut Vec<u8>) {
        if !self.streaming || self.output.len() == self.sent {
            return;
        }
        if into.is_empty() && self.sent == 0 {
            self.emitted += self.output.len() as u64;
            *into = core::mem::take(&mut self.output);
        } else {
            let n = self.output.len() - self.sent;
            into.extend_from_slice(&self.output[self.sent..]);
            self.consume(n);
        }
    }

    pub(super) fn consume(&mut self, n: usize) {
        if !self.streaming {
            return;
        }
        self.sent = (self.sent + n).min(self.output.len());
        if self.sent == self.output.len()
            || (self.sent >= 64 * 1024 && self.sent > self.output.len() / 2)
        {
            self.output.drain(..self.sent);
            self.emitted += self.sent as u64;
            self.sent = 0;
        }
    }
}

#[cfg(feature = "std")]
impl RowPushEncoder {
    pub(super) fn push_bounded(&mut self, pixels: &PixelView<'_>) -> Result<(), Error> {
        if self
            .job
            .input_format
            .as_ref()
            .is_some_and(|f| f != pixels.format())
        {
            return Err(Error::InvalidInput("input format mismatch"));
        }
        let rows = self.spool.as_ref().map_or(0, |s| s.rows());
        let input = (u64::from(rows) + u64::from(pixels.height()))
            .checked_mul(pixels.width() as u64 * pixels.format().bytes_per_pixel() as u64)
            .ok_or(Error::TooLarge)?;
        self.job
            .limits
            .check_input_size(input)
            .map_err(|_| Error::TooLarge)?;
        self.spool
            .as_mut()
            .ok_or(Error::InvalidInput("missing row spool"))?
            .push(&self.job, pixels)
    }
}
