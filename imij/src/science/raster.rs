//! A checked, standalone scientific raster in physical Float32 units.
use alloc::{string::String, sync::Arc, vec::Vec};

use super::{Axes, ChannelCalibration, ScienceRecords, StructuredFormat};
use crate::decode_resources::{DecodePolicy, DecodeSession};
use crate::planes::{Rect, SliceReader};
use crate::region::RegionReader;
use crate::{At, Channels, Error, Feature, Limits, SampleType};
use how_far::Pulse;

#[cfg(feature = "encode")]
use super::StructuredMetadata;
#[cfg(feature = "encode")]
use crate::{FloatQuantization, ImageInfo, ImageRef, ImiEncoderConfig, Metadata};

const SCHEMA: &str = "imij-raster-f32/1";
const MISSING: f32 = f32::from_bits(0x7fc0_0000);

fn cancelled(pulse: &dyn Pulse) -> Result<(), Error> {
    pulse.check().map_err(|_| Error::Cancelled)
}

fn length(width: u32, height: u32) -> Result<usize, Error> {
    if width == 0 || height == 0 {
        return Err(Error::InvalidInput("empty scientific raster"));
    }
    (width as usize)
        .checked_mul(height as usize)
        .ok_or(Error::TooLarge)
}

fn valid_unit(unit: &str) -> bool {
    !unit.trim().is_empty() && !unit.chars().any(char::is_control)
}

fn valid_axes(axes: &Axes) -> bool {
    axes.levels.len() == 1
        && axes.downsampling.is_none()
        && axes.axes.iter().all(|axis| {
            matches!(
                axis.binding,
                super::AxisBinding::Columns | super::AxisBinding::Rows
            )
        })
}

fn calibration(unit: &str, grid: Option<(f64, f64)>) -> ChannelCalibration {
    let mut calibration = ChannelCalibration {
        unit: Some(unit.into()),
        ..ChannelCalibration::default()
    };
    if let Some((slope, offset)) = grid {
        calibration.slope = slope;
        calibration.offset = offset;
        calibration.nodata = alloc::vec![0.0];
    } else {
        calibration.nan_is_missing = true;
    }
    calibration
}

/// Tightly packed input values in physical units, with optional per-cell validity.
#[cfg(feature = "encode")]
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct RasterF32Source<'a> {
    width: u32,
    height: u32,
    samples: &'a [f32],
    validity: Option<&'a [bool]>,
    unit: &'a str,
    axes: Option<&'a Axes>,
    max_error: f64,
}

#[cfg(feature = "encode")]
impl<'a> RasterF32Source<'a> {
    /// Start with exact Float32 fidelity. All cells are valid by default.
    /// Use an explicit physical unit, including `"1"` for dimensionless data.
    pub fn new(
        width: u32,
        height: u32,
        samples: &'a [f32],
        unit: &'a str,
    ) -> Result<Self, At<Error>> {
        if samples.len() != length(width, height).map_err(|e| e.traced())? || !valid_unit(unit) {
            return Err(Error::InvalidInput("scientific raster dimensions or unit").traced());
        }
        Ok(Self {
            width,
            height,
            samples,
            validity: None,
            unit,
            axes: None,
            max_error: 0.0,
        })
    }

    /// Supply one effective validity flag per cell in row-major order.
    /// A false flag ignores the input sample. A true flag requires a finite value.
    pub fn with_validity(mut self, validity: &'a [bool]) -> Result<Self, At<Error>> {
        if validity.len() != self.samples.len() {
            return Err(Error::InvalidInput("scientific raster validity length").traced());
        }
        self.validity = Some(validity);
        Ok(self)
    }

    /// Attach the base raster's coordinate map, in source pixel order.
    pub fn with_axes(mut self, axes: &'a Axes) -> Result<Self, At<Error>> {
        if !valid_axes(axes) {
            return Err(Error::InvalidInput("scientific raster requires base axes").traced());
        }
        self.axes = Some(axes);
        Ok(self)
    }

    /// Set an absolute error ceiling in the declared physical unit.
    /// A zero ceiling keeps the original valid Float32 bits. A positive ceiling
    /// permits integer quantization and may still use exact Float32 storage.
    pub fn with_max_error(mut self, max_error: f64) -> Result<Self, At<Error>> {
        if !max_error.is_finite() || max_error < 0.0 {
            return Err(Error::InvalidInput("scientific raster absolute error").traced());
        }
        self.max_error = max_error.abs();
        Ok(self)
    }

    /// Encode using exact storage coding. A valid finite sample is always
    /// reconstructed within the requested error, including Float32 rounding.
    /// Preparation retains at most four additional sample bytes per cell,
    /// excluding encoded candidates, metadata and native codec working storage.
    /// When a tight bound leaves all values exact and needs a U32 grid, positive
    /// effort compares that grid with native Float32 and keeps the smaller file.
    pub fn encode(
        self,
        config: &ImiEncoderConfig,
        pulse: &dyn Pulse,
    ) -> Result<Vec<u8>, At<Error>> {
        self.encode_checked(config, pulse).map_err(|e| e.traced())
    }

    fn encode_checked(
        self,
        config: &ImiEncoderConfig,
        pulse: &dyn Pulse,
    ) -> Result<Vec<u8>, Error> {
        if !config.is_exact() {
            return Err(Error::InvalidInput(
                "scientific raster requires exact storage coding",
            ));
        }
        let values = self
            .samples
            .iter()
            .copied()
            .enumerate()
            .map(|(i, value)| self.validity.is_none_or(|flags| flags[i]).then_some(value));
        let (mut min, mut max) = (0.0_f64, 0.0_f64);
        let mut first = true;
        for (i, value) in values.clone().enumerate() {
            if i % 4096 == 0 {
                cancelled(pulse)?;
            }
            if let Some(value) = value {
                if !value.is_finite() {
                    return Err(Error::InvalidInput("non-finite valid scientific sample"));
                }
                let x = f64::from(value);
                if first {
                    (min, max, first) = (x, x, false);
                }
                (min, max) = (min.min(x), max.max(x));
            }
        }

        if self.max_error > 0.0 {
            let magnitude = (min.abs().max(max.abs()) + self.max_error) as f32;
            let spacing = f64::from(magnitude.next_up()) - f64::from(magnitude);
            let retry = self.max_error - 0.5 * spacing;
            for bound in [self.max_error, retry] {
                if bound <= 0.0 || !bound.is_finite() {
                    continue;
                }
                let Ok(q) = FloatQuantization::from_bounds(min, max, true, bound, 0) else {
                    continue;
                };
                let mut codes = byte_buffer(self.samples.len(), q.sample.bytes())?;
                let mut accepted = true;
                for (i, (slot, value)) in codes
                    .chunks_exact_mut(q.sample.bytes())
                    .zip(values.clone())
                    .enumerate()
                {
                    if i % 4096 == 0 {
                        cancelled(pulse)?;
                    }
                    let code = match value {
                        None => 0,
                        Some(x) => {
                            let candidate = q.encode_valid(f64::from(x), 1, bound);
                            let Some(code) = candidate.filter(|&code| {
                                let decoded = q.value(code).unwrap() as f32;
                                within_bound(x, decoded, self.max_error)
                            }) else {
                                accepted = false;
                                break;
                            };
                            code
                        }
                    };
                    if q.sample == SampleType::U16 {
                        slot.copy_from_slice(&(code as u16).to_ne_bytes());
                    } else {
                        slot.copy_from_slice(&code.to_ne_bytes());
                    }
                }
                if accepted {
                    let grid = Some((q.slope, q.offset));
                    let nearest_zero = (min.max(-max).max(0.0)) as f32;
                    let gap = f64::from(nearest_zero) - f64::from(nearest_zero.next_down());
                    if q.sample == SampleType::U32 && self.max_error < gap && config.effort() > 0.0
                    {
                        use how_far::{Complete, PhaseSpec, Stages, Total};
                        return Stages::new(
                            pulse,
                            &[
                                PhaseSpec::new("encode integer grid", 1, Total::Unknown),
                                PhaseSpec::new("encode exact Float32", 1, Total::Unknown),
                            ],
                        )
                        .complete_with(|stages| {
                            let integers =
                                stages.run(|p| self.store(&codes, q.sample, grid, config, p))?;
                            drop(codes);
                            let exact = stages.run(|p| match self.store_exact(config, p) {
                                Ok(bytes) => Ok(Some(bytes)),
                                Err(Error::TooLarge) => Ok(None),
                                Err(error) => Err(error),
                            })?;
                            Ok(exact
                                .filter(|bytes| bytes.len() <= integers.len())
                                .unwrap_or(integers))
                        });
                    }
                    return self.store(&codes, q.sample, grid, config, pulse);
                }
            }
        }

        self.store_exact(config, pulse)
    }

    fn store_exact(self, config: &ImiEncoderConfig, pulse: &dyn Pulse) -> Result<Vec<u8>, Error> {
        let Some(validity) = self.validity else {
            return self.store(
                bytemuck::cast_slice(self.samples),
                SampleType::F32,
                None,
                config,
                pulse,
            );
        };
        let mut bytes = byte_buffer(self.samples.len(), 4)?;
        for (i, (slot, value)) in bytes
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(self.samples.iter().zip(validity))
            .enumerate()
        {
            if i % 4096 == 0 {
                cancelled(pulse)?;
            }
            let (&sample, &valid) = value;
            slot.copy_from_slice(&if valid { sample } else { MISSING }.to_ne_bytes());
        }
        self.store(&bytes, SampleType::F32, None, config, pulse)
    }

    fn store(
        self,
        bytes: &[u8],
        sample: SampleType,
        grid: Option<(f64, f64)>,
        config: &ImiEncoderConfig,
        pulse: &dyn Pulse,
    ) -> Result<Vec<u8>, Error> {
        let mut bound = alloc::vec![0xfb]; // CBOR binary64, followed by big-endian bits.
        bound.extend_from_slice(&self.max_error.to_be_bytes());
        let records = ScienceRecords {
            calibration: alloc::vec![calibration(self.unit, grid)],
            axes: self.axes.cloned(),
            structured: alloc::vec![StructuredMetadata::new(
                SCHEMA,
                StructuredFormat::Cbor,
                bound
            )],
            ..ScienceRecords::default()
        };
        let info = ImageInfo::new(self.width, self.height, Channels::Scalar, sample);
        let mut metadata = Metadata::default();
        records.write_metadata(&info, &mut metadata)?;
        config.encode_samples_with_progress_raw(ImageRef::packed(bytes, &info), &metadata, pulse)
    }
}

#[cfg(feature = "encode")]
fn byte_buffer(cells: usize, bytes_per_cell: usize) -> Result<Vec<u8>, Error> {
    let bytes = cells.checked_mul(bytes_per_cell).ok_or(Error::TooLarge)?;
    bytemuck::allocation::try_zeroed_vec(bytes).map_err(|_| Error::TooLarge)
}

#[cfg(feature = "encode")]
fn within_bound(input: f32, output: f32, bound: f64) -> bool {
    if !output.is_finite() {
        return false;
    }
    let (a, b) = (f64::from(input), f64::from(output));
    let (larger, smaller) = (a.max(b), a.min(b));
    let diff = larger - smaller;
    if diff != bound {
        return diff < bound;
    }
    // TwoDiff recovers the rounding residual when the rounded difference
    // hits the ceiling. Float32 inputs cannot overflow these binary64 steps.
    let virtual_smaller = larger - diff;
    let virtual_larger = diff + virtual_smaller;
    (larger - virtual_larger) + (virtual_smaller - smaller) <= 0.0
}

/// Strict reader for a standalone physical Float32 raster. Opening checks the
/// declarations and file framing. Each read checks the samples it returns.
#[non_exhaustive]
pub struct RasterF32Reader<'a> {
    reader: RegionReader<SliceReader<'a>>,
    calibration: ChannelCalibration,
    metadata: Arc<RasterF32Metadata>,
    limits: Limits,
}

impl<'a> RasterF32Reader<'a> {
    /// Open an immutable V4 file. Uses the standard input, metadata and work
    /// budgets for inspection, and the supplied limits for raster reads.
    pub fn open(data: &'a [u8], limits: Limits, pulse: &dyn Pulse) -> Result<Self, At<Error>> {
        Self::open_checked(data, limits, pulse).map_err(|e| e.traced())
    }

    fn open_checked(data: &'a [u8], limits: Limits, pulse: &dyn Pulse) -> Result<Self, Error> {
        let limits = limits.with_checksum_verification(true);
        let policy = DecodePolicy::default()
            .with_output_limits(limits)
            .for_structure();
        let meta_limits = policy.metadata_limits();
        let session = DecodeSession::with_cancel(policy, || pulse.check().is_err());
        let file = crate::v4::file::parse_file(data, &session)?;
        let header = &file.header;
        let info = &header.info;
        if file.anim.is_some()
            || header.planar.is_some()
            || header.orientation != 1
            || header.coding.is_lossy()
            || file.declared.contains(Feature::NearLossless)
            || info.channels != Channels::Scalar
        {
            return Err(Error::Unsupported(
                "expected standalone exact scalar scientific storage",
            ));
        }
        let metadata = file.metadata()?;
        let records = ScienceRecords::from_metadata_with_limits(info, &metadata, meta_limits)?;
        let mut declarations = records
            .structured
            .iter()
            .filter(|item| item.schema == SCHEMA);
        let declaration = declarations.next().ok_or(Error::Unsupported(
            "missing Float32 scientific raster declaration",
        ))?;
        let [0xfb, bytes @ ..] = declaration.data.as_slice() else {
            return Err(Error::Corrupt("scientific raster error declaration"));
        };
        let max_error = f64::from_be_bytes(
            bytes
                .try_into()
                .map_err(|_| Error::Corrupt("scientific raster error declaration"))?,
        );
        if max_error.is_sign_negative()
            || !max_error.is_finite()
            || declaration.format != StructuredFormat::Cbor
            || declaration.instance_key.is_some()
            || declarations.next().is_some()
            || records.axes.as_ref().is_some_and(|axes| !valid_axes(axes))
            || metadata.chunks.iter().any(|chunk| match chunk.tag {
                super::CATG | super::CORD => true,
                super::AXES => records.axes.is_none(),
                _ => false,
            })
        {
            return Err(Error::Corrupt("scientific raster declarations"));
        }
        let [stored] = records.calibration.as_slice() else {
            return Err(Error::Corrupt("scientific raster calibration count"));
        };
        let unit = stored
            .unit
            .as_deref()
            .filter(|unit| valid_unit(unit))
            .ok_or(Error::Corrupt("scientific raster physical unit"))?;
        let grid = match info.sample {
            SampleType::F32 => None,
            SampleType::U16 | SampleType::U32 if stored.slope > 0.0 && max_error > 0.0 => {
                Some((stored.slope, stored.offset))
            }
            _ => {
                return Err(Error::Unsupported(
                    "scientific raster storage or calibration",
                ));
            }
        };
        let mut calibration = calibration(unit, grid);
        if *stored != calibration {
            return Err(Error::Corrupt(
                "contradictory scientific raster calibration",
            ));
        }
        let metadata = Arc::new(RasterF32Metadata {
            width: info.width,
            height: info.height,
            unit: calibration.unit.take().unwrap(),
            axes: records.axes,
            max_error,
        });
        let reader = RegionReader::open_with_limits(SliceReader::new(data), &limits)?;
        Ok(Self {
            reader,
            calibration,
            metadata,
            limits,
        })
    }

    /// Physical units, base dimensions, coordinate map and declared error.
    pub fn metadata(&self) -> &RasterF32Metadata {
        &self.metadata
    }

    /// Read the complete base raster.
    pub fn read_all(&mut self, threads: usize, pulse: &dyn Pulse) -> Result<RasterF32, At<Error>> {
        let (width, height) = self.metadata.dimensions();
        self.read(Rect::new(0, 0, width, height), threads, pulse)
    }

    /// Read a base-level rectangle in source pixel coordinates. Samples are
    /// tightly packed, and failed reads return no samples.
    pub fn read(
        &mut self,
        rect: Rect,
        threads: usize,
        pulse: &dyn Pulse,
    ) -> Result<RasterF32, At<Error>> {
        self.read_checked(rect, threads, pulse)
            .map_err(|e| e.traced())
    }

    fn read_checked(
        &mut self,
        rect: Rect,
        threads: usize,
        pulse: &dyn Pulse,
    ) -> Result<RasterF32, Error> {
        cancelled(pulse)?;
        let (width, height) = self.metadata.dimensions();
        if rect.x().checked_add(rect.width()).is_none_or(|x| x > width)
            || rect
                .y()
                .checked_add(rect.height())
                .is_none_or(|y| y > height)
        {
            return Err(Error::InvalidInput(
                "scientific raster rectangle outside base raster",
            ));
        }
        let cells = length(rect.width(), rect.height())?;
        let output_bytes = cells.checked_mul(4).ok_or(Error::TooLarge)?;
        if cells as u64 > self.limits.max_pixels || output_bytes as u64 > self.limits.max_bytes {
            return Err(Error::TooLarge);
        }

        let sample = self.reader.info().sample;
        let stride = rect.width() as usize * sample.bytes();
        let mut values =
            bytemuck::allocation::try_zeroed_vec::<f32>(cells).map_err(|_| Error::TooLarge)?;
        let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut values);
        self.reader.decode_region_observed(
            rect,
            &mut bytes[..cells * sample.bytes()],
            stride,
            threads,
            pulse,
        )?;

        self.materialize(sample, &mut values, pulse)?;
        Ok(RasterF32 {
            rect,
            values,
            metadata: Arc::clone(&self.metadata),
        })
    }

    fn materialize(
        &self,
        sample: SampleType,
        values: &mut [f32],
        pulse: &dyn Pulse,
    ) -> Result<(), Error> {
        let calibrate = |code: u32| {
            if code == 0 {
                MISSING
            } else {
                self.calibration.physical(f64::from(code)) as f32
            }
        };
        let max_code = match sample {
            SampleType::U16 => {
                // Each upper half's codes fit entirely in the lower half of
                // the same allocation. Read and write disjoint slices and
                // leave the lower half's codes intact for the next pass.
                let mut remaining = &mut *values;
                while remaining.len() > 1 {
                    let mid = remaining.len().div_ceil(2);
                    let (lower, upper) = remaining.split_at_mut(mid);
                    let codes = &bytemuck::cast_slice::<f32, u16>(lower)[mid..mid + upper.len()];
                    for (dst, src) in upper.chunks_mut(4096).zip(codes.chunks(4096)) {
                        cancelled(pulse)?;
                        for (output, &code) in dst.iter_mut().zip(src) {
                            *output = calibrate(u32::from(code));
                        }
                    }
                    remaining = lower;
                }
                let code = bytemuck::cast_slice::<f32, u16>(remaining)[0];
                remaining[0] = calibrate(u32::from(code));
                Some(u32::from(u16::MAX))
            }
            SampleType::U32 => {
                let codes = bytemuck::cast_slice_mut::<f32, u32>(values);
                for chunk in codes.chunks_mut(4096) {
                    cancelled(pulse)?;
                    for code in chunk {
                        *code = calibrate(*code).to_bits();
                    }
                }
                Some(u32::MAX)
            }
            _ => None,
        };

        // Positive-slope decoding is monotone, including the final Float32
        // cast. Finite endpoints prove finiteness for every nonzero code.
        if max_code.is_none_or(|limit| !calibrate(1).is_finite() || !calibrate(limit).is_finite()) {
            for chunk in values.chunks(4096) {
                cancelled(pulse)?;
                if !chunk
                    .iter()
                    .all(|&x| x.is_finite() | (x.to_bits() == MISSING.to_bits()))
                {
                    return Err(Error::Corrupt("non-finite valid scientific sample"));
                }
            }
        }
        cancelled(pulse)
    }
}

/// The physical interpretation and base grid of a scientific raster.
#[derive(Debug)]
#[non_exhaustive]
pub struct RasterF32Metadata {
    width: u32,
    height: u32,
    unit: String,
    axes: Option<Axes>,
    max_error: f64,
}

impl RasterF32Metadata {
    /// Width and height of the original raster.
    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// The caller-declared physical unit.
    pub fn unit(&self) -> &str {
        &self.unit
    }

    /// Writer's declared absolute error in physical units. Comparing with the
    /// original requires the source samples.
    pub fn max_error(&self) -> f64 {
        self.max_error
    }

    /// Base coordinate map. Crop coordinates use the same source grid.
    pub fn axes(&self) -> Option<&Axes> {
        self.axes.as_ref()
    }
}

/// Validated physical Float32 samples of the requested base rectangle.
#[derive(Debug)]
#[non_exhaustive]
pub struct RasterF32 {
    rect: Rect,
    values: Vec<f32>,
    metadata: Arc<RasterF32Metadata>,
}

impl RasterF32 {
    /// Metadata for the original raster, including the coordinate map.
    pub fn metadata(&self) -> &RasterF32Metadata {
        &self.metadata
    }

    /// This crop's bounds in the original raster.
    pub fn rect(&self) -> Rect {
        self.rect
    }

    /// Physical samples in row-major order, with a canonical NaN at missing cells.
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// Per-cell validity in the same order as [`Self::values`].
    pub fn validity(&self) -> impl ExactSizeIterator<Item = bool> + '_ {
        self.values.iter().map(|sample| !sample.is_nan())
    }
}

#[cfg(all(test, feature = "encode", feature = "extended"))]
#[path = "raster_tests.rs"]
mod tests;
