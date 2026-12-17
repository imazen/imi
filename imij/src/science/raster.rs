//! A checked, standalone scientific raster in physical Float32 units.
use alloc::{string::String, sync::Arc, vec::Vec};

use super::{Axes, ChannelCalibration, ScienceRecords, StructuredFormat, StructuredMetadata};
use crate::decode_resources::{DecodePolicy, DecodeSession};
use crate::planes::{Rect, SliceReader};
use crate::region::RegionReader;
use crate::{At, Channels, Error, Feature, ImageInfo, Limits, SampleType};
use how_far::Pulse;

#[cfg(feature = "encode")]
use crate::{FloatQuantization, ImageRef, ImiEncoderConfig, Metadata};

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
    axes.levels.len() <= 1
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
    /// excluding the output file, metadata and native codec working storage.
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
                    return self.store(&codes, q.sample, Some((q.slope, q.offset)), config, pulse);
                }
            }
        }

        if self.validity.is_none() {
            return self.store(
                bytemuck::cast_slice(self.samples),
                SampleType::F32,
                None,
                config,
                pulse,
            );
        }
        let mut bytes = byte_buffer(self.samples.len(), 4)?;
        for (i, (slot, value)) in bytes.chunks_exact_mut(4).zip(values).enumerate() {
            if i % 4096 == 0 {
                cancelled(pulse)?;
            }
            slot.copy_from_slice(&value.unwrap_or(MISSING).to_ne_bytes());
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
            || !records.categories.is_empty()
            || !records.coordinates.is_empty()
            || records.axes.as_ref().is_some_and(|axes| !valid_axes(axes))
            || (metadata.chunks.iter().any(|chunk| chunk.tag == super::AXES)
                && records.axes.is_none())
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

        // Expand U16 in reverse so each unread code remains intact.
        for i in (0..cells).rev() {
            if i % 4096 == 0 {
                cancelled(pulse)?;
            }
            let value = match sample {
                SampleType::F32 => values[i],
                _ => {
                    let code = if sample == SampleType::U16 {
                        let bytes: &[u8] = bytemuck::cast_slice(&values);
                        u32::from(u16::from_ne_bytes(
                            bytes[2 * i..2 * i + 2].try_into().unwrap(),
                        ))
                    } else {
                        values[i].to_bits()
                    };
                    if code == 0 {
                        MISSING
                    } else {
                        self.calibration.physical(f64::from(code)) as f32
                    }
                }
            };
            if !value.is_finite() && value.to_bits() != MISSING.to_bits() {
                return Err(Error::Corrupt("non-finite valid scientific sample"));
            }
            values[i] = value;
        }
        Ok(RasterF32 {
            rect,
            values,
            metadata: Arc::clone(&self.metadata),
        })
    }
}

/// The physical interpretation and base grid of a scientific raster.
#[derive(Debug)]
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

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::within_bound;

    #[test]
    fn check_the_exact_error_when_the_difference_rounds_to_the_bound() {
        assert!(!within_bound(1.0, -f32::MIN_POSITIVE, 1.0));
        assert!(within_bound(1.0, f32::MIN_POSITIVE, 1.0));
        assert!(!within_bound(-1.0, f32::MIN_POSITIVE, 1.0));
        assert!(within_bound(-1.0, -f32::MIN_POSITIVE, 1.0));
        assert!(within_bound(-1.0, 0.0, 1.0));
    }
}
