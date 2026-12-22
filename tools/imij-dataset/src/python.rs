use crate::{
    BatchReader, Channels, Dataset, DiskCache, ImageInfo, Limits, NativeSource, Sample, SampleType,
    packed_len,
};
use imij::Cicp;
use numpy::{IntoPyArray, PyArray4, ndarray::Array4};
use pyo3::{exceptions::PyValueError, prelude::*};
use std::{
    num::NonZeroUsize,
    path::PathBuf,
    sync::{Mutex, PoisonError},
};

fn py_error(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

#[pyclass(name = "Dataset", module = "imij_dataset")]
struct PyDataset {
    batch: Mutex<BatchReader>,
    prefetch: Option<Mutex<Dataset<NativeSource>>>,
    max_batch_bytes: usize,
}

type Items = Vec<(u64, Option<u64>)>;

impl PyDataset {
    fn packed_array<'py, T: numpy::Element + bytemuck::Pod + Send>(
        &self,
        py: Python<'py>,
        items: Items,
        info: ImageInfo,
        match_descriptor: bool,
    ) -> PyResult<Bound<'py, PyArray4<T>>> {
        let count = items.len();
        let size = packed_len(&info).map_err(py_error)?;
        let bytes = size
            .checked_mul(count)
            .filter(|n| *n <= self.max_batch_bytes)
            .ok_or_else(|| py_error("batch exceeds max_batch_bytes"))?;
        let shape = (count, info.height() as usize, info.width() as usize, 3);
        let data = py.detach(|| {
            let samples: Vec<_> = items
                .into_iter()
                .map(|(key, ordinal)| match ordinal {
                    Some(ordinal) => Sample::Item { key, ordinal },
                    None => Sample::Still(key),
                })
                .collect();
            let len = bytes / size_of::<T>();
            let mut data = Vec::new();
            data.try_reserve_exact(len).map_err(py_error)?;
            data.resize(len, T::zeroed());
            self.batch
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .read_packed(
                    &samples,
                    &info,
                    bytemuck::cast_slice_mut(&mut data),
                    match_descriptor,
                )
                .map_err(py_error)?;
            Ok::<_, PyErr>(data)
        })?;
        Ok(Array4::from_shape_vec(shape, data)
            .map_err(py_error)?
            .into_pyarray(py))
    }
}

#[pymethods]
impl PyDataset {
    #[new]
    #[pyo3(signature = (source, *, workers=1, requests=4, max_encoded_bytes=67108864, max_batch_bytes=268435456, cache_dir=None, cache_bytes=1073741824, cache_entries=262144, expected_etag=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        source: String,
        workers: usize,
        requests: usize,
        max_encoded_bytes: usize,
        max_batch_bytes: usize,
        cache_dir: Option<PathBuf>,
        cache_bytes: u64,
        cache_entries: usize,
        expected_etag: Option<String>,
    ) -> PyResult<Self> {
        py.detach(|| {
            let workers =
                NonZeroUsize::new(workers).ok_or_else(|| py_error("workers must be positive"))?;
            let requests =
                NonZeroUsize::new(requests).ok_or_else(|| py_error("requests must be positive"))?;
            let source = if source.starts_with("https://") || source.starts_with("http://") {
                match expected_etag {
                    Some(etag) => NativeSource::http_with_etag(&source, requests, &etag),
                    None => NativeSource::http(&source, requests),
                }
            } else {
                if expected_etag.is_some() {
                    return Err(py_error("expected_etag requires an HTTP source"));
                }
                NativeSource::file_with_concurrency(&source, requests)
            }
            .map_err(py_error)?;
            let cache = cache_dir
                .map(|dir| DiskCache::open(dir, cache_bytes, cache_entries))
                .transpose()
                .map_err(py_error)?;
            let limits = Limits::default();
            let batch = BatchReader::open(
                source.clone(),
                workers,
                max_encoded_bytes,
                limits,
                cache.clone(),
            )
            .map_err(py_error)?;
            let prefetch = if let Some(cache) = cache {
                let reader = Dataset::open(source, max_encoded_bytes, limits)
                    .map_err(py_error)?
                    .with_disk_cache(cache);
                Some(Mutex::new(reader))
            } else {
                None
            };
            Ok(Self {
                batch: Mutex::new(batch),
                prefetch,
                max_batch_bytes,
            })
        })
    }

    /// Return a writable, contiguous uint8 NHWC array of stored RGB codes.
    fn read_rgb8<'py>(
        &self,
        py: Python<'py>,
        items: Items,
        width: u32,
        height: u32,
    ) -> PyResult<Bound<'py, PyArray4<u8>>> {
        self.packed_array(
            py,
            items,
            ImageInfo::new(width, height, Channels::Rgb, SampleType::U8),
            false,
        )
    }

    /// Return native RGB samples with the caller's expected standard CICP and precision.
    #[pyo3(signature = (items, width, height, *, dtype, cicp, significant_bits=None))]
    #[allow(clippy::too_many_arguments)]
    fn read_rgb<'py>(
        &self,
        py: Python<'py>,
        items: Items,
        width: u32,
        height: u32,
        dtype: &str,
        cicp: (u8, u8, u8, bool),
        significant_bits: Option<[u8; 3]>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let sample = match dtype {
            "uint8" => SampleType::U8,
            "uint16" => SampleType::U16,
            "float16" => SampleType::F16,
            "float32" => SampleType::F32,
            _ => return Err(py_error("dtype must be uint8, uint16, float16, or float32")),
        };
        let cicp = Cicp {
            color_primaries: cicp.0,
            transfer_characteristics: cicp.1,
            matrix_coefficients: cicp.2,
            full_range: cicp.3,
        };
        if cicp == Cicp::UNSPECIFIED {
            return Err(py_error("RGB batch requires specified CICP"));
        }
        let mut info = ImageInfo::new(width, height, Channels::Rgb, sample).with_cicp(cicp);
        if let Some(bits) = significant_bits {
            info = info.with_significant_bits(&bits).map_err(py_error)?;
        }
        match sample {
            SampleType::U8 => Ok(self.packed_array::<u8>(py, items, info, true)?.into_any()),
            SampleType::U16 => Ok(self.packed_array::<u16>(py, items, info, true)?.into_any()),
            SampleType::F16 => self
                .packed_array::<u16>(py, items, info, true)?
                .call_method1("view", ("float16",)),
            SampleType::F32 => Ok(self.packed_array::<f32>(py, items, info, true)?.into_any()),
            _ => unreachable!(),
        }
    }

    /// Run from a separate Python thread to overlap cache fills with scoring.
    fn prefetch_entries(&self, py: Python<'_>, keys: Vec<u64>) -> PyResult<usize> {
        let reader = self
            .prefetch
            .as_ref()
            .ok_or_else(|| py_error("prefetch requires cache_dir"))?;
        py.detach(|| {
            reader
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .prefetch_entries(&keys, &how_far::NoPulse)
                .map_err(py_error)
        })
    }
}

#[pymodule]
fn imij_dataset(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyDataset>()
}
