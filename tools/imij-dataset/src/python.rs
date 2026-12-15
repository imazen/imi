use crate::{BatchReader, Dataset, DiskCache, Limits, NativeSource, Sample, rgb8_len};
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

#[pymethods]
impl PyDataset {
    #[new]
    #[pyo3(signature = (source, *, workers=1, requests=4, max_encoded_bytes=67108864, max_batch_bytes=268435456, cache_dir=None, cache_bytes=1073741824, expected_etag=None))]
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
                NativeSource::file(&source)
            }
            .map_err(py_error)?;
            let cache = cache_dir
                .map(|dir| DiskCache::open(dir, cache_bytes, 4096))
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
        items: Vec<(u64, Option<u64>)>,
        width: u32,
        height: u32,
    ) -> PyResult<Bound<'py, PyArray4<u8>>> {
        let count = items.len();
        let size = rgb8_len(width, height).map_err(py_error)?;
        let n = size
            .checked_mul(count)
            .filter(|n| *n <= self.max_batch_bytes)
            .ok_or_else(|| py_error("batch exceeds max_batch_bytes"))?;
        let data = py.detach(|| {
            let samples: Vec<_> = items
                .into_iter()
                .map(|(key, ordinal)| match ordinal {
                    Some(ordinal) => Sample::Item { key, ordinal },
                    None => Sample::Still(key),
                })
                .collect();
            let mut data = Vec::new();
            data.try_reserve_exact(n).map_err(py_error)?;
            data.resize(n, 0);
            self.batch
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .read_rgb8_into(&samples, width, height, &mut data)
                .map_err(py_error)?;
            Ok::<_, PyErr>(data)
        })?;
        let array = Array4::from_shape_vec((count, height as usize, width as usize, 3), data)
            .map_err(py_error)?;
        Ok(array.into_pyarray(py))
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
