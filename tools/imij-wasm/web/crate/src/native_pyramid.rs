//! Browser range access to a native image directory.
use crate::ranges::{BrowserReadAt, browser_source, region_rect};
use imij::planes::{ImageViewRole, PlaneSetLimits, PlaneSetReader, ViewRegistration};
use imij::v4::CodingProfile;
use js_sys::{Array, Function, Object, Uint8Array, Uint8ClampedArray};
use wasm_bindgen::prelude::*;

const MAX_RETAINED_SCRATCH: usize = 16 << 20;

#[wasm_bindgen]
pub struct RangePyramid {
    reader: PlaneSetReader<BrowserReadAt>,
    pixels: Vec<u8>,
    rgba: Vec<u8>,
}

#[wasm_bindgen]
impl RangePyramid {
    #[wasm_bindgen(constructor)]
    pub fn new(
        length: f64,
        read: Function,
        read_many: Option<Function>,
        workers: Option<u32>,
        verify: Option<bool>,
    ) -> Result<RangePyramid, JsError> {
        Self::open(length, read, read_many, workers, verify, None)
    }

    /// Open a catalog-certified view source under a V4 coding profile.
    /// Unread tiles remain unverified until selected for decoding.
    #[wasm_bindgen(js_name = openProfile)]
    pub fn open_profile(
        profile: &str,
        length: f64,
        read: Function,
        read_many: Option<Function>,
        workers: Option<u32>,
        verify: Option<bool>,
    ) -> Result<RangePyramid, JsError> {
        let profile = profile.parse().map_err(super::js_err)?;
        Self::open(length, read, read_many, workers, verify, Some(profile))
    }

    fn open(
        length: f64,
        read: Function,
        read_many: Option<Function>,
        workers: Option<u32>,
        verify: Option<bool>,
        profile: Option<CodingProfile>,
    ) -> Result<RangePyramid, JsError> {
        if !length.is_finite()
            || length < 1.0
            || length.fract() != 0.0
            || length > 9_007_199_254_740_991.0
        {
            return Err(JsError::new("invalid source length"));
        }
        let verify = verify.unwrap_or(true);
        let mut limits = PlaneSetLimits::default()
            .with_file_bytes(1 << 46)
            .with_plane_pixels(1 << 40)
            .with_work_bytes(16 << 20, 64 << 20)
            .with_decode_workers(workers.unwrap_or(1) as usize)
            .with_checksum_verification(verify)
            .with_bitmap_checksum_verification(verify)
            .with_scoped_pixel_verification(verify);
        if let Some(profile) = profile {
            limits = limits.with_v4_profile(profile);
        }
        let reader = PlaneSetReader::open(browser_source(length as u64, read, read_many), limits)
            .map_err(super::js_err)?;
        if reader.image_directory().is_none() {
            return Err(JsError::new("missing native image directory"));
        }
        if reader.checksum_coverage().checking {
            return Err(JsError::new(
                "native browser pyramid requires independent record checks",
            ));
        }
        Ok(Self {
            reader,
            pixels: Vec::new(),
            rgba: Vec::new(),
        })
    }

    pub fn views(&mut self) -> Result<Array, JsError> {
        let views = self.reader.image_directory().unwrap().views();
        let entries: Vec<_> = views
            .iter()
            .map(|v| (v.id(), v.role(), v.name().to_owned(), v.registration()))
            .collect();
        let original = self.reader.image_directory().unwrap().original();
        let original = self.reader.view_info(original).map_err(super::js_err)?;
        let result = Array::new();
        for (id, role, name, registration) in entries {
            let info = self.reader.view_info(id).map_err(super::js_err)?;
            let view = Object::new();
            super::set_info(&view, &info);
            super::set(&view, "id", id.to_string());
            super::set(&view, "name", name);
            super::set(
                &view,
                "role",
                match role {
                    ImageViewRole::Original => "original",
                    ImageViewRole::Reduced => "reduced",
                    ImageViewRole::Preview => "preview",
                    _ => return Err(JsError::new("unknown native view role")),
                },
            );
            let edge_aligned = role == ImageViewRole::Original
                || ViewRegistration::resized(
                    original.width(),
                    original.height(),
                    info.width(),
                    info.height(),
                )
                .ok()
                .is_some_and(|expected| registration == Some(expected));
            super::set(&view, "edgeAligned", edge_aligned);
            result.push(&view);
        }
        Ok(result)
    }

    #[wasm_bindgen(js_name = regionPages)]
    pub fn region_pages(
        &self,
        id: u64,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> Result<Vec<f64>, JsError> {
        let rect = region_rect(x, y, width, height)?;
        let pages = self
            .reader
            .view_region_pages(id, rect)
            .map_err(super::js_err)?;
        Ok(pages
            .into_iter()
            .flat_map(|r| [r.start as f64, r.end as f64])
            .collect())
    }

    #[wasm_bindgen(js_name = regionRanges)]
    pub fn region_ranges(
        &mut self,
        id: u64,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> Result<Vec<f64>, JsError> {
        let rect = region_rect(x, y, width, height)?;
        let ranges = self
            .reader
            .view_region_ranges(id, rect)
            .map_err(super::js_err)?;
        Ok(ranges
            .into_iter()
            .flat_map(|r| [r.start as f64, r.end as f64])
            .collect())
    }

    fn decode_rgb_into(
        &mut self,
        id: u64,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> Result<usize, JsError> {
        let rect = region_rect(x, y, width, height)?;
        let info = self.reader.view_info(id).map_err(super::js_err)?;
        if info.channels() != imij::Channels::Rgb || info.sample() != imij::SampleType::U8 {
            return Err(JsError::new("native range viewer requires RGB8"));
        }
        let stride = width as usize * 3;
        let len = stride
            .checked_mul(height as usize)
            .ok_or_else(|| JsError::new("region byte extent overflow"))?;
        if self.pixels.len() < len {
            self.pixels
                .try_reserve_exact(len - self.pixels.len())
                .map_err(|_| super::js_err(imij::Error::TooLarge))?;
            self.pixels.resize(len, 0);
        }
        let decoded = self
            .reader
            .decode_view_region(id, rect, &mut self.pixels[..len], stride);
        if let Err(err) = decoded {
            if self.pixels.capacity() > MAX_RETAINED_SCRATCH {
                self.pixels = Vec::new();
            }
            return Err(super::js_err(err));
        }
        Ok(len)
    }

    #[wasm_bindgen(js_name = decodeRegion)]
    pub fn decode_region(
        &mut self,
        id: u64,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> Result<Uint8Array, JsError> {
        let len = self.decode_rgb_into(id, x, y, width, height)?;
        let out = Uint8Array::from(&self.pixels[..len]);
        if self.pixels.capacity() > MAX_RETAINED_SCRATCH {
            self.pixels = Vec::new();
        }
        Ok(out)
    }

    fn decode_rgba_into(
        &mut self,
        id: u64,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> Result<usize, JsError> {
        let rect = region_rect(x, y, width, height)?;
        let info = self.reader.view_info(id).map_err(super::js_err)?;
        if info.channels() != imij::Channels::Rgb || info.sample() != imij::SampleType::U8 {
            return Err(JsError::new("native range viewer requires RGB8"));
        }
        let stride = (width as usize)
            .checked_mul(4)
            .ok_or_else(|| JsError::new("region RGBA stride overflow"))?;
        let rgba_len = stride
            .checked_mul(height as usize)
            .ok_or_else(|| JsError::new("region RGBA byte extent overflow"))?;
        if self.rgba.len() < rgba_len {
            self.rgba
                .try_reserve_exact(rgba_len - self.rgba.len())
                .map_err(|_| super::js_err(imij::Error::TooLarge))?;
            self.rgba.resize(rgba_len, 0);
        }
        let decoded =
            self.reader
                .decode_view_region_rgba(id, rect, &mut self.rgba[..rgba_len], stride);
        if let Err(err) = decoded {
            if self.rgba.capacity() > MAX_RETAINED_SCRATCH {
                self.rgba = Vec::new();
            }
            return Err(super::js_err(err));
        }
        Ok(rgba_len)
    }

    /// Decode an RGB8 pyramid region directly as opaque RGBA8 without an
    /// intermediate RGB8 raster or separate expansion pass.
    #[wasm_bindgen(js_name = decodeRegionRgba)]
    pub fn decode_region_rgba(
        &mut self,
        id: u64,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> Result<Uint8ClampedArray, JsError> {
        let rgba_len = self.decode_rgba_into(id, x, y, width, height)?;
        let len_u32 = u32::try_from(rgba_len).map_err(|_| super::js_err(imij::Error::TooLarge))?;
        // Avoid `Uint8ClampedArray::from(&[u8])`: wasm-bindgen routes that through
        // `new Uint8ClampedArray(Uint8Array)`, which triggers a slow element-wise
        // clamping loop in V8 (~22x slower than `copy_from` / `TypedArray.set`).
        let out = Uint8ClampedArray::new_with_length(len_u32);
        out.copy_from(&self.rgba[..rgba_len]);
        if self.rgba.capacity() > MAX_RETAINED_SCRATCH {
            self.rgba = Vec::new();
        }
        Ok(out)
    }

    /// Decode an RGB8 pyramid region directly into internal RGBA8 scratch and
    /// return its byte pointer in linear memory so non-shared browser workers
    /// can build an `ImageBitmap` without an intermediate JS buffer copy.
    /// Call `releaseRgbaScratch()` after consuming the view.
    #[wasm_bindgen(js_name = decodeRegionRgbaPtr)]
    pub fn decode_region_rgba_ptr(
        &mut self,
        id: u64,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> Result<u32, JsError> {
        let _ = self.decode_rgba_into(id, x, y, width, height)?;
        Ok(self.rgba.as_ptr() as usize as u32)
    }

    /// Release oversized RGBA8 scratch retained after `decodeRegionRgbaPtr`.
    #[wasm_bindgen(js_name = releaseRgbaScratch)]
    pub fn release_rgba_scratch(&mut self) {
        if self.rgba.capacity() > MAX_RETAINED_SCRATCH {
            self.rgba = Vec::new();
        }
    }
}
