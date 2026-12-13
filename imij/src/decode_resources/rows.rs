//! Resumable state for the same admitted native row kernels.

use super::*;

// Fixed-size state, like Prepared: no allocation proportional to image height.
#[allow(clippy::large_enum_variant)]
enum RowStream<'a> {
    V4(alloc::boxed::Box<crate::v4::plan::Rows<'a>>),
}

pub(crate) struct AdmittedRows<'a> {
    stream: RowStream<'a>,
    info: ImageInfo,
    checksum: Option<crate::pixelsum::RowCheck>,
    status: crate::PixelChecksumStatus,
    y: u32,
    failed: Option<Error>,
}

impl<C: Fn() -> bool + Sync> DecodeSession<C> {
    pub(crate) fn owned_row_state(
        &mut self,
        data: alloc::vec::Vec<u8>,
    ) -> Result<AdmittedRows<'static>, Error> {
        self.begin(&data)?;
        crate::parse::header::header_version(&data)?;
        self.v4_row_state(alloc::borrow::Cow::Owned(data))
    }

    pub(super) fn v4_row_state<'a>(
        &self,
        data: alloc::borrow::Cow<'a, [u8]>,
    ) -> Result<AdmittedRows<'a>, Error> {
        let _input = self.v4_precharged()?;
        let (rows, checksum, status) = crate::v4::plan::Rows::new(data, self)?;
        let info = rows.info().clone();
        Ok(AdmittedRows {
            stream: RowStream::V4(alloc::boxed::Box::new(rows)),
            info,
            checksum,
            status,
            y: 0,
            failed: None,
        })
    }

    pub(crate) fn row_state<'a>(&mut self, data: &'a [u8]) -> Result<AdmittedRows<'a>, Error> {
        self.begin(data)?;
        crate::parse::header::header_version(data)?;
        self.v4_row_state(alloc::borrow::Cow::Borrowed(data))
    }
}

impl AdmittedRows<'_> {
    pub(crate) fn info(&self) -> &ImageInfo {
        &self.info
    }
    pub(crate) fn usage(&self) -> Option<DecodeUsage> {
        match &self.stream {
            RowStream::V4(rows) => Some(rows.usage()),
        }
    }
    pub(crate) fn rows_decoded(&self) -> u32 {
        self.y
    }
    pub(crate) fn status(&self) -> crate::PixelChecksumStatus {
        self.checksum.as_ref().map_or(self.status, |c| c.status())
    }
    pub(crate) fn next(
        &mut self,
        row: &mut [u8],
        check: &(impl Fn() -> Result<(), Error> + Sync),
    ) -> Result<bool, Error> {
        if let Some(error) = &self.failed {
            return Err(error.clone());
        }
        let result = self.next_inner(row, check);
        if let Err(error) = &result {
            self.failed = Some(error.clone());
        }
        result
    }
    fn next_inner(
        &mut self,
        row: &mut [u8],
        check: &(impl Fn() -> Result<(), Error> + Sync),
    ) -> Result<bool, Error> {
        check()?;
        if self.y == self.info.height {
            return Ok(false);
        }
        let bytes = (self.info.width as usize)
            .checked_mul(self.info.bytes_per_pixel())
            .ok_or(Error::TooLarge)?;
        let row = row
            .get_mut(..bytes)
            .ok_or(Error::InvalidInput("row buffer too small"))?;
        let produced = match &mut self.stream {
            RowStream::V4(rows) => rows.next_row_checked(row, check),
        }?;
        if !produced {
            return Err(Error::Corrupt("primary image too short"));
        }
        check()?;
        if let Some(checksum) = &mut self.checksum {
            checksum.row_checked(row, check)?;
        }
        check()?;
        self.y += 1;
        Ok(true)
    }
}
