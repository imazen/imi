//! Complete files a decoder holds: the outer file and its nested ones
//! (frames and pages after the first). One policy parses them all (SPEC
//! 1.4 "Nested files").

use crate::container::File;
use crate::parse::limits::Unrestricted;
use crate::{Error, Limits};

/// How a decoder parses a complete file. With `verify`, the file's own
/// `cSUM` table is checked when it carries one, whether or not the outer
/// file has one; without, nested and outer tables are skipped alike.
/// `limits`, when given, are checked right after each file's header.
#[derive(Clone, Copy)]
pub(crate) struct NestedPolicy {
    pub(crate) verify: bool,
    pub(crate) limits: Option<Limits>,
}

impl NestedPolicy {
    pub(crate) fn parse_admitted<'a>(
        &self,
        file: &'a [u8],
        admission: &impl crate::parse::limits::Admission,
    ) -> Result<File<'a>, Error> {
        {
            crate::parse::header::header_version(file)?;
            crate::v4::admitted::parse(file, admission, self.verify, self.limits)
        }
    }

    pub(crate) fn parse_decodable_admitted<'a>(
        &self,
        file: &'a [u8],
        admission: &impl crate::parse::limits::Admission,
    ) -> Result<File<'a>, Error> {
        let hp = crate::parse::header::read_versioned(
            &mut crate::ByteReader::new(file),
            admission.v4_resume().header_limit(),
        )?;
        crate::parse::header::check_decodable(&hp.header, hp.declared)?;
        self.parse_admitted(file, admission)
    }
    /// Parses `file`: header, chunks (checksum per the policy) and `DATA`
    /// framing.
    pub(crate) fn parse<'a>(&self, file: &'a [u8]) -> Result<File<'a>, Error> {
        self.parse_admitted(file, &Unrestricted)
    }

    /// [`Self::parse`] after checking that this build decodes what the
    /// header declares (SPEC 0: from the header, before the chunks).
    pub(crate) fn parse_decodable<'a>(&self, file: &'a [u8]) -> Result<File<'a>, Error> {
        let hp = crate::parse::header::read_versioned(&mut crate::ByteReader::new(file), u64::MAX)?;
        crate::parse::header::check_decodable(&hp.header, hp.declared)?;
        self.parse(file)
    }
}
