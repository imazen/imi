//! DC coverage is geometry, independent of numeric model selection.

use crate::Error;

/// Uniform DC stripe span: each DC unit covers up to `length` consecutive AC
/// stripes within a spatial tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DcCoverage {
    length: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Span {
    pub start: u32,
    pub end: u32,
    pub id: u64,
}

impl DcCoverage {
    pub(crate) fn new(
        length: u32,
        stripes: u32,
        groups: u32,
        tile_rows: u32,
    ) -> Result<Self, Error> {
        if stripes == 0 || groups == 0 || tile_rows == 0 {
            return Err(Error::Corrupt("V4 DC coverage geometry"));
        }
        if length == 0 {
            return Err(Error::Corrupt("zero V4 DC coverage span"));
        }
        Ok(Self { length })
    }

    pub(crate) fn span(
        &self,
        stripe: u32,
        column: u32,
        stripes: u32,
        groups: u32,
        tile_rows: u32,
    ) -> Result<Span, Error> {
        if stripe >= stripes || column >= groups {
            return Err(Error::Corrupt("V4 DC coverage identity"));
        }
        let base = stripe / tile_rows * tile_rows;
        let start = base + (stripe - base) / self.length * self.length;
        let end = (u64::from(start) + u64::from(self.length))
            .min(u64::from(base) + u64::from(tile_rows))
            .min(u64::from(stripes)) as u32;
        Ok(Span {
            start,
            end,
            id: u64::from(start) * u64::from(groups) + u64::from(column),
        })
    }

    pub(crate) fn max_span(&self, stripes: u32, tile_rows: u32) -> u32 {
        self.length.min(stripes).min(tile_rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coverage_clips_uniform_spans_at_spatial_boundaries() {
        let coverage = DcCoverage::new(2, 7, 2, 3).unwrap();
        for (stripe, (start, end)) in [(0, 2), (0, 2), (2, 3), (3, 5), (3, 5), (5, 6), (6, 7)]
            .into_iter()
            .enumerate()
        {
            for column in 0..2 {
                assert_eq!(
                    coverage.span(stripe as u32, column, 7, 2, 3).unwrap(),
                    Span {
                        start,
                        end,
                        id: u64::from(start) * 2 + u64::from(column)
                    }
                );
            }
        }
        assert_eq!(coverage.max_span(7, 3), 2);
        let huge = DcCoverage::new(1, u32::MAX, u32::MAX, u32::MAX).unwrap();
        let at = huge
            .span(u32::MAX - 1, u32::MAX - 1, u32::MAX, u32::MAX, u32::MAX)
            .unwrap();
        assert_eq!((at.start, at.end), (u32::MAX - 1, u32::MAX));
        assert!(at.id > u64::from(u32::MAX));
        assert!(DcCoverage::new(0, 7, 2, 3).is_err());
    }
}
