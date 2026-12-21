//! The lossy head's parameters (SPEC 2.8): a presence mask whose clear bits
//! take the frozen defaults, the quantizer scale, then the fields that
//! differ from their defaults in presence-bit order.

use super::*;

/// Highest valid base matrix ID (0 = XYB, 1 = QYbr).
pub(crate) const MAX_MATRIX: u8 = 1;

pub(super) fn defaults(color: LossyColor, kind: InputKind) -> [f32; 3] {
    color.default_scales_for(kind)
}
pub(super) fn default_matrix(color: LossyColor) -> u8 {
    color.default_wire_matrix()
}

/// The head's parameters.
#[cfg(feature = "encode")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Params {
    pub scale: [f32; 3],
    pub qp: QParams,
    pub entropy: LossyEntropy,
    pub seed: crate::seeds::Selection,
}
