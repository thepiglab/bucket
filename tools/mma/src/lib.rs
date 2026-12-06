//! Shared pure-Rust Rooted Anisotropic Geodesic Arterial Tree core for MMA segmentation.
//!
//! - Native CLI builds (`default` / `cli` feature): Rayon multi-threading, NIfTI-1 I/O, QC PNGs.
//! - Browser WASM builds (`default-features = false, features = ["serde"]`): zero-copy over
//!   in-memory `i16` CT volumes with incremental non-blocking `MmaSession` stepping.

pub mod diameter;
pub mod distance;
pub mod img;
pub mod m1;
pub mod m1_classical;
pub mod math;
pub mod routing;
pub mod session;
pub mod tree;

#[cfg(feature = "cli")]
pub mod nifti;
#[cfg(feature = "cli")]
pub mod qc;
