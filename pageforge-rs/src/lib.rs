//! PageForge core: transactional page allocation for a paged KV-cache.
//!
//! Built as the Python extension module `_pageforge` when the `python` feature is on (maturin does this). Without it,
//! the crate is plain Rust with no dependencies, and knows nothing about Python or CUDA.

pub mod core;
pub mod owner;
mod pool;
#[cfg(feature = "python")]
mod python;

pub use crate::core::{Core, CoreError, Fence, PageId, PlannedSeq, SeqId, StepId, StepPlan};
