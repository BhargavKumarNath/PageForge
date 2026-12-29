//! PageForge core: transactional page allocation for a paged KV-cache, and the scheduler that drives it.
//!
//! Built as the Python extension module `_pageforge` when the `python` feature is on (maturin does this). Without it,
//! the crate is plain Rust with no dependencies, and knows nothing about Python or CUDA.

pub mod core;
pub mod owner;
mod pool;
mod prefix;
#[cfg(feature = "python")]
mod python;
pub mod scheduler;

pub use crate::core::{Core, CoreError, Fence, PageId, PlannedSeq, SeqId, StepId, StepPlan};
