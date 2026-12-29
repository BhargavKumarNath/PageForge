//! Python bindings. The GIL serialises calls, so Python code uses the core directly rather than through `owner`.

use pyo3::exceptions::{PyKeyError, PyMemoryError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::core::{Core, CoreError, Fence, PageId, SeqId, StepId, StepPlan};

fn to_py(err: CoreError) -> PyErr {
    let msg = err.to_string();
    match err {
        CoreError::OutOfPages { .. } => PyMemoryError::new_err(msg),
        CoreError::UnknownSequence(_) | CoreError::UnknownStep(_) => PyKeyError::new_err(msg),
        CoreError::SequenceBusy(_) | CoreError::NotSubmitted(_) | CoreError::AlreadySubmitted(_) => {
            PyRuntimeError::new_err(msg)
        }
        CoreError::UnknownFence(_) | CoreError::InvalidPrefix { .. } | CoreError::InvalidConfig(_) => {
            PyValueError::new_err(msg)
        }
    }
}

/// One reserved step. `seqs` lists `(seq_id, past_len, n_new, pages)` in the order reserved.
#[pyclass(name = "StepPlan", module = "_pageforge", frozen)]
struct PyStepPlan(StepPlan);

#[pymethods]
impl PyStepPlan {
    #[getter]
    fn step(&self) -> StepId {
        self.0.step
    }

    #[getter]
    fn seqs(&self) -> Vec<(SeqId, usize, usize, Vec<PageId>)> {
        self.0.seqs.iter().map(|s| (s.seq, s.past_len, s.n_new, s.pages.clone())).collect()
    }

    /// Pages to copy, `(from, to)`, before the step does anything else.
    #[getter]
    fn copies(&self) -> Vec<(PageId, PageId)> {
        self.0.copies.clone()
    }
}

/// Pages, sequences and steps for one KV-cache pool.
///
/// A step is `reserve -> submit -> commit | abort`. Running out of pages raises MemoryError and reserves nothing. An
/// unknown sequence or step raises KeyError, and a call out of order raises RuntimeError.
#[pyclass(name = "PageForge", module = "_pageforge")]
struct PyPageForge(Core);

#[pymethods]
impl PyPageForge {
    #[new]
    fn new(n_pages: usize, page_size: usize) -> PyResult<Self> {
        Core::new(n_pages, page_size).map(Self).map_err(to_py)
    }

    /// Register an empty sequence and return its id. Ids are never reused.
    fn create_seq(&mut self) -> SeqId {
        self.0.create_seq()
    }

    /// New sequence sharing `parent`'s first `n_tokens` committed tokens. If that ends inside a page, the plan of the
    /// next step that writes it lists the page in `copies`.
    fn fork_prefix(&mut self, parent: SeqId, n_tokens: usize) -> PyResult<SeqId> {
        self.0.fork_prefix(parent, n_tokens).map_err(to_py)
    }

    /// Drop a sequence and return its pages. They are reused once its last fence has passed.
    fn free_seq(&mut self, seq_id: SeqId) -> PyResult<Vec<PageId>> {
        self.0.free_seq(seq_id).map_err(to_py)
    }

    /// Reserve pages for `[(seq_id, n_new_tokens), ...]`, for all of them or none.
    fn reserve(&mut self, work: Vec<(SeqId, usize)>) -> PyResult<PyStepPlan> {
        self.0.reserve(&work).map(PyStepPlan).map_err(to_py)
    }

    /// The step's work is queued on the device. Returns its fence.
    fn submit(&mut self, step: StepId) -> PyResult<Fence> {
        self.0.submit(step).map_err(to_py)
    }

    /// Make a submitted step's tokens part of its sequences.
    fn commit(&mut self, step: StepId) -> PyResult<()> {
        self.0.commit(step).map_err(to_py)
    }

    /// Drop a step, leaving its sequences as they were before `reserve`.
    fn abort(&mut self, step: StepId) -> PyResult<()> {
        self.0.abort(step).map_err(to_py)
    }

    /// Every fence up to `fence` has passed.
    fn retire(&mut self, fence: Fence) -> PyResult<()> {
        self.0.retire(fence).map_err(to_py)
    }

    /// Committed pages of a sequence in logical order (empty if it is unknown).
    fn pages_for(&self, seq_id: SeqId) -> Vec<PageId> {
        self.0.pages_for(seq_id).map(<[_]>::to_vec).unwrap_or_default()
    }

    /// Committed tokens of a sequence, or None if it is unknown.
    fn seq_len(&self, seq_id: SeqId) -> Option<usize> {
        self.0.seq_len(seq_id)
    }

    fn pages_needed(&self, n_tokens: usize) -> usize {
        self.0.pages_needed(n_tokens)
    }

    fn free_pages(&self) -> usize {
        self.0.free_pages()
    }

    fn quarantined_pages(&self) -> usize {
        self.0.quarantined_pages()
    }

    fn used_pages(&self) -> usize {
        self.0.used_pages()
    }

    fn total_pages(&self) -> usize {
        self.0.total_pages()
    }

    fn num_sequences(&self) -> usize {
        self.0.num_sequences()
    }

    fn issued_fence(&self) -> Fence {
        self.0.issued_fence()
    }

    #[getter]
    fn page_size(&self) -> usize {
        self.0.page_size()
    }

    /// Raise RuntimeError if any allocator invariant is broken.
    fn check_invariants(&self) -> PyResult<()> {
        self.0.check_invariants().map_err(PyRuntimeError::new_err)
    }

    fn __repr__(&self) -> String {
        format!(
            "PageForge(total_pages={}, page_size={}, free={}, quarantined={}, sequences={})",
            self.0.total_pages(),
            self.0.page_size(),
            self.0.free_pages(),
            self.0.quarantined_pages(),
            self.0.num_sequences()
        )
    }
}

#[pymodule]
fn _pageforge(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPageForge>()?;
    m.add_class::<PyStepPlan>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
