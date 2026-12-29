//! Python bindings. The GIL serialises calls, so Python code uses the core directly rather than through `owner`.

use pyo3::exceptions::{PyKeyError, PyMemoryError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::core::{Core, CoreError, Fence, PageId, SeqId, StepId, StepPlan};
use crate::scheduler::{Action, Config, Cost, Kind, RequestError, RequestId, Scheduler, Token, Work};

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

fn refused(err: RequestError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

/// One step for the device.
#[pyclass(name = "Work", module = "_pageforge", frozen)]
struct PyWork(Work);

#[pymethods]
impl PyWork {
    /// "decode", "prefill", "swap_out" or "swap_in".
    #[getter]
    fn kind(&self) -> &'static str {
        match self.0.kind {
            Kind::Decode => "decode",
            Kind::Prefill => "prefill",
            Kind::SwapOut => "swap_out",
            Kind::SwapIn => "swap_in",
        }
    }

    #[getter]
    fn step(&self) -> StepId {
        self.0.plan.step
    }

    /// `(request, slot, start, n, sample)` for each row.
    #[getter]
    fn rows(&self) -> Vec<(RequestId, usize, usize, usize, bool)> {
        self.0.rows.iter().map(|r| (r.request, r.slot, r.start, r.n, r.sample)).collect()
    }

    /// Input tokens of all rows, in order.
    #[getter]
    fn tokens(&self) -> Vec<Token> {
        self.0.tokens.clone()
    }

    /// Changed block table entries: `(slot, index, page, generation)`.
    #[getter]
    fn entries(&self) -> Vec<(usize, usize, PageId, u32)> {
        self.0.entries.clone()
    }

    /// Pages to copy, `(from, to)`, before the step does anything else.
    #[getter]
    fn copies(&self) -> Vec<(PageId, PageId)> {
        self.0.plan.copies.clone()
    }

    /// Block table of one row.
    fn pages(&self, row: usize) -> PyResult<Vec<PageId>> {
        let seq = self.0.plan.seqs.get(row).ok_or_else(|| PyValueError::new_err("no such row"))?;
        Ok(seq.pages.clone())
    }
}

/// Decides what the engine runs next. See `scheduler.rs` for the rules.
///
/// `next()` returns a `Work`, or "wait" (an open step must close or a fence pass first), or None (no requests).
#[pyclass(name = "Scheduler", module = "_pageforge")]
struct PyScheduler(Scheduler);

#[pymethods]
impl PyScheduler {
    #[new]
    #[pyo3(signature = (*, pages, page_size, slots, max_tokens, chunk, reserve, exact, swap_pages))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        pages: usize,
        page_size: usize,
        slots: usize,
        max_tokens: usize,
        chunk: usize,
        reserve: usize,
        exact: bool,
        swap_pages: usize,
    ) -> PyResult<Self> {
        let cost = Cost::default();
        let config = Config { pages, page_size, slots, max_tokens, chunk, reserve, exact, swap_pages, cost };
        Scheduler::new(config).map(Self).map_err(to_py)
    }

    /// Queue a request and return its id. It ends after `max_new` tokens, or after a token from `stop`.
    fn add(&mut self, prompt: Vec<Token>, max_new: usize, stop: Vec<Token>) -> PyResult<RequestId> {
        self.0.add(&prompt, max_new, &stop).map_err(refused)
    }

    /// Forget a request. False if it is not known, or finished.
    fn cancel(&mut self, request: RequestId) -> bool {
        self.0.cancel(request)
    }

    fn next(&mut self, py: Python<'_>) -> PyResult<Option<PyObject>> {
        Ok(match self.0.next() {
            Action::Run(work) => Some(Py::new(py, PyWork(work))?.into_any()),
            Action::Wait => Some(pyo3::types::PyString::new(py, "wait").into_any().unbind()),
            Action::Idle => None,
        })
    }

    /// The step's work is queued on the device. Returns its fence.
    fn submit(&mut self, step: StepId) -> PyResult<Fence> {
        self.0.submit(step).map_err(to_py)
    }

    /// The step succeeded: `sampled` has one token per row, `faulted` the rows with a stale block table entry. Returns
    /// the requests that ended, `(request, output, failed)`.
    fn commit(
        &mut self,
        step: StepId,
        sampled: Vec<Token>,
        faulted: Vec<usize>,
    ) -> PyResult<Vec<(RequestId, Vec<Token>, bool)>> {
        let finished = self.0.commit(step, &sampled, &faulted).map_err(to_py)?;
        Ok(finished.into_iter().map(|f| (f.request, f.output, f.failed)).collect())
    }

    /// The step failed. Its requests are as they were before.
    fn abort(&mut self, step: StepId) -> PyResult<()> {
        self.0.abort(step).map_err(to_py)
    }

    /// Every fence up to `fence` has passed.
    fn retire(&mut self, fence: Fence) -> PyResult<()> {
        self.0.retire(fence).map_err(to_py)
    }

    /// Costs of copying a page, prefilling a token and decoding one, in any one unit.
    fn set_cost(&mut self, page_copy: u64, prefill_token: u64, decode_token: u64) {
        self.0.set_cost(Cost { page_copy, prefill_token, decode_token });
    }

    /// Give back the cached prefixes that no request uses. Returns how many pages.
    fn drop_cache(&mut self) -> usize {
        self.0.drop_cache()
    }

    /// Requests that hold pages, and all others.
    fn queue(&self) -> (usize, usize) {
        self.0.queue()
    }

    fn free_pages(&self) -> usize {
        self.0.core().free_pages()
    }

    fn quarantined_pages(&self) -> usize {
        self.0.core().quarantined_pages()
    }

    fn issued_fence(&self) -> Fence {
        self.0.core().issued_fence()
    }

    /// What happened so far, by name.
    fn counters(&self) -> std::collections::BTreeMap<&'static str, u64> {
        let c = self.0.counters();
        [
            ("shared_tokens", c.shared_tokens),
            ("hash_collisions", c.hash_collisions),
            ("evicted_pages", c.evicted_pages),
            ("swapped_out", c.swapped_out),
            ("swapped_in", c.swapped_in),
            ("recomputed", c.recomputed),
        ]
        .into()
    }

    /// Raise RuntimeError if any invariant is broken.
    fn check_invariants(&self) -> PyResult<()> {
        self.0.check_invariants().map_err(PyRuntimeError::new_err)
    }
}

#[pymodule]
fn _pageforge(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPageForge>()?;
    m.add_class::<PyStepPlan>()?;
    m.add_class::<PyScheduler>()?;
    m.add_class::<PyWork>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
