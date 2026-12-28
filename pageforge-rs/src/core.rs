//! Sequences and transactional steps over the page pool.
//!
//! One forward pass over a batch is a step:
//!
//! ```text
//! reserve -> submit -> commit | abort      (abort is also allowed before submit)
//! ```
//!
//! * `reserve` takes the pages the step will write, for all its sequences or for none, and returns an immutable
//!   [`StepPlan`]. Block tables and lengths do not change yet.
//! * `submit` says the step's work is now on the device queue, and returns the fence that passes when it is done.
//!   Work must not touch the pages before `reserve` or be queued after `submit`.
//! * `commit` advances lengths and block tables. `abort` leaves them as they were before `reserve`.
//! * `retire(fence)` reports fences as passed. A released page stays in quarantine until the fence of the last step
//!   that could read or write it has passed, whether that step committed or not.
//!
//! Fences protect pages that change hands, not pages a sequence keeps: after an abort, late writes of the failed step
//! still land in the tail page that the retry writes. The device must therefore run the steps of one sequence in order
//! (one stream, or a wait on the previous fence). A fork counts as a step of its parent too.
//!
//! Sequence ids are issued here and never reused. Pages are shared only through [`Core::fork_prefix`], and only when
//! full. Full pages are never written again, so no copy-on-write is needed yet.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::pool::PagePool;

pub type PageId = u32;
pub type SeqId = u64;
pub type StepId = u64;
/// Position on the device's timeline. Fences pass in order; 0 has always passed.
pub type Fence = u64;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoreError {
    /// More pages needed than are free. Nothing was reserved. Quarantined pages become free as fences pass.
    OutOfPages {
        requested: usize,
        free: usize,
        quarantined: usize,
    },
    /// Never issued, or already freed.
    UnknownSequence(SeqId),
    /// The sequence is already part of an open step.
    SequenceBusy(SeqId),
    /// Never issued, or already closed.
    UnknownStep(StepId),
    /// `commit` before `submit`.
    NotSubmitted(StepId),
    AlreadySubmitted(StepId),
    /// `retire` of a fence that was never issued.
    UnknownFence(Fence),
    /// A shared prefix must be whole pages that the parent has committed.
    InvalidPrefix {
        tokens: usize,
        committed: usize,
    },
    InvalidConfig(&'static str),
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfPages { requested, free, quarantined } => {
                write!(f, "out of pages: requested {requested}, {free} free, {quarantined} waiting for a fence")
            }
            Self::UnknownSequence(id) => write!(f, "unknown sequence {id}"),
            Self::SequenceBusy(id) => write!(f, "sequence {id} is already in an open step"),
            Self::UnknownStep(id) => write!(f, "unknown step {id}"),
            Self::NotSubmitted(id) => write!(f, "step {id} was not submitted"),
            Self::AlreadySubmitted(id) => write!(f, "step {id} was already submitted"),
            Self::UnknownFence(id) => write!(f, "fence {id} was never issued"),
            Self::InvalidPrefix { tokens, committed } => {
                write!(f, "cannot share {tokens} tokens: need whole pages within the {committed} committed")
            }
            Self::InvalidConfig(msg) => write!(f, "invalid configuration: {msg}"),
        }
    }
}

impl std::error::Error for CoreError {}

/// One sequence's part of a step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedSeq {
    pub seq: SeqId,
    /// Committed tokens, to read from `pages`.
    pub past_len: usize,
    /// Tokens to write at `past_len..past_len + n_new`. Zero makes the step read-only for this sequence.
    pub n_new: usize,
    /// Block table for the step: page `i` holds tokens `i * page_size..(i + 1) * page_size`.
    pub pages: Vec<PageId>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepPlan {
    pub step: StepId,
    pub seqs: Vec<PlannedSeq>,
}

#[derive(Debug, Clone, Default)]
struct Sequence {
    /// Pages of committed tokens: exactly `pages_needed(len)`.
    pages: Vec<PageId>,
    len: usize,
    step: Option<StepId>,
    /// Last submitted step that included this sequence.
    last_fence: Fence,
    /// Freed while in an open step. Invisible to callers, released when the step closes.
    closing: bool,
}

#[derive(Debug, Clone)]
struct Reservation {
    seq: SeqId,
    n_new: usize,
    new_pages: Vec<PageId>,
}

#[derive(Debug, Clone)]
struct Step {
    work: Vec<Reservation>,
    fence: Option<Fence>,
}

#[derive(Debug, Clone)]
pub struct Core {
    pool: PagePool,
    page_size: usize,
    // BTreeMap rather than HashMap: iteration order is part of being reproducible from a seed.
    seqs: BTreeMap<SeqId, Sequence>,
    steps: BTreeMap<StepId, Step>,
    next_seq: SeqId,
    next_step: StepId,
    issued: Fence,
}

impl Core {
    pub fn new(n_pages: usize, page_size: usize) -> Result<Self, CoreError> {
        if page_size == 0 {
            return Err(CoreError::InvalidConfig("page_size must be > 0"));
        }
        Ok(Self {
            pool: PagePool::new(n_pages)?,
            page_size,
            seqs: BTreeMap::new(),
            steps: BTreeMap::new(),
            next_seq: 0,
            next_step: 0,
            issued: 0,
        })
    }

    // -- sequences ----------------------------------------------------------

    /// Register an empty sequence. Ids are never reused.
    pub fn create_seq(&mut self) -> SeqId {
        self.insert(Sequence::default())
    }

    /// New sequence sharing the first `tokens` committed tokens of `parent`, which must be whole pages.
    pub fn fork_prefix(&mut self, parent: SeqId, tokens: usize) -> Result<SeqId, CoreError> {
        let source = self.live(parent)?;
        if tokens > source.len || tokens % self.page_size != 0 {
            return Err(CoreError::InvalidPrefix { tokens, committed: source.len });
        }
        let pages = source.pages[..tokens / self.page_size].to_vec();
        self.pool.share(&pages);
        Ok(self.insert(Sequence { pages, len: tokens, ..Sequence::default() }))
    }

    /// Drop a sequence and return the pages it held. If it is in an open step they are released when the step closes,
    /// and in any case they are reused only after the fences of that sequence have passed.
    pub fn free_seq(&mut self, seq: SeqId) -> Result<Vec<PageId>, CoreError> {
        let pages = self.live(seq)?.pages.clone();
        if let Some(s) = self.seqs.get_mut(&seq) {
            s.closing = true;
        }
        self.release_if_closing(seq);
        Ok(pages)
    }

    // -- steps --------------------------------------------------------------

    /// Reserve pages for `(sequence, new tokens)` pairs: all of them, or none and an error.
    pub fn reserve(&mut self, work: &[(SeqId, usize)]) -> Result<StepPlan, CoreError> {
        let mut seen = BTreeSet::new();
        let mut missing = Vec::with_capacity(work.len());
        for &(seq, n_new) in work {
            let s = self.live(seq)?;
            if s.step.is_some() || !seen.insert(seq) {
                return Err(CoreError::SequenceBusy(seq));
            }
            // Saturation turns an absurd request into OutOfPages instead of an overflow.
            missing.push(self.pages_needed(s.len.saturating_add(n_new)) - s.pages.len());
        }
        let total = missing.iter().fold(0usize, |sum, &n| sum.saturating_add(n));
        let mut fresh = self.pool.alloc(total)?.into_iter();

        let step = self.next_step;
        self.next_step += 1;
        let mut plan = StepPlan { step, seqs: Vec::with_capacity(work.len()) };
        let mut reservations = Vec::with_capacity(work.len());
        for (&(seq, n_new), n_pages) in work.iter().zip(missing) {
            let new_pages: Vec<PageId> = fresh.by_ref().take(n_pages).collect();
            if let Some(s) = self.seqs.get_mut(&seq) {
                s.step = Some(step);
                let pages = [s.pages.as_slice(), &new_pages].concat();
                plan.seqs.push(PlannedSeq { seq, past_len: s.len, n_new, pages });
            }
            reservations.push(Reservation { seq, n_new, new_pages });
        }
        self.steps.insert(step, Step { work: reservations, fence: None });
        Ok(plan)
    }

    /// The step's work has been queued on the device. Returns the fence that passes once all of it is done.
    pub fn submit(&mut self, step: StepId) -> Result<Fence, CoreError> {
        let entry = self.steps.get_mut(&step).ok_or(CoreError::UnknownStep(step))?;
        if entry.fence.is_some() {
            return Err(CoreError::AlreadySubmitted(step));
        }
        self.issued += 1;
        entry.fence = Some(self.issued);
        for r in &entry.work {
            if let Some(s) = self.seqs.get_mut(&r.seq) {
                s.last_fence = self.issued;
            }
        }
        Ok(self.issued)
    }

    /// The step succeeded: its new tokens become part of each sequence.
    pub fn commit(&mut self, step: StepId) -> Result<(), CoreError> {
        match self.steps.get(&step) {
            None => return Err(CoreError::UnknownStep(step)),
            Some(s) if s.fence.is_none() => return Err(CoreError::NotSubmitted(step)),
            Some(_) => self.close(step, true),
        }
        Ok(())
    }

    /// The step failed or was dropped: every sequence is as it was before `reserve`.
    pub fn abort(&mut self, step: StepId) -> Result<(), CoreError> {
        if !self.steps.contains_key(&step) {
            return Err(CoreError::UnknownStep(step));
        }
        self.close(step, false);
        Ok(())
    }

    /// Every fence up to `fence` has passed. Reporting an older fence again is harmless.
    pub fn retire(&mut self, fence: Fence) -> Result<(), CoreError> {
        if fence > self.issued {
            return Err(CoreError::UnknownFence(fence));
        }
        self.pool.retire(fence);
        Ok(())
    }

    // -- internals ----------------------------------------------------------

    fn insert(&mut self, s: Sequence) -> SeqId {
        let id = self.next_seq;
        self.next_seq += 1;
        self.seqs.insert(id, s);
        id
    }

    fn live(&self, seq: SeqId) -> Result<&Sequence, CoreError> {
        self.seqs.get(&seq).filter(|s| !s.closing).ok_or(CoreError::UnknownSequence(seq))
    }

    fn close(&mut self, step: StepId, commit: bool) {
        let Some(Step { work, fence }) = self.steps.remove(&step) else { return };
        for Reservation { seq, n_new, new_pages } in work {
            if let Some(s) = self.seqs.get_mut(&seq) {
                s.step = None;
                if commit {
                    s.len += n_new;
                    s.pages.extend(&new_pages);
                }
            }
            if !commit {
                // Never submitted means never touched by the device: fence 0 has always passed.
                self.pool.release(&new_pages, fence.unwrap_or(0));
            }
            self.release_if_closing(seq);
        }
    }

    fn release_if_closing(&mut self, seq: SeqId) {
        if self.seqs.get(&seq).is_some_and(|s| s.closing && s.step.is_none()) {
            if let Some(s) = self.seqs.remove(&seq) {
                self.pool.release(&s.pages, s.last_fence);
            }
        }
    }

    // -- queries ------------------------------------------------------------

    pub fn page_size(&self) -> usize {
        self.page_size
    }

    pub fn total_pages(&self) -> usize {
        self.pool.total()
    }

    /// Pages that can be reserved now.
    pub fn free_pages(&self) -> usize {
        self.pool.free_count()
    }

    /// Released pages waiting for a fence.
    pub fn quarantined_pages(&self) -> usize {
        self.pool.quarantined_count()
    }

    /// Pages held by sequences and open steps.
    pub fn used_pages(&self) -> usize {
        self.total_pages() - self.free_pages() - self.quarantined_pages()
    }

    pub fn num_sequences(&self) -> usize {
        self.seqs.values().filter(|s| !s.closing).count()
    }

    /// Latest fence issued by `submit`.
    pub fn issued_fence(&self) -> Fence {
        self.issued
    }

    /// Pages needed to hold `n_tokens` tokens.
    pub fn pages_needed(&self, n_tokens: usize) -> usize {
        n_tokens.div_ceil(self.page_size)
    }

    /// Committed tokens of a sequence.
    pub fn seq_len(&self, seq: SeqId) -> Option<usize> {
        self.live(seq).ok().map(|s| s.len)
    }

    /// Committed block table of a sequence.
    pub fn pages_for(&self, seq: SeqId) -> Option<&[PageId]> {
        self.live(seq).ok().map(|s| s.pages.as_slice())
    }

    /// Verify every rule this module relies on. O(pages + tables).
    pub fn check_invariants(&self) -> Result<(), String> {
        let mut holders = vec![0u32; self.total_pages()];
        let tables = self.seqs.values().map(|s| &s.pages);
        let reserved = self.steps.values().flat_map(|s| s.work.iter().map(|r| &r.new_pages));
        for &p in tables.chain(reserved).flatten() {
            holders[p as usize] += 1;
        }
        self.pool.check(&holders)?;

        for (id, s) in &self.seqs {
            if s.pages.len() != self.pages_needed(s.len) {
                return Err(format!("sequence {id} has {} pages for {} tokens", s.pages.len(), s.len));
            }
            if s.pages.iter().collect::<BTreeSet<_>>().len() != s.pages.len() {
                return Err(format!("sequence {id} lists a page twice"));
            }
            // The next token goes into the tail page unless it is full, so a partly filled page must not be shared.
            if s.len % self.page_size != 0 && s.pages.last().is_some_and(|&p| holders[p as usize] != 1) {
                return Err(format!("sequence {id} shares a page it can still write"));
            }
            if s.closing && s.step.is_none() {
                return Err(format!("sequence {id} was freed but not released"));
            }
            if let Some(step) = s.step {
                let listed = self.steps.get(&step).map_or(0, |t| t.work.iter().filter(|r| r.seq == *id).count());
                if listed != 1 {
                    return Err(format!("sequence {id} appears {listed} times in its step {step}"));
                }
            }
        }
        for (id, t) in &self.steps {
            if let Some(r) = t.work.iter().find(|r| self.seqs.get(&r.seq).map(|s| s.step) != Some(Some(*id))) {
                return Err(format!("step {id} lists sequence {}, which is not in it", r.seq));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
