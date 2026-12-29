//! What to run next: continuous batching over the paged KV-cache.
//!
//! ```text
//! add -> [ next -> submit -> commit | abort ]* -> Finished
//! ```
//!
//! [`Scheduler::next`] returns one piece of [`Work`] for the device. The rules:
//!
//! * **Decode first.** One token for every request that is past its prompt. Between two such steps, at most one chunk of
//!   one prompt.
//! * **First come, first served.** Requests start in order of arrival, one prompt at a time. So when the next one starts,
//!   whatever it shares with the one before is already there to be shared.
//! * **Start only with room to spare**: pages for its whole prompt, plus a reserve for those already running.
//! * **When pages run out**, first evict cached prefixes, then preempt the newest request. It is swapped to host memory
//!   or computed again later, whichever costs less. The oldest request is never preempted, so there is always progress.
//!
//! Chunks end at fixed positions (multiples of [`Config::chunk`]). With [`Config::exact`], a request is computed in the
//! same pieces whatever else happens: shared prefixes are whole chunks, and a preempted request replays its generated
//! tokens one by one. That is what makes its result independent of the load, bit for bit, as far as the model's own
//! operations allow it.

use std::collections::BTreeMap;
use std::fmt;

use crate::core::{Core, CoreError, Fence, PageId, SeqId, StepId, StepPlan};
use crate::prefix::PrefixIndex;
pub use crate::prefix::Token;

pub type RequestId = u64;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    pub pages: usize,
    pub page_size: usize,
    /// Most requests that hold pages at the same time. Each has a slot, which names its block table on the device.
    pub slots: usize,
    /// Longest request, prompt and output together.
    pub max_tokens: usize,
    /// Most prompt tokens in one step. A multiple of the page size.
    pub chunk: usize,
    /// Free pages to leave per running request when another one starts.
    pub reserve: usize,
    /// Keep the results of a request independent of the load, at the price of less sharing.
    pub exact: bool,
    /// Host memory for swapped requests, in pages.
    pub swap_pages: usize,
    pub cost: Cost,
}

/// Measured on the machine, in any one unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Cost {
    /// Copy one page to or from the host.
    pub page_copy: u64,
    pub prefill_token: u64,
    /// One row of a decode step.
    pub decode_token: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// One token for each row.
    Decode,
    /// A chunk of a prompt. One row.
    Prefill,
    /// Copy the first `start` tokens of one request to the host.
    SwapOut,
    /// Copy `n` tokens of one request back.
    SwapIn,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Row {
    pub request: RequestId,
    pub slot: usize,
    /// Tokens already in the pages.
    pub start: usize,
    pub n: usize,
    /// The step reaches the last known token, so the model's output for it decides the next one.
    pub sample: bool,
}

/// One step for the device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Work {
    pub kind: Kind,
    pub rows: Vec<Row>,
    /// Input tokens of all rows, in order.
    pub tokens: Vec<Token>,
    /// Changed block table entries: slot, index, page, generation of that page. They also carry every generation that
    /// has changed, because a page gets a new one only when somebody gets the page.
    pub entries: Vec<(usize, usize, PageId, u32)>,
    pub plan: StepPlan,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    Run(Work),
    /// Nothing to do before an open step closes or a fence passes.
    Wait,
    /// No requests.
    Idle,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finished {
    pub request: RequestId,
    pub output: Vec<Token>,
    /// The device found a stale block table entry. The output is what was generated before.
    pub failed: bool,
}

/// What happened so far.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Counters {
    pub shared_tokens: u64,
    pub hash_collisions: u64,
    pub evicted_pages: u64,
    pub swapped_out: u64,
    pub swapped_in: u64,
    pub recomputed: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RequestError {
    EmptyPrompt,
    NothingToGenerate,
    /// More tokens than one request may have.
    TooLong {
        tokens: usize,
        limit: usize,
    },
}

impl fmt::Display for RequestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyPrompt => f.write_str("the prompt is empty"),
            Self::NothingToGenerate => f.write_str("max_new must be at least 1"),
            Self::TooLong { tokens, limit } => {
                write!(f, "prompt and output need {tokens} tokens, the limit is {limit}")
            }
        }
    }
}

impl std::error::Error for RequestError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    /// Holds nothing.
    Waiting,
    /// Holds a slot and pages.
    Running { seq: SeqId, slot: usize, busy: bool },
    /// The first `len` tokens are in host memory.
    Swapped { len: usize },
}

#[derive(Debug, Clone)]
struct Request {
    /// Prompt and output.
    tokens: Vec<Token>,
    prompt: usize,
    max_new: usize,
    stop: Vec<Token>,
    state: State,
    /// Cleared when a swap failed: the next preemption computes it again.
    may_swap: bool,
}

/// Result of trying to reserve pages.
enum Room {
    Plan(StepPlan),
    /// Pages were given back, or a request lost its place. Look again.
    Retry,
    Run(Work),
    /// Pages are on their way.
    Wait,
    /// Only older requests hold pages. They go first.
    Yield,
}

#[derive(Debug, Clone)]
pub struct Scheduler {
    config: Config,
    core: Core,
    index: PrefixIndex,
    requests: BTreeMap<RequestId, Request>,
    open: BTreeMap<StepId, (Kind, Vec<Row>)>,
    /// What the device's block tables hold, by slot. Unknown entries are missing.
    tables: Vec<Vec<(PageId, u32)>>,
    next_request: RequestId,
    decoded_last: bool,
    counters: Counters,
}

impl Scheduler {
    pub fn new(config: Config) -> Result<Self, CoreError> {
        let core = Core::new(config.pages, config.page_size)?;
        if config.slots == 0 || config.max_tokens == 0 {
            return Err(CoreError::InvalidConfig("slots and max_tokens must be > 0"));
        }
        if config.chunk == 0 || config.chunk % config.page_size != 0 {
            return Err(CoreError::InvalidConfig("chunk must be a multiple of page_size"));
        }
        Ok(Self {
            core,
            index: PrefixIndex::new(),
            requests: BTreeMap::new(),
            open: BTreeMap::new(),
            tables: vec![Vec::new(); config.slots],
            next_request: 0,
            decoded_last: false,
            counters: Counters::default(),
            config,
        })
    }

    // -- requests -----------------------------------------------------------------------------------------------------

    /// Queue a request for up to `max_new` tokens. It ends early after a token from `stop`.
    pub fn add(&mut self, prompt: &[Token], max_new: usize, stop: &[Token]) -> Result<RequestId, RequestError> {
        if prompt.is_empty() {
            return Err(RequestError::EmptyPrompt);
        }
        if max_new == 0 {
            return Err(RequestError::NothingToGenerate);
        }
        // The last request standing must fit into the pool, or it could never finish.
        let limit = self.config.max_tokens.min(self.config.pages.saturating_mul(self.config.page_size));
        let tokens = prompt.len().saturating_add(max_new);
        if tokens > limit {
            return Err(RequestError::TooLong { tokens, limit });
        }
        let id = self.next_request;
        self.next_request += 1;
        let request = Request {
            tokens: prompt.to_vec(),
            prompt: prompt.len(),
            max_new,
            stop: stop.to_vec(),
            state: State::Waiting,
            may_swap: true,
        };
        self.requests.insert(id, request);
        Ok(id)
    }

    /// Forget a request, whatever it is doing. False if it is not known, or finished.
    pub fn cancel(&mut self, id: RequestId) -> bool {
        let Some(r) = self.requests.remove(&id) else { return false };
        if let State::Running { seq, .. } = r.state {
            self.free(seq);
        }
        true
    }

    // -- steps --------------------------------------------------------------------------------------------------------

    /// The next thing to run. Reserves its pages. Steps may overlap: a request in an open step is left alone.
    #[allow(clippy::should_implement_trait)] // an iterator would borrow the scheduler
    pub fn next(&mut self) -> Action {
        if self.requests.is_empty() {
            return Action::Idle;
        }
        // The last try is for requests that `next_prefill` started and that need no prefill.
        for decode in [!self.decoded_last, self.decoded_last, true] {
            let action = if decode { self.next_decode() } else { self.next_prefill() };
            if let Some(action) = action {
                match action {
                    Action::Run(Work { kind: Kind::Decode, .. }) => self.decoded_last = true,
                    // After a swap-out, whoever needed the pages goes first. Otherwise the request that has just left
                    // would come straight back, for ever.
                    Action::Run(Work { kind: Kind::Prefill | Kind::SwapOut, .. }) => self.decoded_last = false,
                    _ => {}
                }
                return action;
            }
        }
        Action::Wait
    }

    /// The step's work is queued on the device. Returns its fence.
    pub fn submit(&mut self, step: StepId) -> Result<Fence, CoreError> {
        self.core.submit(step)
    }

    /// The step succeeded. `sampled` has the model's next token for each row (ignored where [`Row::sample`] is false),
    /// and `faulted` the rows in which the device found a stale block table entry. Returns the requests that ended.
    pub fn commit(&mut self, step: StepId, sampled: &[Token], faulted: &[usize]) -> Result<Vec<Finished>, CoreError> {
        let (kind, rows) = self.open.get(&step).ok_or(CoreError::UnknownStep(step))?;
        if matches!(kind, Kind::Decode | Kind::Prefill) && sampled.len() != rows.len() {
            return Err(CoreError::InvalidConfig("commit needs one token per row"));
        }
        self.core.commit(step)?;
        let mut finished = Vec::new();
        let Some((kind, rows)) = self.open.remove(&step) else { return Ok(finished) };
        let Config { page_size, chunk, exact, .. } = self.config;
        for (i, row) in rows.into_iter().enumerate() {
            let id = row.request;
            let Some((r, seq)) = release(&mut self.requests, id) else { continue }; // cancelled meanwhile
            if faulted.contains(&i) {
                finished.push(Finished { request: id, output: r.tokens[r.prompt..].to_vec(), failed: true });
                self.cancel(id);
                continue;
            }
            match kind {
                Kind::SwapOut => {
                    r.state = State::Swapped { len: row.start };
                    self.free(seq);
                    self.counters.swapped_out += 1;
                    continue;
                }
                Kind::SwapIn => {
                    self.counters.swapped_in += 1;
                    continue;
                }
                Kind::Decode | Kind::Prefill => {}
            }
            if row.sample {
                r.tokens.push(sampled[i]);
            }
            let done = r.tokens.len() - r.prompt >= r.max_new || row.sample && r.stop.contains(&sampled[i]);
            // With `exact`, only what a prefill chunk computed may stand in for a prefill chunk.
            let len = row.start + row.n;
            let shareable = if exact { len.min(r.prompt / chunk * chunk) } else { len };
            if shareable / page_size > row.start / page_size {
                self.index.publish(&mut self.core, seq, &r.tokens[..shareable]);
            }
            if done {
                finished.push(Finished { request: id, output: r.tokens[r.prompt..].to_vec(), failed: false });
                self.cancel(id);
            }
        }
        Ok(finished)
    }

    /// The step failed. Its requests are as they were before, and a failed swap is not tried again.
    pub fn abort(&mut self, step: StepId) -> Result<(), CoreError> {
        self.core.abort(step)?;
        let Some((kind, rows)) = self.open.remove(&step) else { return Ok(()) };
        for row in rows {
            self.tables[row.slot].clear(); // the changes may never have reached the device
            let Some((r, seq)) = release(&mut self.requests, row.request) else { continue };
            r.may_swap &= matches!(kind, Kind::Decode | Kind::Prefill);
            if kind == Kind::SwapIn {
                r.state = State::Waiting;
                self.free(seq);
                self.counters.recomputed += 1;
            }
        }
        Ok(())
    }

    /// Every fence up to `fence` has passed.
    pub fn retire(&mut self, fence: Fence) -> Result<(), CoreError> {
        self.core.retire(fence)
    }

    // -- choosing -----------------------------------------------------------------------------------------------------

    /// Tokens of the prompt part that prefill still has to compute. The rest is for decode steps, one at a time.
    fn left_to_prefill(&self, r: &Request, len: usize) -> usize {
        if self.config.exact {
            r.prompt.saturating_sub(len)
        } else {
            // One token is cheaper as a row of the next decode step.
            Some(r.tokens.len() - len).filter(|&n| n > 1).unwrap_or(0)
        }
    }

    /// Idle requests that hold pages: id, sequence, slot, committed tokens, tokens left to prefill. Oldest first.
    fn idle(&self) -> Vec<(RequestId, usize, usize)> {
        let idle = self.requests.iter().filter_map(|(&id, r)| match r.state {
            State::Running { seq, busy: false, .. } => {
                let len = self.core.seq_len(seq)?;
                Some((id, len, self.left_to_prefill(r, len)))
            }
            _ => None,
        });
        idle.collect()
    }

    fn next_decode(&mut self) -> Option<Action> {
        loop {
            let ready = self.idle().into_iter().filter(|&(.., prefill)| prefill == 0);
            let batch: Vec<_> = ready.map(|(id, len, _)| (id, len, 1)).collect();
            if batch.is_empty() {
                return None;
            }
            match self.reserve(&batch) {
                Room::Plan(plan) => return Some(self.run(Kind::Decode, &batch, plan)),
                Room::Run(work) => return Some(Action::Run(work)),
                Room::Retry => {}
                // Starting more requests now would take the pages this step is waiting for.
                Room::Wait | Room::Yield => return Some(Action::Wait),
            }
        }
    }

    fn next_prefill(&mut self) -> Option<Action> {
        loop {
            if let Some(&(id, len, left)) = self.idle().iter().find(|&&(.., prefill)| prefill > 0) {
                let chunk = [(id, len, left.min(self.config.chunk - len % self.config.chunk))];
                match self.reserve(&chunk) {
                    Room::Plan(plan) => return Some(self.run(Kind::Prefill, &chunk, plan)),
                    Room::Run(work) => return Some(Action::Run(work)),
                    Room::Retry => continue,
                    Room::Wait | Room::Yield => return None,
                }
            }
            // One prompt at a time, also if its chunk is in an open step.
            let prefilling = self.requests.values().any(|r| match r.state {
                State::Running { seq, busy: true, .. } => {
                    self.core.seq_len(seq).is_some_and(|len| self.left_to_prefill(r, len) > 0)
                }
                _ => false,
            });
            if prefilling {
                return None;
            }
            if let Some(copy) = self.start()? {
                return Some(copy);
            }
        }
    }

    /// Give the next request a slot and its shared prefix. None if it has to wait; otherwise the copy to run, if it was
    /// swapped out.
    fn start(&mut self) -> Option<Option<Action>> {
        let mut running = Vec::new();
        let mut next = None;
        for (&id, r) in &self.requests {
            match r.state {
                State::Running { slot, .. } => running.push(slot),
                _ => next = next.or(Some(id)),
            }
        }
        let id = next?;
        let slot = (0..self.config.slots).find(|s| !running.contains(s))?;
        let r = &self.requests[&id];
        let (state, tokens) = (r.state, r.tokens.len());
        let (seq, shared) = match state {
            State::Swapped { .. } => (self.core.create_seq(), 0),
            _ => self.share_prefix(id),
        };
        // A shared page that is not full is copied before it is written, so it does not count.
        let missing = self.core.pages_needed(tokens + 1) - shared / self.config.page_size;
        let available = self.core.free_pages() + self.core.quarantined_pages() + self.index.evictable(&self.core);
        if !running.is_empty() && missing + self.config.reserve * running.len() > available {
            self.free(seq);
            return None;
        }
        self.tables[slot].clear();
        self.set_state(id, State::Running { seq, slot, busy: false });
        self.counters.shared_tokens += shared as u64;
        let State::Swapped { len } = state else { return Some(None) };
        let copy = [(id, 0, len)];
        loop {
            match self.reserve(&copy) {
                Room::Plan(plan) => return Some(Some(self.run(Kind::SwapIn, &copy, plan))),
                Room::Retry => {}
                other => {
                    self.free(seq);
                    self.set_state(id, state);
                    return match other {
                        Room::Run(work) => Some(Some(Action::Run(work))),
                        _ => None,
                    };
                }
            }
        }
    }

    /// New sequence with the longest prefix of the request that is in the pool, and its length. At least one token is
    /// left to compute.
    fn share_prefix(&mut self, id: RequestId) -> (SeqId, usize) {
        let r = &self.requests[&id];
        let size = self.config.page_size;
        let unit = if self.config.exact { self.config.chunk } else { size };
        let tokens = &r.tokens[..if self.config.exact { r.prompt } else { r.tokens.len() } - 1];
        let mut pages = self.index.lookup(size, tokens);
        pages.truncate(pages.len() * size / unit * unit / size);
        let mut best = pages.len() * size;

        // Pages that are not full are not indexed, but a running request may have one with the same tokens.
        let mut parent = None;
        for q in self.requests.values().filter(|_| !self.config.exact) {
            let State::Running { seq, busy, .. } = q.state else { continue };
            let held = &q.tokens[..self.core.seq_len(seq).unwrap_or(0)];
            let same = held.iter().zip(tokens).take_while(|(a, b)| a == b).count();
            let same = if busy { same / size * size } else { same };
            if same > best {
                (best, parent) = (same, Some(seq));
            }
        }
        let shared = match parent {
            Some(seq) => self.core.fork_prefix(seq, best).ok(),
            None => self.core.adopt(&pages),
        };
        shared.map_or_else(|| (self.core.create_seq(), 0), |seq| (seq, best))
    }

    /// Reserve pages for `(request, committed, new)`, oldest first, or make room for them.
    fn reserve(&mut self, batch: &[(RequestId, usize, usize)]) -> Room {
        let work: Vec<_> = batch.iter().filter_map(|&(id, _, n)| Some((self.running(id)?.0, n))).collect();
        let missing = match self.core.reserve(&work) {
            Ok(plan) => return Room::Plan(plan),
            Err(CoreError::OutOfPages { requested, free, quarantined }) => {
                (requested - free).saturating_sub(quarantined)
            }
            Err(e) => unreachable!("the scheduler reserved out of order: {e}"),
        };
        if missing == 0 || self.open.values().any(|(kind, _)| *kind == Kind::SwapOut) {
            return Room::Wait;
        }
        let evicted = self.index.evict(&mut self.core, missing);
        self.counters.evicted_pages += evicted as u64;
        if evicted > 0 {
            return Room::Retry;
        }
        match self.idle().last() {
            Some(&(newest, len, _)) if newest > batch[0].0 => self.preempt(newest, len),
            // Open steps hold the rest.
            _ if !self.open.is_empty() => Room::Wait,
            // It has the pool to itself, except for cached pages it uses too. One of them can be its tail, and then it
            // would need another page only to copy it.
            _ if self.queue().0 == 1 && self.index.len() > 0 => {
                self.index.clear(&mut self.core);
                Room::Retry
            }
            _ => Room::Yield,
        }
    }

    fn preempt(&mut self, id: RequestId, len: usize) -> Room {
        let Some((seq, _)) = self.running(id) else { return Room::Retry };
        let r = &self.requests[&id];
        let pages = self.core.pages_for(seq).unwrap_or(&[]);
        // Pages that another request also uses will probably still be there.
        let stays = |p: &&PageId| self.core.holders(**p) - usize::from(self.core.is_pinned(**p)) > 1;
        let kept = (pages.iter().take_while(stays).count() * self.config.page_size).min(len);
        let Cost { page_copy, prefill_token, decode_token } = self.config.cost;
        let prefill = if self.config.exact { len.min(r.prompt) } else { len };
        let again = prefill.saturating_sub(kept) as u64 * prefill_token + (len - prefill) as u64 * decode_token;
        let swap = 2 * pages.len() as u64 * page_copy;
        if r.may_swap && swap < again && self.swapped_pages() + pages.len() <= self.config.swap_pages {
            // Reads only, so it needs no pages.
            if let Ok(plan) = self.core.reserve(&[(seq, 0)]) {
                if let Action::Run(work) = self.run(Kind::SwapOut, &[(id, len, 0)], plan) {
                    return Room::Run(work);
                }
            }
        }
        self.free(seq);
        self.set_state(id, State::Waiting);
        self.counters.recomputed += 1;
        Room::Retry
    }

    // -- bookkeeping --------------------------------------------------------------------------------------------------

    /// Turn a plan into work, and mark its requests as busy.
    fn run(&mut self, kind: Kind, batch: &[(RequestId, usize, usize)], plan: StepPlan) -> Action {
        let (mut rows, mut tokens, mut entries) = (Vec::new(), Vec::new(), Vec::new());
        for (&(request, start, n), planned) in batch.iter().zip(&plan.seqs) {
            let Some(r) = self.requests.get_mut(&request) else { continue };
            let State::Running { slot, busy, .. } = &mut r.state else { continue };
            *busy = true;
            let slot = *slot;
            let forward = matches!(kind, Kind::Decode | Kind::Prefill);
            if forward {
                tokens.extend_from_slice(&r.tokens[start..start + n]);
            }
            rows.push(Row { request, slot, start, n, sample: forward && start + n == r.tokens.len() });
            let table = &mut self.tables[slot];
            for (i, &page) in planned.pages.iter().enumerate() {
                let entry = (page, self.core.generation(page));
                if table.get(i) != Some(&entry) {
                    entries.push((slot, i, entry.0, entry.1));
                    if i < table.len() {
                        table[i] = entry;
                    } else {
                        table.push(entry);
                    }
                }
            }
        }
        self.open.insert(plan.step, (kind, rows.clone()));
        Action::Run(Work { kind, rows, tokens, entries, plan })
    }

    fn running(&self, id: RequestId) -> Option<(SeqId, usize)> {
        match self.requests.get(&id)?.state {
            State::Running { seq, slot, .. } => Some((seq, slot)),
            _ => None,
        }
    }

    fn set_state(&mut self, id: RequestId, state: State) {
        if let Some(r) = self.requests.get_mut(&id) {
            r.state = state;
        }
    }

    fn free(&mut self, seq: SeqId) {
        let freed = self.core.free_seq(seq);
        debug_assert!(freed.is_ok(), "{freed:?}");
    }

    // -- queries ------------------------------------------------------------------------------------------------------

    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Host memory in use, in pages. A copy counts from the start of the swap-out to the end of the swap-in.
    pub fn swapped_pages(&self) -> usize {
        let resting = self.requests.values().filter_map(|r| match r.state {
            State::Swapped { len } => Some(len),
            _ => None,
        });
        let moving = self.open.values().filter_map(|(kind, rows)| match kind {
            Kind::SwapOut => Some(rows[0].start),
            Kind::SwapIn => Some(rows[0].n),
            Kind::Decode | Kind::Prefill => None,
        });
        resting.chain(moving).map(|len| self.core.pages_needed(len)).sum()
    }

    pub fn set_cost(&mut self, cost: Cost) {
        self.config.cost = cost;
    }

    pub fn core(&self) -> &Core {
        &self.core
    }

    pub fn counters(&self) -> Counters {
        Counters { hash_collisions: self.index.collisions, ..self.counters }
    }

    /// Requests that hold pages, and all others.
    pub fn queue(&self) -> (usize, usize) {
        let running = self.requests.values().filter(|r| matches!(r.state, State::Running { .. })).count();
        (running, self.requests.len() - running)
    }

    /// Give back every cached prefix that no request uses.
    pub fn drop_cache(&mut self) -> usize {
        self.index.evict(&mut self.core, usize::MAX)
    }

    /// Hooks for the simulator: hash bits that count, and whether to believe a hash without comparing tokens.
    #[doc(hidden)]
    pub fn sabotage_index(&mut self, hash_mask: u64, trust_hash: bool) {
        (self.index.hash_mask, self.index.trust_hash) = (hash_mask, trust_hash);
    }

    /// Verify every rule the scheduler and its parts rely on.
    pub fn check_invariants(&self) -> Result<(), String> {
        self.core.check_invariants()?;
        self.index.check(self.config.page_size)?;
        let mut slots = vec![0; self.config.slots];
        for (id, r) in &self.requests {
            if let State::Running { seq, slot, busy } = r.state {
                slots[slot] += 1;
                let steps = self.open.values().filter(|(_, rows)| rows.iter().any(|row| row.request == *id)).count();
                if steps != usize::from(busy) {
                    return Err(format!("request {id} is in {steps} open steps"));
                }
                if self.core.seq_len(seq).is_none_or(|len| len >= r.tokens.len()) {
                    return Err(format!("request {id} has nothing left to compute"));
                }
            }
        }
        if slots.iter().any(|&n| n > 1) {
            return Err("two requests share a slot".into());
        }
        if slots.iter().sum::<usize>() != self.core.num_sequences() {
            return Err("a sequence without a request".into());
        }
        if self.swapped_pages() > self.config.swap_pages {
            return Err("more in host memory than allowed".into());
        }
        let pinned = (0..self.config.pages as PageId).filter(|&p| self.core.is_pinned(p)).count();
        if pinned != self.index.len() {
            return Err(format!("{pinned} pinned pages for {} prefix entries", self.index.len()));
        }
        Ok(())
    }
}

/// The step of this request has closed. None if the request was cancelled meanwhile.
fn release(requests: &mut BTreeMap<RequestId, Request>, id: RequestId) -> Option<(&mut Request, SeqId)> {
    let r = requests.get_mut(&id)?;
    let State::Running { seq, busy, .. } = &mut r.state else { return None };
    *busy = false;
    let seq = *seq;
    Some((r, seq))
}
