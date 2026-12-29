//! Random call sequences, legal or not, against a reference model.
//!
//! The model is deliberately naive and shares no code or data structure with the core. It has no refcounts: a page is
//! held if some table or open step lists it, which it finds by looking. Results, errors, page ids, reuse order and
//! counts must all match after every call.

use std::collections::BTreeMap;

use _pageforge::{Core, CoreError, Fence, PageId, PlannedSeq, SeqId, StepId, StepPlan};
use proptest::prelude::*;
use proptest_state_machine::{prop_state_machine, ReferenceStateMachine, StateMachineTest};

#[derive(Debug, Clone)]
enum Call {
    Create,
    Fork(SeqId, usize),
    Free(SeqId),
    Pin(SeqId, usize),
    Unpin(PageId),
    Adopt(Vec<PageId>),
    Reserve(Vec<(SeqId, usize)>),
    Submit(StepId),
    Commit(StepId),
    Abort(StepId),
    Retire(Fence),
}

/// What a call returned.
#[derive(Debug, Clone, PartialEq)]
enum Reply {
    Start,
    Seq(SeqId),
    Pages(Vec<PageId>),
    Plan(StepPlan),
    Fence(Fence),
    Was(bool),
    Adopted(Option<SeqId>),
    Done,
    Error(CoreError),
}

#[derive(Debug, Clone)]
struct SeqModel {
    len: usize,
    pages: Vec<PageId>,
    freed: bool,
    fence: Fence,
}

#[derive(Debug, Clone)]
struct StepModel {
    /// Sequence, new tokens, new pages.
    work: Vec<(SeqId, usize, Vec<PageId>)>,
    /// Shared tails that the first new page of a sequence takes the place of.
    replaced: BTreeMap<SeqId, PageId>,
    fence: Option<Fence>,
}

#[derive(Debug, Clone)]
struct Model {
    n_pages: usize,
    page_size: usize,
    free: Vec<PageId>,
    waiting: Vec<(Fence, PageId)>,
    last_use: BTreeMap<PageId, Fence>,
    handed_out: BTreeMap<PageId, u32>,
    pins: Vec<PageId>,
    seqs: BTreeMap<SeqId, SeqModel>,
    steps: BTreeMap<StepId, StepModel>,
    created: u64,
    reserved: u64,
    issued: Fence,
    passed: Fence,
    reply: Reply,
}

impl Model {
    fn new(n_pages: usize, page_size: usize) -> Self {
        Self {
            n_pages,
            page_size,
            free: (0..n_pages as PageId).collect(),
            waiting: Vec::new(),
            last_use: BTreeMap::new(),
            handed_out: BTreeMap::new(),
            pins: Vec::new(),
            seqs: BTreeMap::new(),
            steps: BTreeMap::new(),
            created: 0,
            reserved: 0,
            issued: 0,
            passed: 0,
            reply: Reply::Start,
        }
    }

    fn live(&self, seq: SeqId) -> Result<&SeqModel, CoreError> {
        self.seqs.get(&seq).filter(|s| !s.freed).ok_or(CoreError::UnknownSequence(seq))
    }

    fn busy(&self, seq: SeqId) -> bool {
        self.steps.values().any(|t| t.work.iter().any(|(s, ..)| *s == seq))
    }

    fn holders(&self, page: PageId) -> usize {
        self.seqs.values().filter(|s| s.pages.contains(&page)).count()
            + self.steps.values().flat_map(|t| &t.work).filter(|(.., pages)| pages.contains(&page)).count()
            + self.pins.iter().filter(|&&p| p == page).count()
    }

    /// Somebody used these pages under `fence`, and says so because they are about to be shared or let go of.
    fn used(&mut self, pages: &[PageId], fence: Fence) {
        for &p in pages {
            let last = self.last_use.entry(p).or_default();
            *last = fence.max(*last);
        }
    }

    fn last_use(&self, page: PageId) -> Fence {
        self.last_use.get(&page).copied().unwrap_or(0)
    }

    /// The pages have just been taken off a table or a step that used them under `fence`.
    fn let_go(&mut self, pages: &[PageId], fence: Fence) {
        self.used(pages, fence);
        for &p in pages {
            let last = self.last_use(p);
            if self.holders(p) > 0 {
                continue;
            }
            if last <= self.passed {
                self.free.push(p);
            } else {
                self.waiting.push((last, p));
            }
        }
    }

    fn drop_if_freed(&mut self, seq: SeqId) {
        if self.seqs.get(&seq).is_some_and(|s| s.freed) && !self.busy(seq) {
            let s = self.seqs.remove(&seq).unwrap();
            self.let_go(&s.pages, s.fence);
        }
    }

    fn add(&mut self, len: usize, pages: Vec<PageId>, fence: Fence) -> SeqId {
        self.created += 1;
        self.seqs.insert(self.created - 1, SeqModel { len, pages, freed: false, fence });
        self.created - 1
    }

    fn close(&mut self, step: StepId, commit: bool) {
        let t = self.steps.remove(&step).unwrap();
        for (seq, n_new, pages) in t.work {
            let old = t.replaced.get(&seq).copied();
            if commit {
                let s = self.seqs.get_mut(&seq).unwrap();
                s.len += n_new;
                s.pages.retain(|&p| Some(p) != old);
                s.pages.extend(pages);
                self.let_go(&Vec::from_iter(old), t.fence.unwrap());
            } else {
                self.let_go(&pages, t.fence.unwrap_or(0));
            }
            self.drop_if_freed(seq);
        }
    }

    fn call(&mut self, call: &Call) -> Result<Reply, CoreError> {
        Ok(match call {
            Call::Create => Reply::Seq(self.add(0, Vec::new(), 0)),
            Call::Fork(parent, tokens) => {
                let s = self.live(*parent)?;
                if *tokens > s.len {
                    return Err(CoreError::InvalidPrefix { tokens: *tokens, committed: s.len });
                }
                if self.busy(*parent) && tokens % self.page_size != 0 {
                    return Err(CoreError::SequenceBusy(*parent));
                }
                let fence = s.fence;
                let covering = s.pages.iter().zip((0..*tokens).step_by(self.page_size));
                let pages: Vec<PageId> = covering.map(|(&p, _)| p).collect();
                self.used(&pages, fence);
                Reply::Seq(self.add(*tokens, pages, fence))
            }
            Call::Pin(seq, index) => {
                let s = self.live(*seq)?;
                let tokens = (index + 1) * self.page_size;
                if tokens > s.len {
                    return Err(CoreError::InvalidPrefix { tokens, committed: s.len });
                }
                let (page, fence) = (s.pages[*index], s.fence);
                let new = !self.pins.contains(&page);
                if new {
                    self.pins.push(page);
                    self.used(&[page], fence);
                }
                Reply::Was(new)
            }
            Call::Unpin(page) => {
                let pinned = self.pins.contains(page);
                if pinned {
                    self.pins.retain(|p| p != page);
                    self.let_go(&[*page], 0);
                }
                Reply::Was(pinned)
            }
            Call::Adopt(pages) => Reply::Adopted(pages.iter().all(|p| self.pins.contains(p)).then(|| {
                let fence = pages.iter().map(|&p| self.last_use(p)).max().unwrap_or(0);
                self.used(pages, fence);
                self.add(pages.len() * self.page_size, pages.clone(), fence)
            })),
            Call::Free(seq) => {
                let pages = self.live(*seq)?.pages.clone();
                self.seqs.get_mut(seq).unwrap().freed = true;
                self.drop_if_freed(*seq);
                Reply::Pages(pages)
            }
            Call::Reserve(work) => {
                let mut wanted: Vec<u128> = Vec::new();
                let mut replaced = BTreeMap::new();
                for (i, &(seq, n_new)) in work.iter().enumerate() {
                    let s = self.live(seq)?;
                    if self.busy(seq) || work[..i].iter().any(|(other, _)| *other == seq) {
                        return Err(CoreError::SequenceBusy(seq));
                    }
                    let mut capacity = (s.pages.len() * self.page_size) as u128;
                    let tokens = (s.len as u128 + n_new as u128).min(usize::MAX as u128);
                    let missing = tokens.saturating_sub(capacity);
                    let room = capacity > s.len as u128;
                    capacity = self.page_size as u128;
                    let shared = room && n_new > 0 && self.holders(s.pages[s.pages.len() - 1]) > 1;
                    if shared {
                        replaced.insert(seq, s.pages[s.pages.len() - 1]);
                    }
                    wanted.push(missing / capacity + u128::from(missing % capacity != 0) + u128::from(shared));
                }
                let requested = wanted.iter().sum::<u128>().min(usize::MAX as u128) as usize;
                if requested > self.free.len() {
                    let (free, quarantined) = (self.free.len(), self.waiting.len());
                    return Err(CoreError::OutOfPages { requested, free, quarantined });
                }
                let step = self.reserved;
                self.reserved += 1;
                let (mut plan, mut reservations) =
                    (StepPlan { step, seqs: Vec::new(), copies: Vec::new() }, Vec::new());
                for (&(seq, n_new), n) in work.iter().zip(wanted) {
                    let new: Vec<PageId> = (0..n).map(|_| self.free.remove(0)).collect();
                    for p in &new {
                        *self.handed_out.entry(*p).or_default() += 1;
                    }
                    let s = &self.seqs[&seq];
                    let old = replaced.get(&seq);
                    plan.copies.extend(old.map(|&p| (p, new[0])));
                    let kept: Vec<PageId> = s.pages.iter().copied().filter(|p| Some(p) != old).collect();
                    let after = kept.last().map_or(0, |&p| self.last_use(p)).max(s.fence);
                    let pages = kept.iter().chain(&new).copied().collect();
                    plan.seqs.push(PlannedSeq { seq, past_len: s.len, n_new, pages, after });
                    reservations.push((seq, n_new, new));
                }
                self.steps.insert(step, StepModel { work: reservations, replaced, fence: None });
                Reply::Plan(plan)
            }
            Call::Submit(step) => {
                let t = self.steps.get_mut(step).ok_or(CoreError::UnknownStep(*step))?;
                if t.fence.is_some() {
                    return Err(CoreError::AlreadySubmitted(*step));
                }
                self.issued += 1;
                t.fence = Some(self.issued);
                for (seq, ..) in &t.work {
                    self.seqs.get_mut(seq).unwrap().fence = self.issued;
                }
                Reply::Fence(self.issued)
            }
            Call::Commit(step) => {
                let t = self.steps.get(step).ok_or(CoreError::UnknownStep(*step))?;
                if t.fence.is_none() {
                    return Err(CoreError::NotSubmitted(*step));
                }
                self.close(*step, true);
                Reply::Done
            }
            Call::Abort(step) => {
                if !self.steps.contains_key(step) {
                    return Err(CoreError::UnknownStep(*step));
                }
                self.close(*step, false);
                Reply::Done
            }
            Call::Retire(fence) => {
                if *fence > self.issued {
                    return Err(CoreError::UnknownFence(*fence));
                }
                self.passed = self.passed.max(*fence);
                self.waiting.sort_unstable();
                let still = self.waiting.partition_point(|(f, _)| *f <= self.passed);
                self.free.extend(self.waiting.drain(..still).map(|(_, p)| p));
                Reply::Done
            }
        })
    }
}

/// Mostly an id that means something now, sometimes any id up to one that was never issued.
fn id(live: Vec<u64>, issued: u64) -> BoxedStrategy<u64> {
    if live.is_empty() {
        return (0..=issued).boxed();
    }
    prop_oneof![8 => prop::sample::select(live), 1 => 0..=issued].boxed()
}

impl ReferenceStateMachine for Model {
    type State = Self;
    type Transition = Call;

    fn init_state() -> BoxedStrategy<Self> {
        (1usize..12, 1usize..5).prop_map(|(pages, page_size)| Self::new(pages, page_size)).boxed()
    }

    fn transitions(state: &Self) -> BoxedStrategy<Call> {
        let seq = || id(state.seqs.iter().filter(|(_, s)| !s.freed).map(|(&i, _)| i).collect(), state.created);
        let step = || id(state.steps.keys().copied().collect(), state.reserved);
        let n_new = prop_oneof![40 => 0usize..10, 1 => (usize::MAX - 9)..=usize::MAX];
        prop_oneof![
            2 => Just(Call::Create),
            2 => (seq(), 0usize..6, 0usize..2).prop_map({
                let page_size = state.page_size;
                move |(s, pages, extra)| Call::Fork(s, pages * page_size + extra)
            }),
            2 => seq().prop_map(Call::Free),
            2 => (seq(), 0usize..4).prop_map(|(s, index)| Call::Pin(s, index)),
            1 => (0..state.n_pages as PageId).prop_map(Call::Unpin),
            1 => match state.pins.len() {
                0 => Just(Call::Adopt(vec![0])).boxed(),
                n => prop::sample::subsequence(state.pins.clone(), 0..=n).prop_map(Call::Adopt).boxed(),
            },
            6 => prop::collection::vec((seq(), n_new), 0..4).prop_map(Call::Reserve),
            5 => step().prop_map(Call::Submit),
            5 => step().prop_map(Call::Commit),
            2 => step().prop_map(Call::Abort),
            3 => (0..=state.issued + 1).prop_map(Call::Retire),
        ]
        .boxed()
    }

    fn apply(mut state: Self, call: &Call) -> Self {
        state.reply = state.call(call).unwrap_or_else(Reply::Error);
        state
    }
}

struct Real;

impl StateMachineTest for Real {
    type SystemUnderTest = Core;
    type Reference = Model;

    fn init_test(model: &Model) -> Core {
        Core::new(model.n_pages, model.page_size).unwrap()
    }

    fn apply(mut core: Core, model: &Model, call: Call) -> Core {
        let reply = match call {
            Call::Create => Ok(Reply::Seq(core.create_seq())),
            Call::Fork(seq, tokens) => core.fork_prefix(seq, tokens).map(Reply::Seq),
            Call::Free(seq) => core.free_seq(seq).map(Reply::Pages),
            Call::Pin(seq, index) => core.pin(seq, index).map(Reply::Was),
            Call::Unpin(page) => Ok(Reply::Was(core.unpin(page))),
            Call::Adopt(pages) => Ok(Reply::Adopted(core.adopt(&pages))),
            Call::Reserve(work) => core.reserve(&work).map(Reply::Plan),
            Call::Submit(step) => core.submit(step).map(Reply::Fence),
            Call::Commit(step) => core.commit(step).map(|()| Reply::Done),
            Call::Abort(step) => core.abort(step).map(|()| Reply::Done),
            Call::Retire(fence) => core.retire(fence).map(|()| Reply::Done),
        };
        assert_eq!(reply.unwrap_or_else(Reply::Error), model.reply);
        core
    }

    fn check_invariants(core: &Core, model: &Model) {
        core.check_invariants().unwrap();
        assert_eq!((core.free_pages(), core.quarantined_pages()), (model.free.len(), model.waiting.len()));
        assert_eq!(core.used_pages(), model.n_pages - model.free.len() - model.waiting.len());
        assert_eq!(core.issued_fence(), model.issued);
        for page in 0..model.n_pages as PageId {
            assert_eq!(core.holders(page), model.holders(page));
            assert_eq!(core.generation(page), model.handed_out.get(&page).copied().unwrap_or(0));
        }
        assert_eq!(core.num_sequences(), model.seqs.values().filter(|s| !s.freed).count());
        for seq in 0..=model.created {
            let want = model.live(seq).ok();
            assert_eq!(core.seq_len(seq), want.map(|s| s.len));
            assert_eq!(core.pages_for(seq), want.map(|s| s.pages.as_slice()));
        }
    }
}

prop_state_machine! {
    #![proptest_config(ProptestConfig { cases: 512, ..ProptestConfig::default() })]

    #[test]
    fn the_core_matches_the_model(sequential 1..80 => Real);
}
