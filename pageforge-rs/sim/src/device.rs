//! The Sim backend: a device whose memory records who wrote what.
//!
//! Like CUDA, it has several streams. Work on one stream runs in order; streams run in any relative order, except where
//! one waits for another's fence. Every read checks the provenance of each slot it touches, at the moment it runs, so a
//! page that is reused too early, a stale block table or a half-written step is an error and not a wrong number.

use std::cell::RefCell;
use std::collections::{BTreeSet, VecDeque};
use std::rc::Rc;

use _pageforge::{Fence, PageId, StepId};

/// Block table of one sequence: pages, each with the generation the table was made for.
pub type Table = Rc<[(PageId, u32)]>;

use crate::rng::Rng;

/// Which write produced the KV of one token. The same for all layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Origin {
    pub request: u32,
    pub step: StepId,
    /// Hash of all tokens up to and including this one, because KV depends on all of them.
    pub context: u64,
}

/// Provenance of one slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tag {
    pub origin: Origin,
    pub position: usize,
    pub layer: usize,
}

/// Host memory of one swapped-out sequence, by layer and position.
pub type HostCopy = Rc<RefCell<Vec<Vec<Option<Tag>>>>>;

/// What a step does to one sequence in one layer.
#[derive(Debug, Clone)]
pub enum Op {
    /// Attention over positions `0..expect.len()`.
    Read {
        expect: Rc<[Origin]>,
    },
    /// New tokens at `start..start + origins.len()`.
    Write {
        start: usize,
        origins: Rc<[Origin]>,
    },
    CopyOut {
        len: usize,
        to: HostCopy,
    },
    CopyIn {
        len: usize,
        from: HostCopy,
    },
    /// Copy a whole page, whatever is in it: the first page of the table to the second.
    CopyPage,
}

#[derive(Debug, Clone)]
pub enum Item {
    Run {
        layer: usize,
        table: Table,
        op: Op,
    },
    /// These pages have a new generation.
    Tags(Table),
    /// Hold the stream until every fence up to this one has passed.
    Wait(Fence),
    Signal(Fence),
}

pub struct Device {
    page_size: usize,
    pages: usize,
    /// By layer, then page, then slot.
    memory: Vec<Option<Tag>>,
    generations: Vec<u32>,
    streams: Vec<VecDeque<Item>>,
    /// Signalled fences above `passed`.
    signalled: BTreeSet<Fence>,
    /// Every fence up to this one has been signalled.
    passed: Fence,
    pub slots_checked: u64,
}

impl Device {
    pub fn new(layers: usize, pages: usize, page_size: usize, streams: usize) -> Self {
        Self {
            page_size,
            pages,
            memory: vec![None; layers * pages * page_size],
            generations: vec![0; pages],
            streams: vec![VecDeque::new(); streams],
            signalled: BTreeSet::new(),
            passed: 0,
            slots_checked: 0,
        }
    }

    pub fn passed(&self) -> Fence {
        self.passed
    }

    pub fn streams(&self) -> usize {
        self.streams.len()
    }

    pub fn enqueue(&mut self, stream: usize, item: Item) {
        self.streams[stream].push_back(item);
    }

    /// Run one item on a random stream that can make progress. False if the device is idle.
    pub fn advance(&mut self, rng: &mut Rng) -> Result<bool, String> {
        let ready = |s: &VecDeque<Item>| match s.front() {
            None => false,
            Some(Item::Wait(f)) => *f <= self.passed,
            Some(_) => true,
        };
        let n = self.streams.iter().filter(|s| ready(s)).count();
        if n == 0 {
            // A wait always names a fence that is already queued, so some stream can move unless all are empty.
            return if self.streams.iter().all(VecDeque::is_empty) {
                Ok(false)
            } else {
                Err("device deadlock: every stream waits for a fence that was never queued".into())
            };
        }
        let pick = rng.below(n);
        let Some(i) = (0..self.streams.len()).filter(|&i| ready(&self.streams[i])).nth(pick) else { return Ok(false) };
        match self.streams[i].pop_front() {
            Some(Item::Run { layer, table, op }) => self.run(layer, &table, &op)?,
            Some(Item::Tags(pages)) => {
                for &(page, generation) in pages.iter() {
                    self.generations[page as usize] = generation;
                }
            }
            Some(Item::Signal(f)) => {
                self.signalled.insert(f);
                while self.signalled.remove(&(self.passed + 1)) {
                    self.passed += 1;
                }
            }
            Some(Item::Wait(_)) | None => {}
        }
        Ok(true)
    }

    fn slot(&self, layer: usize, table: &[(PageId, u32)], position: usize) -> Result<usize, String> {
        let entry = table.get(position / self.page_size);
        let &(page, generation) = entry.ok_or_else(|| format!("stale table: position {position} has no page"))?;
        if self.generations[page as usize] != generation {
            return Err(format!("stale table: page {page} no longer has generation {generation}"));
        }
        Ok((layer * self.pages + page as usize) * self.page_size + position % self.page_size)
    }

    fn run(&mut self, layer: usize, table: &[(PageId, u32)], op: &Op) -> Result<(), String> {
        match op {
            Op::Read { expect } => {
                for (position, &origin) in expect.iter().enumerate() {
                    let found = self.memory[self.slot(layer, table, position)?];
                    let want = Tag { origin, position, layer };
                    if found != Some(want) {
                        let page = table[position / self.page_size].0;
                        return Err(format!("wrong read on page {page}: expected {want:?}, found {found:?}"));
                    }
                }
                self.slots_checked += expect.len() as u64;
            }
            Op::Write { start, origins } => {
                for (i, &origin) in origins.iter().enumerate() {
                    let slot = self.slot(layer, table, start + i)?;
                    self.memory[slot] = Some(Tag { origin, position: start + i, layer });
                }
            }
            Op::CopyOut { len, to } => {
                let copy: Result<Vec<_>, String> =
                    (0..*len).map(|p| self.slot(layer, table, p).map(|s| self.memory[s])).collect();
                to.borrow_mut()[layer] = copy?;
            }
            Op::CopyIn { len, from } => {
                for p in 0..*len {
                    let slot = self.slot(layer, table, p)?;
                    self.memory[slot] = from.borrow()[layer].get(p).copied().flatten();
                }
            }
            Op::CopyPage => {
                for offset in 0..self.page_size {
                    let (from, to) =
                        (self.slot(layer, table, offset)?, self.slot(layer, table, self.page_size + offset)?);
                    self.memory[to] = self.memory[from];
                }
            }
        }
        Ok(())
    }
}
