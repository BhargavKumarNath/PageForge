//! Fixed pool of pages: refcounts, a FIFO free list, and quarantine behind fences.
//!
//! Every page is in exactly one place:
//! * **free**: refcount 0, and the GPU is done with it;
//! * **held**: refcount above 0;
//! * **quarantined**: refcount 0, but a fence that may still read or write it has not passed.
//!
//! The pool trusts its caller to release only what it holds; `Core` is the only caller, and nothing outside the crate
//! can name a page to free. `proofs` shows with Kani that no operation breaks the rules above in a three-page pool.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

use crate::core::{CoreError, Fence, PageId};

#[derive(Debug, Clone)]
pub(crate) struct PagePool {
    /// FIFO, so reuse order is deterministic and writes spread over the pool.
    free: VecDeque<PageId>,
    refs: Vec<u32>,
    /// How often each page has been handed out. A block table entry that carries an older number is stale.
    gens: Vec<u32>,
    /// Latest fence that may touch each page, as far as its holders have reported it: they do so when they share it or
    /// let go of it.
    last_use: Vec<Fence>,
    quarantine: BinaryHeap<Reverse<(Fence, PageId)>>,
    /// Every fence up to and including this one has passed.
    completed: Fence,
}

// Work counter for the complexity test. Counting pages visited keeps the test exact on any machine, where a timing
// threshold would not be.
#[cfg(test)]
thread_local!(pub(crate) static PAGE_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) });

impl PagePool {
    pub fn new(total: usize) -> Result<Self, CoreError> {
        if total == 0 {
            return Err(CoreError::InvalidConfig("n_pages must be > 0"));
        }
        let Ok(end) = PageId::try_from(total) else {
            return Err(CoreError::InvalidConfig("n_pages exceeds u32 range"));
        };
        Ok(Self {
            free: (0..end).collect(),
            refs: vec![0; total],
            gens: vec![0; total],
            last_use: vec![0; total],
            quarantine: BinaryHeap::new(),
            completed: 0,
        })
    }

    pub fn total(&self) -> usize {
        self.refs.len()
    }

    pub fn free_count(&self) -> usize {
        self.free.len()
    }

    pub fn quarantined_count(&self) -> usize {
        self.quarantine.len()
    }

    pub fn refs(&self, page: PageId) -> u32 {
        self.refs[page as usize]
    }

    pub fn generation(&self, page: PageId) -> u32 {
        self.gens[page as usize]
    }

    pub fn last_use(&self, page: PageId) -> Fence {
        self.last_use[page as usize]
    }

    /// Take `n` pages with refcount 1. All-or-nothing: on error nothing changes.
    pub fn alloc(&mut self, n: usize) -> Result<Vec<PageId>, CoreError> {
        if n > self.free.len() {
            return Err(CoreError::OutOfPages {
                requested: n,
                free: self.free.len(),
                quarantined: self.quarantine.len(),
            });
        }
        let pages: Vec<PageId> = self.free.drain(..n).collect();
        for &p in &pages {
            self.refs[p as usize] = 1;
            self.gens[p as usize] = self.gens[p as usize].wrapping_add(1);
        }
        Ok(pages)
    }

    /// Add one reference to each held page. `fence` is the last one under which the sharing holder used them.
    pub fn share(&mut self, pages: &[PageId], fence: Fence) {
        for &p in pages {
            let i = p as usize;
            assert!(self.refs[i] > 0, "page {p} shared while not held");
            self.refs[i] += 1;
            self.last_use[i] = self.last_use[i].max(fence);
        }
    }

    /// Drop one reference to each page. `fence` is the last one under which this holder used them. A page whose
    /// refcount reaches 0 is free once the last fence of *all* its former holders has passed. O(log pages) each.
    pub fn release(&mut self, pages: &[PageId], fence: Fence) {
        for &p in pages {
            #[cfg(test)]
            PAGE_VISITS.with(|n| n.set(n.get() + 1));
            let i = p as usize;
            assert!(self.refs[i] > 0, "page {p} released while not held");
            self.refs[i] -= 1;
            self.last_use[i] = self.last_use[i].max(fence);
            if self.refs[i] == 0 {
                if self.last_use[i] <= self.completed {
                    self.free.push_back(p);
                } else {
                    self.quarantine.push(Reverse((self.last_use[i], p)));
                }
            }
        }
    }

    /// All fences up to `fence` have passed. Pages waiting on them become free, in (fence, page) order.
    pub fn retire(&mut self, fence: Fence) {
        self.completed = self.completed.max(fence);
        while let Some(&Reverse((f, p))) = self.quarantine.peek() {
            if f > self.completed {
                break;
            }
            self.quarantine.pop();
            self.free.push_back(p);
        }
    }

    /// Check the module rules, and that refcounts equal `expected`, the references the caller knows of.
    pub fn check(&self, expected: &[u32]) -> Result<(), String> {
        let mut places = vec![0u32; self.total()];
        for &p in &self.free {
            places[p as usize] += 1;
            if self.last_use[p as usize] > self.completed {
                return Err(format!("page {p} is free but its last fence has not passed"));
            }
        }
        for &Reverse((f, p)) in &self.quarantine {
            places[p as usize] += 1;
            if f != self.last_use[p as usize] || f <= self.completed {
                return Err(format!("page {p} is quarantined behind the wrong fence {f}"));
            }
        }
        for (p, (&refs, &want)) in self.refs.iter().zip(expected).enumerate() {
            if refs != want {
                return Err(format!("page {p} has refcount {refs}, but {want} holders"));
            }
            if places[p] != u32::from(refs == 0) {
                return Err(format!("page {p} with refcount {refs} is listed {} times", places[p]));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_page_waits_for_the_last_fence_of_all_its_holders() {
        let mut pool = PagePool::new(2).unwrap();
        let pages = pool.alloc(1).unwrap();
        pool.share(&pages, 0);
        pool.release(&pages, 7); // the later fence is released first
        assert_eq!((pool.free_count(), pool.quarantined_count()), (1, 0));
        pool.release(&pages, 3);
        assert_eq!((pool.free_count(), pool.quarantined_count()), (1, 1));
        pool.retire(6);
        assert_eq!((pool.free_count(), pool.quarantined_count()), (1, 1));
        pool.retire(7);
        assert_eq!((pool.free_count(), pool.quarantined_count()), (2, 0));
        pool.check(&[0, 0]).unwrap();
    }

    #[test]
    fn every_use_of_a_page_has_its_own_generation() {
        let mut pool = PagePool::new(1).unwrap();
        for generation in 1..=3 {
            let pages = pool.alloc(1).unwrap();
            pool.share(&pages, 0);
            pool.release(&pages, 0);
            assert_eq!((pool.generation(0), pool.refs(0)), (generation, 1));
            pool.release(&pages, 0);
            assert_eq!(pool.generation(0), generation);
        }
    }

    #[test]
    fn sharing_reports_the_fence_of_the_sharer() {
        let mut pool = PagePool::new(1).unwrap();
        let pages = pool.alloc(1).unwrap();
        pool.share(&pages, 4);
        pool.share(&pages, 2);
        assert_eq!(pool.last_use(0), 4);
    }

    #[test]
    fn retiring_an_older_fence_does_not_go_back() {
        let mut pool = PagePool::new(1).unwrap();
        pool.retire(5);
        pool.retire(2);
        let pages = pool.alloc(1).unwrap();
        pool.release(&pages, 5);
        assert_eq!(pool.free_count(), 1);
    }

    #[test]
    fn pool_size_limits() {
        assert!(PagePool::new(0).is_err());
        assert!(PagePool::new(PageId::MAX as usize + 1).is_err());
        assert_eq!(PagePool::new(3).unwrap().total(), 3);
    }

    #[test]
    #[should_panic(expected = "released while not held")]
    fn releasing_a_free_page_panics() {
        PagePool::new(1).unwrap().release(&[0], 0);
    }

    #[test]
    #[should_panic(expected = "shared while not held")]
    fn sharing_a_free_page_panics() {
        PagePool::new(1).unwrap().share(&[0], 0);
    }

    /// `check` guards every other test, so each of its complaints is provoked once.
    #[test]
    fn check_catches_each_kind_of_corruption() {
        type Corrupt = fn(&mut PagePool);
        let cases: [(&str, Corrupt); 7] = [
            ("holders", |p| p.refs[0] = 2),
            ("listed 0 times", |p| p.free.clear()),
            ("listed 2 times", |p| p.free.push_back(2)),
            ("listed 1 times", |p| p.free.push_back(0)),
            ("last fence has not passed", |p| p.last_use[2] = 9),
            ("wrong fence", |p| p.last_use[1] = 6),
            ("wrong fence", |p| p.completed = 5),
        ];
        for (complaint, corrupt) in cases {
            // Page 0 held, page 1 quarantined behind fence 5, page 2 free.
            let mut pool = PagePool::new(3).unwrap();
            let pages = pool.alloc(2).unwrap();
            pool.release(&pages[1..], 5);
            pool.check(&[1, 0, 0]).unwrap();
            corrupt(&mut pool);
            let error = pool.check(&[1, 0, 0]).unwrap_err();
            assert!(error.contains(complaint), "{error}");
        }
    }
}

#[cfg(kani)]
mod proofs;
