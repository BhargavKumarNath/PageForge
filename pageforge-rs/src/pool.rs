//! Fixed pool of pages: refcounts, a FIFO free list, and quarantine behind fences.
//!
//! Every page is in exactly one place:
//! * **free**: refcount 0, and the GPU is done with it;
//! * **held**: refcount above 0;
//! * **quarantined**: refcount 0, but a fence that may still read or write it has not passed.
//!
//! The pool trusts its caller to release only what it holds; `Core` is the only caller, and nothing outside the crate
//! can name a page to free. The `proofs` module proves the rules above for every state of a three-page pool.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

use crate::core::{CoreError, Fence, PageId};

#[derive(Debug, Clone)]
pub(crate) struct PagePool {
    /// FIFO, so reuse order is deterministic and writes spread over the pool.
    free: VecDeque<PageId>,
    refs: Vec<u32>,
    /// Latest fence that may touch each page.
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
        }
        Ok(pages)
    }

    /// Add one reference to each held page.
    pub fn share(&mut self, pages: &[PageId]) {
        for &p in pages {
            let refs = &mut self.refs[p as usize];
            assert!(*refs > 0, "page {p} shared while not held");
            *refs += 1;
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
        pool.share(&pages);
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
        PagePool::new(1).unwrap().share(&[0]);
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

/// Inductive proofs, run with `cargo kani`: from *any* valid pool of three pages, one operation gives a valid pool and does what it says. With
/// `new_pool_is_valid` this covers call sequences of any length. Refcounts and fences are symbolic. Which pages are free,
/// held or quarantined is enumerated, one proof each, because symbolic collection lengths make CBMC run out of memory.
/// Not covered: free lists out of page order (reuse order is checked against a model in tests/state_machine.rs).
#[cfg(kani)]
mod proofs {
    use super::*;

    const N: usize = 3;

    #[derive(Clone, Copy, PartialEq)]
    enum Place {
        Free,
        Held,
        Quarantined,
    }
    use Place::*;

    /// Any valid pool with the pages in these places.
    fn any_pool(places: [Place; N]) -> PagePool {
        let completed: Fence = kani::any();
        let mut pool = PagePool {
            free: VecDeque::with_capacity(N),
            refs: vec![0; N],
            last_use: vec![0; N],
            quarantine: BinaryHeap::with_capacity(N),
            completed,
        };
        for i in 0..N {
            pool.last_use[i] = kani::any();
            match places[i] {
                Free => {
                    kani::assume(pool.last_use[i] <= completed);
                    pool.free.push_back(i as PageId);
                }
                Held => {
                    pool.refs[i] = kani::any();
                    kani::assume(pool.refs[i] > 0 && pool.refs[i] < u32::MAX);
                }
                Quarantined => {
                    kani::assume(pool.last_use[i] > completed);
                    pool.quarantine.push(Reverse((pool.last_use[i], i as PageId)));
                }
            }
        }
        pool
    }

    /// The module rules, without the string formatting of `check`.
    fn valid(pool: &PagePool) -> bool {
        let mut places = [0u32; N];
        for &p in &pool.free {
            if pool.last_use[p as usize] > pool.completed {
                return false;
            }
            places[p as usize] += 1;
        }
        for &Reverse((f, p)) in pool.quarantine.iter() {
            if f != pool.last_use[p as usize] || f <= pool.completed {
                return false;
            }
            places[p as usize] += 1;
        }
        (0..N).all(|i| places[i] == u32::from(pool.refs[i] == 0))
    }

    // Elementwise, because comparing the vectors is a byte-wise memcmp, which would need a larger unwind bound.
    fn same_refs(a: &PagePool, b: &PagePool) -> bool {
        (0..N).all(|i| a.refs[i] == b.refs[i])
    }

    #[kani::proof]
    #[kani::unwind(5)]
    fn new_pool_is_valid() {
        let pool = PagePool::new(N).unwrap();
        assert!(valid(&pool) && pool.free_count() == N);
    }

    /// All-or-nothing, and never a page that is in use or still behind a fence.
    fn alloc(places: [Place; N]) {
        let before = any_pool(places);
        let free = before.free_count();
        for n in 0..=N {
            let mut pool = before.clone();
            match pool.alloc(n) {
                Ok(pages) => {
                    assert!(n <= free && pages.len() == n && pool.free_count() == free - n);
                    for &p in &pages {
                        assert!(places[p as usize] == Free && pool.refs[p as usize] == 1);
                    }
                }
                Err(_) => assert!(n > free && same_refs(&pool, &before) && pool.free_count() == free),
            }
            assert!(pool.quarantined_count() == before.quarantined_count() && valid(&pool));
        }
    }

    /// A page outlives each holder but the last, and is free only once the fences of all of them have passed.
    fn share_and_release(places: [Place; N]) {
        let before = any_pool(places);
        for p in (0..N).filter(|&p| places[p] == Held) {
            let mut pool = before.clone();
            let page = [p as PageId];
            pool.share(&page);
            assert!(pool.refs[p] == before.refs[p] + 1 && valid(&pool));

            let mut pool = before.clone();
            let fence: Fence = kani::any();
            let last = before.last_use[p].max(fence);
            pool.release(&page, fence);
            assert!(pool.refs[p] == before.refs[p] - 1 && pool.last_use[p] == last);
            let freed = pool.free_count() == before.free_count() + 1;
            assert!(freed == (before.refs[p] == 1 && last <= pool.completed) && valid(&pool));
        }
    }

    /// Exactly the pages whose fence passed become free. An older fence changes nothing.
    fn retire(places: [Place; N]) {
        let before = any_pool(places);
        let mut pool = before.clone();
        let fence: Fence = kani::any();
        pool.retire(fence);
        assert!(pool.completed == before.completed.max(fence) && same_refs(&pool, &before));
        let due = (0..N).filter(|&i| places[i] == Quarantined && before.last_use[i] <= fence).count();
        assert!(pool.free_count() == before.free_count() + due && valid(&pool));
    }

    macro_rules! prove_for {
        ($($name:ident: $a:ident $b:ident $c:ident;)*) => {$(
            mod $name {
                use super::*;

                #[kani::proof]
                #[kani::unwind(5)]
                fn alloc() {
                    super::alloc([$a, $b, $c]);
                }

                #[kani::proof]
                #[kani::unwind(5)]
                fn share_and_release() {
                    super::share_and_release([$a, $b, $c]);
                }

                #[kani::proof]
                #[kani::unwind(5)]
                fn retire() {
                    super::retire([$a, $b, $c]);
                }
            }
        )*};
    }

    prove_for! {
        fff: Free Free Free;
        ffh: Free Free Held;
        ffq: Free Free Quarantined;
        fhf: Free Held Free;
        fhh: Free Held Held;
        fhq: Free Held Quarantined;
        fqf: Free Quarantined Free;
        fqh: Free Quarantined Held;
        fqq: Free Quarantined Quarantined;
        hff: Held Free Free;
        hfh: Held Free Held;
        hfq: Held Free Quarantined;
        hhf: Held Held Free;
        hhh: Held Held Held;
        hhq: Held Held Quarantined;
        hqf: Held Quarantined Free;
        hqh: Held Quarantined Held;
        hqq: Held Quarantined Quarantined;
        qff: Quarantined Free Free;
        qfh: Quarantined Free Held;
        qfq: Quarantined Free Quarantined;
        qhf: Quarantined Held Free;
        qhh: Quarantined Held Held;
        qhq: Quarantined Held Quarantined;
        qqf: Quarantined Quarantined Free;
        qqh: Quarantined Quarantined Held;
        qqq: Quarantined Quarantined Quarantined;
    }
}
