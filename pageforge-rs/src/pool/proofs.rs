//! Inductive proofs, run with `cargo kani`: from *any* valid pool of three pages, one operation gives a valid pool and
//! does what it says. With `new_pool_is_valid` this covers call sequences of any length.
//!
//! Refcounts and fences are symbolic. Which pages are free, held or quarantined is enumerated, one proof each, because
//! symbolic collection lengths make CBMC run out of memory. Not covered: free lists out of page order (reuse order is
//! checked against a model in tests/state_machine.rs).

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
        gens: vec![0; N],
        last_use: vec![0; N],
        quarantine: BinaryHeap::with_capacity(N),
        completed,
    };
    for i in 0..N {
        pool.last_use[i] = kani::any();
        pool.gens[i] = kani::any();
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

fn same_gens(a: &PagePool, b: &PagePool) -> bool {
    (0..N).all(|i| a.gens[i] == b.gens[i])
}

#[kani::proof]
#[kani::unwind(5)]
fn new_pool_is_valid() {
    let pool = PagePool::new(N).unwrap();
    assert!(valid(&pool) && pool.free_count() == N);
}

/// All-or-nothing, never a page that is in use or still behind a fence, and a new generation for exactly those taken.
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
                for i in 0..N {
                    let taken = u32::from(places[i] == Free && pool.refs[i] == 1);
                    assert!(pool.gens[i] == before.gens[i].wrapping_add(taken));
                }
            }
            Err(_) => {
                assert!(n > free && same_refs(&pool, &before) && same_gens(&pool, &before));
                assert!(pool.free_count() == free);
            }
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
        let fence: Fence = kani::any();
        let last = before.last_use[p].max(fence);
        pool.share(&page, fence);
        assert!(pool.refs[p] == before.refs[p] + 1 && pool.last_use[p] == last);
        assert!(same_gens(&pool, &before) && valid(&pool));

        let mut pool = before.clone();
        pool.release(&page, fence);
        assert!(pool.refs[p] == before.refs[p] - 1 && pool.last_use[p] == last);
        let freed = pool.free_count() == before.free_count() + 1;
        assert!(freed == (before.refs[p] == 1 && last <= pool.completed));
        assert!(same_gens(&pool, &before) && valid(&pool));
    }
}

/// Exactly the pages whose fence passed become free. An older fence changes nothing.
fn retire(places: [Place; N]) {
    let before = any_pool(places);
    let mut pool = before.clone();
    let fence: Fence = kani::any();
    pool.retire(fence);
    assert!(pool.completed == before.completed.max(fence) && same_refs(&pool, &before) && same_gens(&pool, &before));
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
