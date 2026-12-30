//! Which pages already hold the KV of a given prefix.
//!
//! Only full pages are indexed. An entry is one page of tokens after one parent entry, so a chain of entries spells out
//! a whole prefix. The hash finds a candidate; it counts as a hit only if its tokens and its parent are equal too, so a
//! collision can never hand out the KV of another prompt.
//!
//! Each entry pins its page. [`PrefixIndex::evict`] gives pages back, least recently used first, and only from the end
//! of a chain, because an entry without its parent can never be found again.
//!
//! Two sequences may compute the same prefix at the same time. The first one is indexed, and the second keeps its own
//! copy of those pages. So a page of the index can be idle although a later one of its chain is in use.

use std::collections::{BTreeMap, BTreeSet};

use crate::core::{Core, PageId, SeqId};

pub type Token = u32;
type EntryId = u64;

/// Parent of the first page of every chain.
const ROOT: EntryId = 0;

#[derive(Debug, Clone)]
struct Entry {
    hash: u64,
    parent: EntryId,
    tokens: Box<[Token]>,
    page: PageId,
    children: usize,
    used: u64,
}

#[derive(Debug, Clone)]
pub(crate) struct PrefixIndex {
    /// By id. A child always has a larger id than its parent.
    entries: BTreeMap<EntryId, Entry>,
    by_hash: BTreeMap<u64, EntryId>,
    /// Entries without children, by last use.
    leaves: BTreeSet<(u64, EntryId)>,
    next_id: EntryId,
    clock: u64,
    /// Bits of the hash that count. Tests cut it short to force collisions.
    pub hash_mask: u64,
    /// Planted bug for the simulator: believe the hash.
    pub trust_hash: bool,
    pub collisions: u64,
}

// Work counter for the cost test, exact on any machine.
#[cfg(test)]
thread_local!(pub(crate) static HASHED_TOKENS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) });

/// SplitMix64's finaliser over the parent and each token.
fn hash(parent: u64, tokens: &[Token]) -> u64 {
    #[cfg(test)]
    HASHED_TOKENS.with(|n| n.set(n.get() + tokens.len()));
    let mix = |mut z: u64| {
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    tokens.iter().fold(parent, |h, &t| mix(h.wrapping_add(0x9E37_79B9_7F4A_7C15) ^ u64::from(t)))
}

impl PrefixIndex {
    pub fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
            by_hash: BTreeMap::new(),
            leaves: BTreeSet::new(),
            next_id: ROOT + 1,
            clock: 0,
            hash_mask: u64::MAX,
            trust_hash: false,
            collisions: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// The entry for one more page of tokens after `parent`, and its hash.
    fn find(&mut self, parent: EntryId, tokens: &[Token]) -> (u64, Option<EntryId>) {
        let hash = hash(parent, tokens) & self.hash_mask;
        let Some(&id) = self.by_hash.get(&hash) else { return (hash, None) };
        let e = &self.entries[&id];
        if e.parent == parent && *e.tokens == *tokens {
            return (hash, Some(id));
        }
        self.collisions += 1;
        (hash, self.trust_hash.then_some(id))
    }

    fn touch(&mut self, id: EntryId) {
        if let Some(e) = self.entries.get_mut(&id) {
            self.clock += 1;
            if self.leaves.remove(&(e.used, id)) {
                self.leaves.insert((self.clock, id));
            }
            e.used = self.clock;
        }
    }

    /// Pages that hold the longest indexed prefix of `tokens`, which are cut to whole pages.
    pub fn lookup(&mut self, page_size: usize, tokens: &[Token]) -> Vec<PageId> {
        let (mut parent, mut pages) = (ROOT, Vec::new());
        for page in tokens.chunks_exact(page_size) {
            let (_, Some(id)) = self.find(parent, page) else { break };
            self.touch(id);
            pages.push(self.entries[&id].page);
            parent = id;
        }
        pages
    }

    /// Index the full pages of `seq`, which holds the KV of `tokens`. Prefixes already indexed keep their page.
    pub fn publish(&mut self, core: &mut Core, seq: SeqId, tokens: &[Token]) {
        let mut parent = ROOT;
        for (i, page) in tokens.chunks_exact(core.page_size()).enumerate() {
            let (hash, found) = self.find(parent, page);
            if let Some(id) = found {
                self.touch(id);
                parent = id;
                continue;
            }
            // The rest of the chain is not found: another prefix owns the hash, or there is no such page to pin.
            if self.by_hash.contains_key(&hash) || core.pin(seq, i) != Ok(true) {
                return;
            }
            // Not older than anything used so far. Among equals the smaller id goes first.
            let (id, used) = (self.next_id, self.clock);
            self.next_id = id + 1;
            if let Some(p) = self.entries.get_mut(&parent) {
                p.children += 1;
                self.leaves.remove(&(p.used, parent));
            }
            let page_id = core.pages_for(seq).map_or(0, |pages| pages[i]);
            self.entries.insert(id, Entry { hash, parent, tokens: page.into(), page: page_id, children: 0, used });
            self.by_hash.insert(hash, id);
            self.leaves.insert((used, id));
            parent = id;
        }
    }

    /// Pages that only the index holds, so that eviction can give them back.
    pub fn evictable(&self, core: &Core) -> usize {
        self.entries.values().filter(|e| core.holders(e.page) == 1).count()
    }

    /// Give back up to `n` pages. Returns how many. They are free once the fences of their last users have passed.
    pub fn evict(&mut self, core: &mut Core, n: usize) -> usize {
        let target = n.min(self.evictable(core));
        let mut evicted = 0;
        while evicted < target {
            let idle = self.leaves.iter().find(|(_, id)| core.holders(self.entries[id].page) == 1);
            // Without an idle leaf, an idle page further up is worth more than an entry for a page in use.
            let Some(&(_, leaf)) = idle.or(self.leaves.first()) else { break };
            evicted += usize::from(idle.is_some());
            self.remove(core, leaf);
        }
        evicted
    }

    fn remove(&mut self, core: &mut Core, id: EntryId) {
        let Some(e) = self.entries.remove(&id) else { return };
        self.leaves.remove(&(e.used, id));
        self.by_hash.remove(&e.hash);
        core.unpin(e.page);
        if let Some(p) = self.entries.get_mut(&e.parent) {
            p.children -= 1;
            if p.children == 0 {
                self.leaves.insert((p.used, e.parent));
            }
        }
    }

    /// Verify the rules above.
    pub fn check(&self, page_size: usize) -> Result<(), String> {
        let mut children: BTreeMap<EntryId, usize> = BTreeMap::new();
        for (id, e) in &self.entries {
            *children.entry(e.parent).or_default() += 1;
            if e.parent != ROOT && !(e.parent < *id && self.entries.contains_key(&e.parent)) {
                return Err(format!("prefix entry {id} has lost its parent"));
            }
            if e.tokens.len() != page_size || self.by_hash.get(&e.hash) != Some(id) {
                return Err(format!("prefix entry {id} cannot be found"));
            }
        }
        for (id, e) in &self.entries {
            let n = children.get(id).copied().unwrap_or(0);
            if n != e.children || self.leaves.contains(&(e.used, *id)) != (n == 0) {
                return Err(format!("prefix entry {id} miscounts its {n} children"));
            }
        }
        if self.by_hash.len() != self.len() || self.leaves.len() > self.len() {
            return Err("the prefix index keeps entries that are gone".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const P: usize = 2;

    /// A sequence that holds the KV of `tokens`.
    fn hold(core: &mut Core, tokens: &[Token]) -> SeqId {
        let seq = core.create_seq();
        let plan = core.reserve(&[(seq, tokens.len())]).unwrap();
        core.submit(plan.step).unwrap();
        core.commit(plan.step).unwrap();
        seq
    }

    fn publish(core: &mut Core, index: &mut PrefixIndex, tokens: &[Token]) -> SeqId {
        let seq = hold(core, tokens);
        index.publish(core, seq, tokens);
        index.check(P).unwrap();
        core.check_invariants().unwrap();
        seq
    }

    fn setup() -> (Core, PrefixIndex) {
        (Core::new(16, P).unwrap(), PrefixIndex::new())
    }

    #[test]
    fn finds_the_longest_prefix_of_full_pages() {
        let (mut core, mut index) = setup();
        publish(&mut core, &mut index, &[1, 2, 3, 4, 5]); // pages 0, 1, 2; the last one is not full
        assert_eq!((index.len(), core.is_pinned(1), core.is_pinned(2)), (2, true, false));
        let mut find = |tokens: &[Token]| index.lookup(P, tokens);
        assert_eq!(find(&[1, 2, 3, 4, 5, 6]), [0, 1]);
        assert_eq!(find(&[1, 2, 3, 4]), [0, 1]);
        assert_eq!(find(&[1, 2, 3]), [0]);
        assert_eq!(find(&[1, 2, 4, 3]), [0]);
        assert_eq!(find(&[3, 4]), [0; 0], "the same tokens elsewhere are not the same prefix");
        assert_eq!(find(&[1]), [0; 0]);
    }

    #[test]
    fn branches_share_their_common_pages() {
        let (mut core, mut index) = setup();
        publish(&mut core, &mut index, &[1, 1, 2, 2]);
        publish(&mut core, &mut index, &[1, 1, 3, 3]); // pages 2 and 3, of which only 3 is new
        assert_eq!((index.len(), core.is_pinned(2)), (3, false));
        assert_eq!(index.lookup(P, &[1, 1, 3, 3]), [0, 3]);
        assert_eq!(index.lookup(P, &[1, 1, 2, 2]), [0, 1]);
    }

    #[test]
    fn a_collision_is_not_a_hit() {
        for trust in [false, true] {
            let (mut core, mut index) = setup();
            (index.hash_mask, index.trust_hash) = (0, trust);
            let seq = hold(&mut core, &[1, 1]);
            index.publish(&mut core, seq, &[1, 1]);
            assert_eq!(index.lookup(P, &[1, 1]), [0]);
            assert_eq!(index.collisions, 0);
            assert_eq!(index.lookup(P, &[2, 2]), vec![0; usize::from(trust)]);
            assert_eq!(index.collisions, 1);
        }
        // The first one keeps the hash, and the rest of the second chain stays out.
        let (mut core, mut index) = setup();
        index.hash_mask = 0;
        publish(&mut core, &mut index, &[1, 1]);
        publish(&mut core, &mut index, &[2, 2, 3, 3]);
        assert_eq!((index.len(), index.lookup(P, &[1, 1]), index.lookup(P, &[2, 2])), (1, vec![0], vec![]));
    }

    #[test]
    fn hashes_depend_on_every_token_and_its_place() {
        let all =
            [hash(0, &[1, 2]), hash(0, &[2, 1]), hash(1, &[1, 2]), hash(0, &[1]), hash(0, &[1, 0]), hash(0, &[0])];
        assert_eq!(all.iter().collect::<BTreeSet<_>>().len(), all.len());
        // Written down so that a change of the function is noticed.
        assert_eq!(hash(0, &[1, 2]), 5886236958684341581);
    }

    #[test]
    fn evicts_what_was_used_longest_ago_and_children_before_parents() {
        let (mut core, mut index) = setup();
        for tokens in [&[1, 1, 2, 2][..], &[1, 1, 3, 3], &[4, 4]] {
            let seq = publish(&mut core, &mut index, tokens);
            core.free_seq(seq).unwrap();
        }
        assert_eq!((index.len(), index.evictable(&core)), (4, 4));
        index.lookup(P, &[1, 1, 2, 2]); // now [3, 3] is the oldest, then [4, 4]
        let mut gone = |n: usize| {
            let evicted = index.evict(&mut core, n);
            index.check(P).unwrap();
            let left = [&[1, 1, 2, 2][..], &[1, 1, 3, 3], &[4, 4]].map(|t| index.clone().lookup(P, t).len());
            (evicted, left)
        };
        assert_eq!(gone(0), (0, [2, 2, 1]));
        assert_eq!(gone(1), (1, [2, 1, 1]));
        assert_eq!(gone(1), (1, [2, 1, 0]));
        assert_eq!(gone(1), (1, [1, 1, 0]));
        assert_eq!(gone(9), (1, [0, 0, 0]));
        core.retire(core.issued_fence()).unwrap();
        assert_eq!(core.free_pages(), 16);
    }

    #[test]
    fn publishing_again_counts_as_use() {
        let (mut core, mut index) = setup();
        for tokens in [[1, 1], [2, 2], [1, 1]] {
            let seq = publish(&mut core, &mut index, &tokens);
            core.free_seq(seq).unwrap();
        }
        assert_eq!(index.evict(&mut core, 1), 1);
        assert_eq!((index.lookup(P, &[1, 1]).len(), index.lookup(P, &[2, 2]).len()), (1, 0));
    }

    #[test]
    fn pages_in_use_are_not_evicted() {
        let (mut core, mut index) = setup();
        publish(&mut core, &mut index, &[1, 1, 2, 2]);
        assert_eq!((index.evictable(&core), index.evict(&mut core, 5), index.len()), (0, 0, 2));
        let other = publish(&mut core, &mut index, &[3, 3]);
        core.free_seq(other).unwrap();
        assert_eq!((index.evictable(&core), index.evict(&mut core, 5), index.len()), (1, 1, 2));
    }

    /// Two sequences computed [1, 1]. The first one is gone, and the page after it belongs to the second.
    #[test]
    fn an_idle_page_in_the_middle_of_a_chain_can_be_had() {
        let (mut core, mut index) = setup();
        let first = publish(&mut core, &mut index, &[1, 1]);
        publish(&mut core, &mut index, &[1, 1, 2, 2]);
        core.free_seq(first).unwrap();
        assert_eq!((core.holders(0), core.holders(2), index.evictable(&core)), (1, 2, 1));
        assert_eq!((index.evict(&mut core, 1), index.len()), (1, 0));
        core.check_invariants().unwrap();
    }

    /// `check` guards the simulator, so each of its complaints is provoked once.
    #[test]
    fn check_catches_each_kind_of_corruption() {
        type Corrupt = fn(&mut PrefixIndex);
        let cases: [(&str, Corrupt); 10] = [
            ("lost its parent", |x| drop(x.entries.remove(&1))),
            ("lost its parent", |x| {
                let e = x.entries.remove(&1).unwrap();
                x.entries.insert(7, e);
                x.entries.get_mut(&2).unwrap().parent = 7;
            }),
            ("lost its parent", |x| x.entries.get_mut(&2).unwrap().parent = 2),
            ("cannot be found", |x| x.entries.get_mut(&2).unwrap().tokens = [1].into()),
            ("cannot be found", |x| x.entries.get_mut(&2).unwrap().hash += 1),
            ("miscounts", |x| x.entries.get_mut(&1).unwrap().children = 2),
            ("miscounts", |x| x.leaves.clear()),
            ("miscounts", |x| assert!(x.leaves.insert((x.entries[&1].used, 1)))),
            ("entries that are gone", |x| assert_eq!(x.by_hash.insert(3, 9), None)),
            ("entries that are gone", |x| x.leaves.extend([(90, 90), (91, 91)])),
        ];
        for (complaint, corrupt) in cases {
            let (mut core, mut index) = setup();
            publish(&mut core, &mut index, &[1, 1, 2, 2]);
            corrupt(&mut index);
            let error = index.check(P).unwrap_err();
            assert!(error.contains(complaint), "wanted {complaint:?}, got {error:?}");
        }
    }
}
