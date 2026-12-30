use std::{
    iter::successors,
    time::{Duration, Instant},
};

use indexmap::IndexMap;
use rand::prelude::*;
use rustc_hash::FxBuildHasher;

use crate::{
    game::GameState,
    history::History,
    node::{Node, SENTINEL},
};

/// An implementation of Monte Carlo Tree Search (MCTS), following the general
/// framework surveyed by Browne et al. (2012)[^1].
///
/// The search is performed iteratively; the best move found so far is available
/// via [`Mcts::best_child`], and the full principal variation is available via
/// [`Mcts::principal_variation`].
///
/// # Features
///
/// **Tree flattening.** Nodes are stored in a single contiguous array with
/// parent–child relationships managed by integer indices (Sampson, 2023)[^2].
///
/// **Negamax.** `backward` inverts the reward sign at each level as it
/// propagates toward the root (Chess Programming Wiki, 2018)[^3], so that
/// every node's value reflects the moving player's perspective at that ply.
///
/// **Lazy expansion.** Nodes are expanded only upon their first visit, saving
/// memory.
///
/// **One-reply extensions.** Upon reaching a single-child node, the search
/// extends until the next decision node (Chess Programming Wiki, 2018)[^4],
/// because the value of a forced position is wholly determined by its
/// successor.
///
/// **Soft rewards.** Nodes store continuous reward values rather than binary
/// win or loss outcomes.
///
/// **Epsilon-greedy exploration.** `select_node` chooses a random child with
/// probability ε, otherwise defers to the MC-RAVE policy.
///
/// **MC-RAVE selection.** In the greedy branch, moves are scored by a weighted
/// blend of local and global statistics (Gelly and Silver, 2011)[^5].
///
/// **Early playout termination.** Random playouts are truncated after a fixed
/// number of moves (Lorentz, 2016)[^6], reducing memory pressure and either
/// improving playing strength or remaining a non-regression.
///
/// **Batched evaluation.** Multiple leaf nodes can be expanded and evaluated
/// before their rewards are back-propagated.
///
/// **Garbage collection.** When invoked, `reclaim` severs subtrees with visits
/// below a threshold (Powley et al., 2017)[^7].
///
/// [^1]: C.B. Browne et al. A Survey of Monte Carlo Tree Search Methods.
///        *IEEE Trans. Comput. Intell. AI Games*, 2012.
///        <https://doi.org/10.1109/TCIAIG.2012.2186810>
///
/// [^2]: A. Sampson. Flattening ASTs (and Other Compiler Data Structures). 2023.
///        <https://www.cs.cornell.edu/~asampson/blog/flattening.html>
///
/// [^3]: Chess Programming Wiki. Negamax. 2018.
///        <https://www.chessprogramming.org/Negamax>
///
/// [^4]: Chess Programming Wiki. One Reply Extensions. 2018.
///        <https://www.chessprogramming.org/One_Reply_Extensions>
///
/// [^5]: S. Gelly and D. Silver. Monte-Carlo Tree Search and Rapid Action
///        Value Estimation in Computer Go. *Artificial Intelligence*, 2011.
///        <https://doi.org/10.1016/j.artint.2011.03.007>
///
/// [^6]: R.J. Lorentz. Early Playout Termination in MCTS. *Theoretical
///        Computer Science*, 2016.
///        <https://doi.org/10.1016/j.tcs.2016.06.026>
///
/// [^7]: E.J. Powley, P.I. Cowling, and D. Whitehouse. Memory Bounded Monte
///        Carlo Tree Search. *AIIDE*, 2017.
///        <https://doi.org/10.1609/aiide.v13i1.12932>
#[derive(Clone, Debug)]
pub struct Mcts<G: GameState> {
    /// Tunable search parameters.
    pub options: MctsOptions,
    /// Per-move statistics, shared across the tree, with move interning.
    pub moves: IndexMap<G::Move, History, FxBuildHasher>,
    /// Flattened tree representation (Sampson, 2023) [2].
    pub nodes: Vec<Node>,
}

/// Tunable parameters for [`Mcts`].
#[derive(Copy, Clone, Debug)]
pub struct MctsOptions {
    /// Exploration rate for ε-greedy selection.
    pub exploration_rate: f64,
    /// Number of moves to make in the playout phase (Lorentz, 2016) [6].
    pub termination_moves: u32,
}

impl Default for MctsOptions {
    fn default() -> MctsOptions {
        MctsOptions { exploration_rate: 0.1, termination_moves: 8 }
    }
}

impl<G: GameState> Mcts<G> {
    /// Creates a new Monte Carlo Tree Search instance.
    ///
    /// The `root_move` is an arbitrary move that represents the root of the
    /// tree.
    #[must_use]
    pub fn new(root_move: G::Move, options: MctsOptions) -> Self {
        let mut moves = IndexMap::with_hasher(FxBuildHasher);

        let entry = moves.entry(root_move);
        let handle = entry.index();

        let _ = entry.or_default();

        Mcts { options, moves, nodes: vec![Node::new(SENTINEL, handle)] }
    }

    /// Returns the number of nodes in the tree.
    #[must_use]
    #[expect(clippy::len_without_is_empty, reason = "The tree can never be empty")]
    pub const fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns the most-visited child of `node`, or `None` if `node` is a leaf.
    #[must_use]
    pub fn best_child(&self, node: usize) -> Option<usize> {
        let parent = &self.nodes[node];

        let head = parent.head;
        let last = parent.last;

        (head..last).into_iter().max_by_key(|&child| self.nodes[child].visits)
    }

    /// Returns an iterator over the principal variation rooted at `node`.
    pub fn principal_variation(&self, node: usize) -> impl Iterator<Item = usize> {
        successors(self.best_child(node), |&next| self.best_child(next))
    }

    /// Recursively traverses the tree from a given `node` and selects the next
    /// leaf node to explore. Expands nodes as needed and updates the game
    /// state along the selected path.
    ///
    /// Returning the leaf index without immediately back-propagating supports
    /// batched evaluation across multiple calls.
    ///
    /// # Panics
    ///
    /// Panics if there are no legal moves available during the search.
    pub fn select_and_expand(
        &mut self,
        mut node: usize,
        game: &mut G,
        rng: &mut impl Rng,
    ) -> usize {
        // Invariant: A node has children only if it has been visited at least
        // once and is non-terminal.
        while !self.nodes[node].is_leaf() {
            node = self.select_node(node, rng);

            let (mov, _) = self.moves.get_index(self.nodes[node].mov).unwrap();
            game.play(mov);
        }

        if self.nodes[node].visits == 0 || game.is_over() {
            return node;
        }

        self.expand_node(node, game, rng);
        self.select_and_expand(node, game, rng)
    }

    /// Expands a leaf node by generating all legal moves. Upon reaching a
    /// single-child node, the search extends until the next decision node [4].
    ///
    /// Children are shuffled to reduce selection bias.
    ///
    /// # Panics
    ///
    /// Panics if `node` is not a leaf or if there are no legal moves available.
    fn expand_node(&mut self, node: usize, game: &G, rng: &mut impl Rng) {
        assert!(self.nodes[node].is_leaf(), "`node` should be a leaf");

        let head = self.nodes.len();

        for mov in game.moves() {
            let entry = self.moves.entry(mov);
            let handle = entry.index();

            let _ = entry.or_default();

            self.nodes.push(Node::new(node, handle));
        }

        let last = self.nodes.len();
        assert_ne!(head, last, "No legal moves.");

        self.nodes[node].head = head;
        self.nodes[node].last = last;

        self.nodes[head..last].shuffle(rng);

        if last - head == 1 {
            let [parent, child] = self.nodes.get_disjoint_mut([node, head]).unwrap();

            child.visits = parent.visits;
            child.value = -parent.value;

            self.moves[child.mov].insert_batch(child.value, child.visits);
        }
    }

    /// Selects a child node using an epsilon-greedy policy.
    ///
    /// In the greedy branch, scores are computed as a weighted blend of local
    /// and global move statistics following Gelly and Silver (2011) [5].
    ///
    /// # Panics
    ///
    /// Panics if `parent` is a leaf.
    fn select_node(&self, parent: usize, rng: &mut impl Rng) -> usize {
        let head = self.nodes[parent].head;
        let last = self.nodes[parent].last;

        assert_ne!(head, last, "`parent` should not be a leaf");

        if last - head == 1 {
            return head;
        }

        if rng.random_bool(self.options.exploration_rate) {
            return rng.random_range(head..last);
        }

        let mut best_index = SENTINEL;
        let mut best_value = f64::NEG_INFINITY;

        for index in head..last {
            let node = &self.nodes[index];
            let history = &self.moves[node.mov];

            let n = f64::from(node.visits);
            let m = f64::from(history.visits);

            // See section 4.6 in Gelly and Silver (2011) [5].
            let beta = m / (m + n + 0.05 * m * n + f64::EPSILON);
            let value = node.value + beta * (history.value - node.value);

            if value > best_value {
                best_index = index;
                best_value = value;
            }
        }

        best_index
    }

    /// Performs a random playout.
    ///
    /// # Panics
    ///
    /// Panics if no legal moves are available during the playout.
    pub fn default_policy(&self, game: &mut G, rng: &mut impl Rng) -> f64 {
        let color = game.color();

        for _ in 0..self.options.termination_moves {
            if game.is_over() {
                break;
            }

            let mov = game.moves().choose(rng).unwrap();
            game.play(&mov);
        }

        game.evaluate(color)
    }

    /// Back-propagates the reward from a leaf node up to the root.
    ///
    /// Rewards must be provided from the perspective of the side moving at the
    /// leaf.
    pub fn backward(&mut self, node: usize, value: f64) {
        if node == SENTINEL {
            return;
        }

        let value = -value;

        let entry = &mut self.nodes[node];

        entry.value += (value - entry.value) / f64::from(entry.visits + 1);
        entry.visits += 1;

        let history = &mut self.moves[entry.mov];

        history.value += (value - history.value) / f64::from(history.visits + 1);
        history.visits += 1;

        let parent = entry.parent;
        self.backward(parent, value);
    }

    /// Searches from `node` until `predicate` is false.
    ///
    /// # Panics
    ///
    /// Panics if there are no legal moves available during the search, which
    /// represents a bug in either the MCTS or the game logic.
    pub fn search_while(
        &mut self,
        node: usize,
        game: &G,
        rng: &mut impl Rng,
        mut predicate: impl FnMut(&Self, &Node, &G) -> bool,
    ) -> Option<usize> {
        if !predicate(self, &self.nodes[node], game) {
            return self.best_child(node);
        }

        loop {
            let mut game = game.clone();
            let next = self.select_and_expand(node, &mut game, rng);

            let reward = self.default_policy(&mut game, rng);
            self.backward(next, reward);

            if !predicate(self, &self.nodes[next], &game) {
                break;
            }
        }

        self.best_child(node)
    }

    /// Searches from `node` until one of `max_time`, `max_iters`, or
    /// `max_nodes` is reached.
    ///
    /// # Panics
    ///
    /// Panics if there are no legal moves available during the search, which
    /// represents a bug in either the MCTS or the game logic.
    pub fn search(
        &mut self,
        node: usize,
        game: &G,
        rng: &mut impl Rng,
        max_time: Option<Duration>,
        max_iters: Option<u32>,
        max_nodes: Option<usize>,
    ) -> Option<usize> {
        let mut iters = 0;
        let mut nodes = 0;

        let start_time = Instant::now();
        let root_depth = game.depth();

        self.search_while(node, game, rng, |_mcts, _node, game| {
            iters += 1;
            nodes += game.depth() - root_depth;

            max_time.is_none_or(|t| start_time.elapsed() < t)
                && max_iters.is_none_or(|n| iters < n)
                && max_nodes.is_none_or(|n| nodes < n)
        })
    }

    /// Searches for the best move, adaptively managing the time budget.
    ///
    /// Allocates a total budget of `T = clock/20 + increment/2`. At each step,
    /// given remaining budget `t`, runs two searches each with allocation
    /// `t/4`. Stops early if both searches agree on the best move, otherwise
    /// continues recursively on the remaining budget until `t` is exhausted.
    ///
    /// # Returns
    ///
    /// The total time spent searching.
    ///
    /// # Panics
    ///
    /// Panics if there are no legal moves available during the search, which
    /// represents a bug in either the MCTS or the game logic.
    pub fn search_timed(
        &mut self,
        node: usize,
        game: &G,
        rng: &mut impl Rng,
        clock: Duration,
        increment: Duration,
    ) -> Duration {
        let max_time = clock / 20 + increment / 2;
        let min_time = Duration::from_millis(1);

        let mut elapsed = Duration::ZERO;

        loop {
            let s1 = max_time.saturating_sub(elapsed) / 4;
            let s2 = max_time.saturating_sub(elapsed) / 4;

            elapsed += s1 + s2;

            let first = self
                .search(node, game, rng, Some(s1), None, None)
                .expect("`node` should have children");
            let second = self
                .search(node, game, rng, Some(s2), None, None)
                .expect("`node` should have children");

            if first == second || elapsed + min_time >= max_time {
                break;
            }
        }

        elapsed
    }

    /// Makes the position after `mov` the new root of the tree.
    ///
    /// When the game advances by `mov`, use this method to keep the search
    /// below that move.
    ///
    /// If the root has a child for `mov`, that child becomes the new root and
    /// keeps its whole subtree. The method discards all other nodes and removes
    /// their visits and values from the per-move statistics.
    ///
    /// Otherwise, nothing carries over. The method clears the tree and all
    /// per-move statistics, and then creates a new root for `mov`. This happens
    /// if the search never expanded the root, or if [`Mcts::reclaim`] discarded
    /// its children.
    ///
    /// The call puts the new root at index `0` and invalidates all existing
    /// indices into the tree.
    pub fn reroot_to_move(&mut self, mov: G::Move) {
        let child = self.moves.get_index_of(&mov).and_then(|handle| {
            let head = self.nodes[0].head;
            let last = self.nodes[0].last;

            (head..last).find(|&child| self.nodes[child].mov == handle)
        });

        if let Some(root) = child {
            self.reclaim(root, |_index, _node| false);
        } else {
            self.nodes.clear();
            self.moves.clear();

            let entry = self.moves.entry(mov);
            let handle = entry.index();

            let _ = entry.or_default();

            self.nodes.push(Node::new(SENTINEL, handle));
        }
    }

    /// Makes `root` the new root of the tree and prunes its subtree with
    /// `filter`.
    ///
    /// The method discards every node outside the subtree of `root`. Inside
    /// that subtree, it also discards the descendants of each node for which
    /// `filter` returns `true`. Such a node stays in the tree as a leaf (Powley
    /// et al., 2017) [7].
    ///
    /// If `filter` returns `true` for `root` itself, only `root` remains. The
    /// method also removes the visits and values of all discarded nodes from
    /// the per-move statistics.
    ///
    /// The call puts the new root at index `0` and invalidates all existing
    /// indices into the tree. Discarded nodes leave room for new ones, but the
    /// allocation does not shrink.
    ///
    /// # Filtering
    ///
    /// All indices that `filter` receives refer to the tree as it was before
    /// the call. This includes its first argument and the node's `parent`,
    /// `head`, and `last` fields.
    ///
    /// To reroot without pruning, pass `|_index, _node| false` as `filter`. To
    /// prune without rerooting, pass `0` as `root`.
    ///
    /// Do not rely on side effects in `filter`. The method makes no promise
    /// about which nodes it passes to `filter`, how often, or in what order.
    ///
    /// # Panics
    ///
    /// Panics if `root` is out of bounds.
    pub fn reclaim(&mut self, root: usize, filter: impl Fn(usize, &Node) -> bool) {
        let len = self.nodes.len();
        assert!(root < len, "root out of bounds");

        // Invariant: Each node comes before its children, and siblings are
        // contiguous. Both phases below rely on this, and the sweep phase
        // preserves it.

        // region: Mark phase.

        for node in &mut self.nodes[..root] {
            node.head = SENTINEL;
            node.last = SENTINEL;

            node.parent = SENTINEL;
        }

        let node = &mut self.nodes[root];

        // The root still has its old `parent` here, so a filter must use the
        // index to identify it.
        if node.head != SENTINEL && filter(root, node) {
            node.head = SENTINEL;
            node.last = SENTINEL;
        }

        // The root gets `SENTINEL` as `parent` like the discarded nodes, but
        // the sweep phase keeps it.
        node.parent = SENTINEL;

        for src in (root + 1)..len {
            let parent = &self.nodes[self.nodes[src].parent];
            let is_orphan = parent.head == SENTINEL;

            let node = &mut self.nodes[src];

            if is_orphan || (node.head != SENTINEL && filter(src, node)) {
                node.head = SENTINEL;
                node.last = SENTINEL;
            }

            if is_orphan {
                node.parent = SENTINEL;
            }
        }

        // endregion
        // region: Sweep phase.

        for node in &self.nodes[..root] {
            self.moves[node.mov].remove_batch(node.value, node.visits);
        }

        let mut dst = 0;

        for src in root..len {
            let Node { mov, parent, head, last, visits, value, .. } = self.nodes[src];

            let is_orphan = src != root && parent == SENTINEL;
            if is_orphan {
                self.moves[mov].remove_batch(value, visits);
                continue;
            }

            if head != SENTINEL {
                for child in &mut self.nodes[head..last] {
                    child.parent = dst;
                }
            }

            if let Some(parent) = self.nodes.get_mut(parent)
                && parent.head == src
            {
                parent.last = dst + (parent.last - parent.head);
                parent.head = dst;
            }

            self.nodes.swap(src, dst);
            dst += 1;
        }

        self.nodes.truncate(dst);

        // endregion
    }
}
