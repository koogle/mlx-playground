//! High-speed Rust bitboard + lockstep batched MCTS engine for ChessZero.
//!
//! Eliminates Python MCTS and python-chess overhead by running all chess rules,
//! board tensor encoding, arena-allocated MCTS trees, UCB selection, Dirichlet noise,
//! expansion, backup, and tree reuse in Rust — calling Python/MLX only for batched GPU
//! forward passes.

use numpy::{
    PyArray1, PyArray2, PyArray3, PyArray4, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, Gamma};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use shakmaty::zobrist::{Zobrist64, ZobristHash};
use shakmaty::{Chess, Color, EnPassantMode, File, Move, Position, Role, Square};

const STATE_PLANES: usize = 19;
const STATE_SIZE: usize = STATE_PLANES * 8 * 8;

/// Convert a shakmaty Move into standard (from_sq, to_sq, promo_piece_1_to_4_or_0)
/// matching chesszero's BitBoard & move_encoding.py conventions.
#[inline]
fn move_to_coords(mv: &Move) -> (usize, usize, u8) {
    match *mv {
        Move::Normal {
            from,
            to,
            promotion,
            ..
        } => {
            let promo = match promotion {
                Some(Role::Knight) => 1,
                Some(Role::Bishop) => 2,
                Some(Role::Rook) => 3,
                Some(Role::Queen) => 4,
                _ => 0,
            };
            (from as usize, to as usize, promo)
        }
        Move::EnPassant { from, to } => (from as usize, to as usize, 0),
        Move::Castle { king, rook } => {
            let to = if rook.file() > king.file() {
                Square::from_coords(File::G, king.rank())
            } else {
                Square::from_coords(File::C, king.rank())
            };
            (king as usize, to as usize, 0)
        }
        Move::Put { to, .. } => (to as usize, to as usize, 0),
    }
}

/// Encode a shakmaty Move into policy index 0..4671 (exact match to move_encoding.py).
#[inline]
fn encode_move_shakmaty(mv: &Move) -> u16 {
    let (from_sq, to_sq, promo) = move_to_coords(mv);
    let from_row = from_sq / 8;
    let from_col = from_sq % 8;
    let to_row = to_sq / 8;
    let to_col = to_sq % 8;
    let ordinary = (from_row * 8 + from_col) * 64 + to_row * 8 + to_col;
    if promo == 0 || promo == 4 {
        ordinary as u16
    } else {
        let color = if from_row == 6 { 0 } else { 1 };
        (4096 + color * 192 + from_col * 24 + to_col * 3 + (promo as usize - 1)) as u16
    }
}

#[inline]
fn pos_hash(pos: &Chess) -> u64 {
    pos.zobrist_hash::<Zobrist64>(EnPassantMode::Legal).0
}

/// Write exact (19, 8, 8) float32 board tensor into `out` (length 1216), matching BitBoard.state.
fn write_board_state(pos: &Chess, out: &mut [f32]) {
    out.fill(0.0);
    let board = pos.board();
    let white = board.by_color(Color::White);
    let black = board.by_color(Color::Black);

    let roles = [
        Role::Pawn,
        Role::Knight,
        Role::Bishop,
        Role::Rook,
        Role::Queen,
        Role::King,
    ];

    for (i, &role) in roles.iter().enumerate() {
        let role_bb = board.by_role(role);
        let w_offset = i * 64;
        for sq in role_bb & white {
            out[w_offset + sq as usize] = 1.0;
        }
        let b_offset = (i + 6) * 64;
        for sq in role_bb & black {
            out[b_offset + sq as usize] = 1.0;
        }
    }

    if pos.turn() == Color::White {
        out[12 * 64..13 * 64].fill(1.0);
    }

    let rights = pos.castles().castling_rights();
    if rights.contains(Square::H1) {
        out[13 * 64..14 * 64].fill(1.0);
    }
    if rights.contains(Square::A1) {
        out[14 * 64..15 * 64].fill(1.0);
    }
    if rights.contains(Square::H8) {
        out[15 * 64..16 * 64].fill(1.0);
    }
    if rights.contains(Square::A8) {
        out[16 * 64..17 * 64].fill(1.0);
    }

    let ply = 2 * (pos.fullmoves().get() - 1) + if pos.turn() == Color::White { 0 } else { 1 };
    let ply_norm = (ply as f32) / 200.0;
    out[17 * 64..18 * 64].fill(ply_norm);

    let half_norm = (pos.halfmoves() as f32) / 100.0;
    out[18 * 64..19 * 64].fill(half_norm);
}

#[inline]
fn is_draw_pos(pos: &Chess, rep_count: u8) -> bool {
    pos.halfmoves() >= 100 || rep_count >= 3 || pos.is_insufficient_material()
}

/// Returns Some(value from side-to-move perspective) if terminal, else None.
#[inline]
fn terminal_value_stm(pos: &Chess, rep_count: u8) -> Option<f32> {
    if pos.is_checkmate() {
        return Some(-1.0);
    }
    if pos.is_stalemate() || is_draw_pos(pos, rep_count) {
        return Some(0.0);
    }
    None
}

// ============================================================================
// Arena-allocated MCTS Tree
// ============================================================================

#[derive(Clone)]
struct MctsNode {
    visit_count: u32,
    value_sum: f64,
    evaluation: f32,
    prior: f32,
    turn_white: bool,
    is_expanded: bool,
    mv: Option<Move>,
    move_idx: u16,
    parent: Option<u32>,
    children_start: u32,
    children_len: u16,
    pos: Option<Chess>,
    hash: u64,
}

impl MctsNode {
    fn new_root(pos: Chess) -> Self {
        let turn_white = pos.turn() == Color::White;
        let hash = pos_hash(&pos);
        Self {
            visit_count: 0,
            value_sum: 0.0,
            evaluation: 0.0,
            prior: 0.0,
            turn_white,
            is_expanded: false,
            mv: None,
            move_idx: 0,
            parent: None,
            children_start: 0,
            children_len: 0,
            pos: Some(pos),
            hash,
        }
    }

    fn new_child(parent: u32, mv: Move, move_idx: u16, prior: f32, turn_white: bool) -> Self {
        Self {
            visit_count: 0,
            value_sum: 0.0,
            evaluation: 0.0,
            prior,
            turn_white,
            is_expanded: false,
            mv: Some(mv),
            move_idx,
            parent: Some(parent),
            children_start: 0,
            children_len: 0,
            pos: None,
            hash: 0,
        }
    }

    #[inline]
    fn value(&self) -> f64 {
        if self.visit_count == 0 {
            0.0
        } else {
            self.value_sum / (self.visit_count as f64)
        }
    }
}

struct CachedEval {
    priors: Vec<(Move, u16, f32)>,
    value: f32,
}

struct CompletedGame {
    states: Vec<f32>, // flat [T * 19 * 8 * 8]
    policy_indices: Vec<Vec<i32>>,
    policy_probs: Vec<Vec<f32>>,
    white_result: f32,
    n_moves: usize,
    terminated_by_cap: bool,
}

struct ActiveGame {
    pos: Chess,
    history_counts: FxHashMap<u64, u8>,
    arena: Vec<MctsNode>,
    root_idx: u32,
    root_priors: Vec<f32>,
    eval_cache: FxHashMap<u64, CachedEval>,
    sims_done: u32,
    states: Vec<f32>,
    policy_indices: Vec<Vec<i32>>,
    policy_probs: Vec<Vec<f32>>,
    n_moves: usize,
    // For random eval mode: None = self-play; Some(true) = model is White, Some(false) = model is Black
    model_is_white: Option<bool>,
    rng: SmallRng,
}

impl ActiveGame {
    fn new(model_is_white: Option<bool>, seed: u64) -> Self {
        let pos = Chess::default();
        let h = pos_hash(&pos);
        let mut history_counts = FxHashMap::default();
        history_counts.insert(h, 1);
        let root = MctsNode::new_root(pos.clone());
        Self {
            pos,
            history_counts,
            arena: vec![root],
            root_idx: 0,
            root_priors: Vec::new(),
            eval_cache: FxHashMap::default(),
            sims_done: 0,
            states: Vec::new(),
            policy_indices: Vec::new(),
            policy_probs: Vec::new(),
            n_moves: 0,
            model_is_white,
            rng: SmallRng::seed_from_u64(seed),
        }
    }

    fn step_until_leaf(
        &mut self,
        n_simulations: u32,
        c_puct: f64,
        exploration_noise: bool,
        dirichlet_alpha: f64,
        dirichlet_epsilon: f32,
    ) -> Option<(u32, Option<Vec<u32>>, (u64, u32, u32))> {
        let root_idx = self.root_idx;
        if !self.arena[root_idx as usize].is_expanded {
            let h = self.arena[root_idx as usize].hash;
            if self.expand_from_cache(root_idx, h) {
                let mut rng = self.rng.clone();
                self.compute_root_priors(
                    exploration_noise,
                    dirichlet_alpha,
                    dirichlet_epsilon,
                    &mut rng,
                );
                self.rng = rng;
            } else {
                let pos = self.arena[root_idx as usize].pos.as_ref().unwrap();
                let key = (h, pos.fullmoves().get(), pos.halfmoves());
                return Some((root_idx, None, key));
            }
        }

        if self.root_priors.is_empty() && self.arena[root_idx as usize].children_len > 0 {
            let mut rng = self.rng.clone();
            self.compute_root_priors(
                exploration_noise,
                dirichlet_alpha,
                dirichlet_epsilon,
                &mut rng,
            );
            self.rng = rng;
        }

        if self.arena[root_idx as usize].children_len <= 1 {
            self.sims_done = n_simulations;
            return None;
        }

        while self.sims_done < n_simulations {
            if self.sims_done >= 70 && self.should_stop() {
                self.sims_done = n_simulations;
                return None;
            }

            let mut node_idx = root_idx;
            let mut path = Vec::with_capacity(16);
            path.push(node_idx);
            let mut visited_hashes: Vec<u64> = Vec::with_capacity(16);

            loop {
                self.materialize_node(node_idx);
                let h = self.arena[node_idx as usize].hash;
                let turn_white = self.arena[node_idx as usize].turn_white;

                if visited_hashes.contains(&h) {
                    self.backup(&path, 0.0, turn_white);
                    self.sims_done += 1;
                    break;
                }
                visited_hashes.push(h);

                let rep = *self.history_counts.get(&h).unwrap_or(&0);
                let term_val = {
                    let pos = self.arena[node_idx as usize].pos.as_ref().unwrap();
                    terminal_value_stm(pos, rep)
                };
                if let Some(v) = term_val {
                    self.backup(&path, v, turn_white);
                    self.sims_done += 1;
                    break;
                }

                if !self.arena[node_idx as usize].is_expanded {
                    if self.expand_from_cache(node_idx, h) {
                        let eval = self.arena[node_idx as usize].evaluation;
                        self.backup(&path, eval, turn_white);
                        self.sims_done += 1;
                        break;
                    }
                    let pos = self.arena[node_idx as usize].pos.as_ref().unwrap();
                    let key = (h, pos.fullmoves().get(), pos.halfmoves());
                    return Some((node_idx, Some(path), key));
                }

                if path.len() - 1 >= 50 || self.arena[node_idx as usize].children_len == 0 {
                    let eval = self.arena[node_idx as usize].evaluation;
                    self.backup(&path, eval, turn_white);
                    self.sims_done += 1;
                    break;
                }

                let mut rng = self.rng.clone();
                let next = self.select_child(
                    node_idx,
                    c_puct,
                    node_idx == root_idx,
                    exploration_noise,
                    &mut rng,
                );
                self.rng = rng;
                match next {
                    Some(c) => {
                        node_idx = c;
                        path.push(c);
                    }
                    None => {
                        let eval = self.arena[node_idx as usize].evaluation;
                        self.backup(&path, eval, turn_white);
                        self.sims_done += 1;
                        break;
                    }
                }
            }
        }
        None
    }

    fn materialize_node(&mut self, idx: u32) {
        if self.arena[idx as usize].pos.is_some() {
            return;
        }
        let parent_idx = self.arena[idx as usize].parent.unwrap();
        self.materialize_node(parent_idx);
        let mv = self.arena[idx as usize].mv.clone().unwrap();
        let mut child_pos = self.arena[parent_idx as usize].pos.clone().unwrap();
        child_pos.play_unchecked(&mv);
        let h = pos_hash(&child_pos);
        let node = &mut self.arena[idx as usize];
        node.hash = h;
        node.turn_white = child_pos.turn() == Color::White;
        node.pos = Some(child_pos);
    }

    fn compute_root_priors(
        &mut self,
        exploration_noise: bool,
        dirichlet_alpha: f64,
        dirichlet_epsilon: f32,
        rng: &mut SmallRng,
    ) {
        let root = &self.arena[self.root_idx as usize];
        let start = root.children_start as usize;
        let len = root.children_len as usize;
        self.root_priors.clear();
        self.root_priors.reserve(len);
        for i in start..start + len {
            self.root_priors.push(self.arena[i].prior);
        }
        if exploration_noise && len > 0 {
            if let Ok(gamma) = Gamma::new(dirichlet_alpha, 1.0) {
                let mut noise = Vec::with_capacity(len);
                let mut sum = 0.0f64;
                for _ in 0..len {
                    let v = gamma.sample(rng);
                    noise.push(v);
                    sum += v;
                }
                if sum > 0.0 {
                    let eps = dirichlet_epsilon;
                    let one_minus_eps = 1.0 - eps;
                    for (p, n) in self.root_priors.iter_mut().zip(noise.iter()) {
                        *p = one_minus_eps * (*p) + eps * ((*n / sum) as f32);
                    }
                }
            }
        }
    }

    fn select_child(
        &self,
        node_idx: u32,
        c_puct: f64,
        use_root_priors: bool,
        exploration_noise: bool,
        rng: &mut SmallRng,
    ) -> Option<u32> {
        let node = &self.arena[node_idx as usize];
        let start = node.children_start as usize;
        let len = node.children_len as usize;
        if len == 0 {
            return None;
        }

        let mut total_visits: u32 = 0;
        for i in 0..len {
            total_visits += self.arena[start + i].visit_count;
        }

        if total_visits == 0 {
            let mut best_i = 0usize;
            let mut best_p = -1.0f32;
            for i in 0..len {
                let p = if use_root_priors {
                    self.root_priors[i]
                } else {
                    self.arena[start + i].prior
                };
                if p > best_p {
                    best_p = p;
                    best_i = i;
                }
            }
            return Some((start + best_i) as u32);
        }

        let sqrt_total = (total_visits as f64).sqrt();
        // Match Python Node.select_child's temperature=0.5 factor on c_puct
        let expl_scale = 0.5 * c_puct * sqrt_total;

        let mut best_i = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        for i in 0..len {
            let child = &self.arena[start + i];
            let p = if use_root_priors {
                self.root_priors[i] as f64
            } else {
                child.prior as f64
            };
            let q = -child.value();
            let mut score = q + expl_scale * p / (1.0 + child.visit_count as f64);
            if exploration_noise {
                // tiny tie-breaking jitter matching np.random.normal(0, 0.001)
                let jitter: f64 = (rng.gen::<f64>() - 0.5) * 0.002;
                score += jitter;
            }
            if score > best_score {
                best_score = score;
                best_i = i;
            }
        }
        Some((start + best_i) as u32)
    }

    fn expand_from_policy(&mut self, node_idx: u32, policy_row: &[f32], value: f32) {
        self.materialize_node(node_idx);
        let h = self.arena[node_idx as usize].hash;
        self.arena[node_idx as usize].evaluation = value;

        // Check for cycle along parent path
        let mut cur = self.arena[node_idx as usize].parent;
        while let Some(p_idx) = cur {
            if self.arena[p_idx as usize].hash == h {
                self.arena[node_idx as usize].is_expanded = true;
                self.arena[node_idx as usize].evaluation = 0.0;
                return;
            }
            cur = self.arena[p_idx as usize].parent;
        }

        let pos = self.arena[node_idx as usize].pos.as_ref().unwrap();
        let moves = pos.legal_moves();
        if moves.is_empty() {
            self.arena[node_idx as usize].is_expanded = true;
            return;
        }

        let child_turn_white = pos.turn() != Color::White;
        let mut priors: Vec<(Move, u16, f32)> = Vec::with_capacity(moves.len());
        let mut total_prior = 0.0f32;
        for mv in moves {
            let idx = encode_move_shakmaty(&mv);
            let p = policy_row[idx as usize].max(1e-8);
            total_prior += p;
            priors.push((mv, idx, p));
        }
        if total_prior > 0.0 {
            let inv = 1.0 / total_prior;
            for item in priors.iter_mut() {
                item.2 *= inv;
            }
        }

        // Cache evaluation for this position hash (bounded to 10_000 entries per game)
        if self.eval_cache.len() >= 10_000 {
            self.eval_cache.clear();
        }
        self.eval_cache.insert(
            h,
            CachedEval {
                priors: priors.clone(),
                value,
            },
        );

        let start = self.arena.len() as u32;
        let len = priors.len() as u16;
        for (mv, idx, p) in priors {
            self.arena
                .push(MctsNode::new_child(node_idx, mv, idx, p, child_turn_white));
        }
        let node = &mut self.arena[node_idx as usize];
        node.children_start = start;
        node.children_len = len;
        node.is_expanded = true;
    }

    fn expand_from_gathered(
        &mut self,
        node_idx: u32,
        legal_moves: &[(Move, u16)],
        gathered_probs: &[f32],
        value: f32,
    ) {
        self.materialize_node(node_idx);
        let h = self.arena[node_idx as usize].hash;
        self.arena[node_idx as usize].evaluation = value;

        let mut cur = self.arena[node_idx as usize].parent;
        while let Some(p_idx) = cur {
            if self.arena[p_idx as usize].hash == h {
                self.arena[node_idx as usize].is_expanded = true;
                self.arena[node_idx as usize].evaluation = 0.0;
                return;
            }
            cur = self.arena[p_idx as usize].parent;
        }

        if legal_moves.is_empty() {
            self.arena[node_idx as usize].is_expanded = true;
            return;
        }

        let child_turn_white = !self.arena[node_idx as usize].turn_white;
        let mut priors: Vec<(Move, u16, f32)> = Vec::with_capacity(legal_moves.len());
        let mut total_prior = 0.0f32;
        for ((mv, idx), &raw_p) in legal_moves.iter().zip(gathered_probs.iter()) {
            let p = raw_p.max(1e-8);
            total_prior += p;
            priors.push((mv.clone(), *idx, p));
        }
        if total_prior > 0.0 {
            let inv = 1.0 / total_prior;
            for item in priors.iter_mut() {
                item.2 *= inv;
            }
        }

        if self.eval_cache.len() >= 10_000 {
            self.eval_cache.clear();
        }
        self.eval_cache.insert(
            h,
            CachedEval {
                priors: priors.clone(),
                value,
            },
        );

        let start = self.arena.len() as u32;
        let len = priors.len() as u16;
        for (mv, idx, p) in priors {
            self.arena
                .push(MctsNode::new_child(node_idx, mv, idx, p, child_turn_white));
        }
        let node = &mut self.arena[node_idx as usize];
        node.children_start = start;
        node.children_len = len;
        node.is_expanded = true;
    }

    fn expand_from_cache(&mut self, node_idx: u32, h: u64) -> bool {
        let cached = match self.eval_cache.get(&h) {
            Some(c) => (c.priors.clone(), c.value),
            None => return false,
        };
        self.arena[node_idx as usize].evaluation = cached.1;
        // Check for cycle along parent path
        let mut cur = self.arena[node_idx as usize].parent;
        while let Some(p_idx) = cur {
            if self.arena[p_idx as usize].hash == h {
                self.arena[node_idx as usize].is_expanded = true;
                self.arena[node_idx as usize].evaluation = 0.0;
                return true;
            }
            cur = self.arena[p_idx as usize].parent;
        }
        let child_turn_white = !self.arena[node_idx as usize].turn_white;
        let start = self.arena.len() as u32;
        let len = cached.0.len() as u16;
        for (mv, idx, p) in cached.0 {
            self.arena
                .push(MctsNode::new_child(node_idx, mv, idx, p, child_turn_white));
        }
        let node = &mut self.arena[node_idx as usize];
        node.children_start = start;
        node.children_len = len;
        node.is_expanded = true;
        true
    }

    fn backup(&mut self, path: &[u32], value: f32, value_is_white: bool) {
        let val64 = value as f64;
        for &idx in path {
            let node = &mut self.arena[idx as usize];
            let nv = if node.turn_white == value_is_white {
                val64
            } else {
                -val64
            };
            node.visit_count += 1;
            node.value_sum += nv;
        }
    }

    fn should_stop(&self) -> bool {
        let root = &self.arena[self.root_idx as usize];
        let len = root.children_len as usize;
        if len <= 1 || root.visit_count < 70 {
            return false;
        }
        let start = root.children_start as usize;
        let mut best_v = 0u32;
        let mut best_q = 0.0f64;
        let mut second_v = 0u32;
        let mut second_q = 0.0f64;
        for i in start..start + len {
            let c = &self.arena[i];
            let vc = c.visit_count;
            let q = c.value();
            if vc > best_v {
                second_v = best_v;
                second_q = best_q;
                best_v = vc;
                best_q = q;
            } else if vc > second_v {
                second_v = vc;
                second_q = q;
            }
        }
        if best_v < 35 {
            return false;
        }
        let visit_ratio = (best_v as f64) / ((second_v as f64) + 1e-8);
        let value_diff = (best_q - second_q).abs();
        visit_ratio > 5.0 && value_diff > 0.3
    }

    fn select_move_with_temperature(&self, temperature: f64, rng: &mut SmallRng) -> (Move, u32) {
        let root = &self.arena[self.root_idx as usize];
        let start = root.children_start as usize;
        let len = root.children_len as usize;
        if len == 1 {
            let c = &self.arena[start];
            return (c.mv.clone().unwrap(), start as u32);
        }

        if temperature <= 1e-8 {
            let mut best_i = 0usize;
            let mut best_v = 0u32;
            for i in 0..len {
                let vc = self.arena[start + i].visit_count;
                if vc > best_v {
                    best_v = vc;
                    best_i = i;
                }
            }
            let idx = start + best_i;
            return (self.arena[idx].mv.clone().unwrap(), idx as u32);
        }

        let inv_t = 1.0 / temperature;
        let mut weights = Vec::with_capacity(len);
        let mut sum = 0.0f64;
        for i in 0..len {
            let vc = self.arena[start + i].visit_count as f64;
            let w = if vc > 0.0 { vc.powf(inv_t) } else { 0.0 };
            weights.push(w);
            sum += w;
        }
        let chosen = if sum <= 0.0 {
            rng.gen_range(0..len)
        } else {
            let mut target = rng.gen::<f64>() * sum;
            let mut pick = len - 1;
            for (i, &w) in weights.iter().enumerate() {
                target -= w;
                if target <= 0.0 {
                    pick = i;
                    break;
                }
            }
            pick
        };
        let idx = start + chosen;
        (self.arena[idx].mv.clone().unwrap(), idx as u32)
    }

    fn extract_sparse_policy(&self) -> (Vec<i32>, Vec<f32>) {
        let root = &self.arena[self.root_idx as usize];
        let start = root.children_start as usize;
        let len = root.children_len as usize;
        let mut indices = Vec::with_capacity(len);
        let mut probs = Vec::with_capacity(len);
        let mut total = 0.0f32;
        for i in start..start + len {
            let c = &self.arena[i];
            if c.visit_count > 0 {
                indices.push(c.move_idx as i32);
                probs.push(c.visit_count as f32);
                total += c.visit_count as f32;
            }
        }
        if indices.is_empty() {
            for i in start..start + len {
                let c = &self.arena[i];
                indices.push(c.move_idx as i32);
                probs.push(1.0);
                total += 1.0;
            }
        }
        if total > 0.0 {
            let inv = 1.0 / total;
            for p in probs.iter_mut() {
                *p *= inv;
            }
        }
        (indices, probs)
    }

    /// Advance the game by `mv` and compact/reuse the played child's MCTS subtree.
    fn advance_move(&mut self, mv: &Move, child_idx: Option<u32>) {
        self.pos.play_unchecked(mv);
        let new_h = pos_hash(&self.pos);
        *self.history_counts.entry(new_h).or_insert(0) += 1;
        self.n_moves += 1;
        self.sims_done = 0;
        self.root_priors.clear();

        if let Some(c_idx) = child_idx {
            // Copy subtree rooted at c_idx into a fresh compact arena
            let mut new_arena: Vec<MctsNode> = Vec::with_capacity(256);
            let mut root_copy = self.arena[c_idx as usize].clone();
            root_copy.parent = None;
            root_copy.mv = None;
            root_copy.pos = Some(self.pos.clone());
            root_copy.hash = new_h;
            new_arena.push(root_copy);

            // BFS copy of descendants
            let mut queue: Vec<(u32, u32)> = vec![(c_idx, 0)];
            let mut head = 0;
            while head < queue.len() {
                let (old_id, new_id) = queue[head];
                head += 1;
                let old_start = self.arena[old_id as usize].children_start as usize;
                let old_len = self.arena[old_id as usize].children_len as usize;
                if old_len == 0 {
                    continue;
                }
                let new_start = new_arena.len() as u32;
                for i in 0..old_len {
                    let old_child_id = (old_start + i) as u32;
                    let mut child_copy = self.arena[old_child_id as usize].clone();
                    child_copy.parent = Some(new_id);
                    let new_child_id = new_arena.len() as u32;
                    new_arena.push(child_copy);
                    if self.arena[old_child_id as usize].children_len > 0 {
                        queue.push((old_child_id, new_child_id));
                    }
                }
                new_arena[new_id as usize].children_start = new_start;
                new_arena[new_id as usize].children_len = old_len as u16;
            }
            self.arena = new_arena;
            self.root_idx = 0;
        } else {
            self.arena.clear();
            self.arena.push(MctsNode::new_root(self.pos.clone()));
            self.root_idx = 0;
        }
    }

    fn white_result(&self) -> f32 {
        if self.pos.is_checkmate() {
            if self.pos.turn() == Color::White {
                -1.0
            } else {
                1.0
            }
        } else {
            0.0
        }
    }

    fn is_game_over(&self) -> bool {
        let h = pos_hash(&self.pos);
        let rep = *self.history_counts.get(&h).unwrap_or(&0);
        terminal_value_stm(&self.pos, rep).is_some()
    }
}

struct PendingEval {
    slot_idx: usize,
    node_idx: u32,
    path: Option<Vec<u32>>, // None = root expansion
    unique_idx: usize,
}

// ============================================================================
// PyO3 Exposed: BatchedSelfPlayRunner
// ============================================================================

#[pyclass]
pub struct BatchedSelfPlayRunner {
    total_games: usize,
    games_spawned: usize,
    n_simulations: u32,
    c_puct: f64,
    dirichlet_alpha: f64,
    dirichlet_epsilon: f32,
    temperature: f64,
    temp_decay_steps: usize,
    temp_final: f64,
    max_moves: usize,
    exploration_noise: bool,
    base_seed: u64,
    rng: SmallRng,
    active: Vec<ActiveGame>,
    pending: Vec<PendingEval>,
    unique_legal_moves: Vec<Vec<(Move, u16)>>,
    completed: Vec<CompletedGame>,
    nn_batches: usize,
    nn_evals: usize,
    // For random eval mode
    eval_vs_random: bool,
    eval_wins: usize,
    eval_draws: usize,
    eval_losses: usize,
    eval_total_moves: usize,
}

#[pymethods]
impl BatchedSelfPlayRunner {
    #[new]
    #[pyo3(signature = (
        n_games,
        parallel_games = 64,
        n_simulations = 64,
        c_puct = 3.0,
        dirichlet_alpha = 0.55,
        dirichlet_epsilon = 0.3,
        temperature = 1.0,
        temp_decay_steps = 30,
        temp_final = 0.5,
        max_moves = 300,
        seed = 42,
        eval_vs_random = false,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        n_games: usize,
        parallel_games: usize,
        n_simulations: u32,
        c_puct: f64,
        dirichlet_alpha: f64,
        dirichlet_epsilon: f32,
        temperature: f64,
        temp_decay_steps: usize,
        temp_final: f64,
        max_moves: usize,
        seed: u64,
        eval_vs_random: bool,
    ) -> Self {
        let concurrency = n_games.min(parallel_games.max(1));
        let mut active = Vec::with_capacity(concurrency);
        for i in 0..concurrency {
            let color = if eval_vs_random {
                Some(i < n_games / 2)
            } else {
                None
            };
            let gseed = seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            active.push(ActiveGame::new(color, gseed));
        }
        Self {
            total_games: n_games,
            games_spawned: concurrency,
            n_simulations,
            c_puct,
            dirichlet_alpha,
            dirichlet_epsilon,
            temperature,
            temp_decay_steps,
            temp_final,
            max_moves,
            exploration_noise: !eval_vs_random,
            base_seed: seed,
            rng: SmallRng::seed_from_u64(seed),
            active,
            pending: Vec::with_capacity(concurrency),
            unique_legal_moves: Vec::with_capacity(concurrency),
            completed: Vec::with_capacity(if eval_vs_random { 0 } else { n_games }),
            nn_batches: 0,
            nn_evals: 0,
            eval_vs_random,
            eval_wins: 0,
            eval_draws: 0,
            eval_losses: 0,
            eval_total_moves: 0,
        }
    }

    fn is_done(&self) -> bool {
        self.active.is_empty()
    }

    /// Advance all active games in Rust until each needs a GPU neural-net leaf evaluation.
    /// Returns a contiguous float32 numpy array of shape [B, 19, 8, 8] (deduplicated).
    /// Returns shape [0, 19, 8, 8] when all games have completed.
    fn step_to_leaves<'py>(&mut self, py: Python<'py>) -> Bound<'py, PyArray4<f32>> {
        self.pending.clear();
        let mut unique_states: Vec<f32> = Vec::new();
        let mut hash_to_unique: FxHashMap<(u64, u32, u32), usize> = FxHashMap::default();

        // Loop in case all active games finish their moves via cache/terminal without NN evals
        loop {
            if self.active.is_empty() {
                return PyArray4::zeros(py, [0, 19, 8, 8], false);
            }

            // In eval_vs_random mode, let random opponent play its turns first
            if self.eval_vs_random {
                let mut i = 0;
                while i < self.active.len() {
                    let model_white = self.active[i].model_is_white.unwrap();
                    while !self.active[i].is_game_over()
                        && (self.active[i].pos.turn() == Color::White) != model_white
                        && (self.max_moves == 0 || self.active[i].n_moves < self.max_moves)
                    {
                        let moves = self.active[i].pos.legal_moves();
                        if moves.is_empty() {
                            break;
                        }
                        let pick = self.rng.gen_range(0..moves.len());
                        let mv = moves[pick].clone();
                        // Try to reuse child if present
                        let child_idx = {
                            let root = &self.active[i].arena[self.active[i].root_idx as usize];
                            let s = root.children_start as usize;
                            let l = root.children_len as usize;
                            (s..s + l)
                                .find(|&c| self.active[i].arena[c].mv.as_ref() == Some(&mv))
                                .map(|c| c as u32)
                        };
                        self.active[i].advance_move(&mv, child_idx);
                    }
                    let hit_cap = self.max_moves > 0 && self.active[i].n_moves >= self.max_moves;
                    if self.active[i].is_game_over() || hit_cap {
                        self.finalize_slot(i, hit_cap);
                        if i < self.active.len() {
                            continue;
                        }
                    } else {
                        i += 1;
                    }
                }
                if self.active.is_empty() {
                    return PyArray4::zeros(py, [0, 19, 8, 8], false);
                }
            }

            // Step MCTS in parallel across all active games using rayon!
            let n_sims = self.n_simulations;
            let c_puct = self.c_puct;
            let expl = self.exploration_noise;
            let alpha = self.dirichlet_alpha;
            let eps = self.dirichlet_epsilon;

            let slot_results: Vec<Option<(u32, Option<Vec<u32>>, (u64, u32, u32))>> =
                py.allow_threads(|| {
                    self.active
                        .par_iter_mut()
                        .map(|game| game.step_until_leaf(n_sims, c_puct, expl, alpha, eps))
                        .collect()
                });

            for (slot_idx, res) in slot_results.into_iter().enumerate() {
                if let Some((node_idx, path, key)) = res {
                    let u_idx = if let Some(&existing) = hash_to_unique.get(&key) {
                        existing
                    } else {
                        let id = unique_states.len() / STATE_SIZE;
                        let base = unique_states.len();
                        unique_states.resize(base + STATE_SIZE, 0.0);
                        let pos = self.active[slot_idx].arena[node_idx as usize]
                            .pos
                            .as_ref()
                            .unwrap();
                        write_board_state(pos, &mut unique_states[base..base + STATE_SIZE]);
                        hash_to_unique.insert(key, id);
                        id
                    };
                    self.pending.push(PendingEval {
                        slot_idx,
                        node_idx,
                        path,
                        unique_idx: u_idx,
                    });
                }
            }

            if !self.pending.is_empty() {
                let batch_len = unique_states.len() / STATE_SIZE;
                self.nn_batches += 1;
                self.nn_evals += batch_len;
                let arr = PyArray1::from_vec(py, unique_states);
                return arr.reshape([batch_len, 19, 8, 8]).unwrap();
            }

            // No pending NN evals: advance moves for any completed-budget games and loop
            self.advance_completed_moves();
        }
    }

    /// Advance all active games until each needs a GPU leaf evaluation, and also
    /// return packed legal move indices [B, max_legal] (int32) so the GPU can gather
    /// only legal moves (~150x smaller D2H PCIe transfer than full [B, 4672]).
    fn step_to_leaves_with_legal<'py>(
        &mut self,
        py: Python<'py>,
    ) -> (Bound<'py, PyArray4<f32>>, Bound<'py, PyArray2<i32>>) {
        let states_arr = self.step_to_leaves(py);
        let batch_len = states_arr.shape()[0];
        self.unique_legal_moves.clear();
        if batch_len == 0 {
            return (states_arr, PyArray2::zeros(py, [0, 1], false));
        }

        let (unique_moves, packed, max_legal) = py.allow_threads(|| {
            // Map each unique_idx -> first (slot_idx, node_idx)
            let mut rep_slots: Vec<Option<(usize, u32)>> = vec![None; batch_len];
            for req in &self.pending {
                if rep_slots[req.unique_idx].is_none() {
                    rep_slots[req.unique_idx] = Some((req.slot_idx, req.node_idx));
                }
            }

            // Compute legal moves for all unique leaves in parallel with rayon
            let active_ref = &self.active;
            let unique_moves: Vec<Vec<(Move, u16)>> = rep_slots
                .par_iter()
                .map(|opt| {
                    let (slot_idx, node_idx) = opt.unwrap();
                    let pos = active_ref[slot_idx].arena[node_idx as usize]
                        .pos
                        .as_ref()
                        .unwrap();
                    let moves = pos.legal_moves();
                    let mut vec = Vec::with_capacity(moves.len());
                    for mv in moves {
                        let idx = encode_move_shakmaty(&mv);
                        vec.push((mv, idx));
                    }
                    vec
                })
                .collect();

            let max_legal = unique_moves
                .iter()
                .map(|v| v.len())
                .max()
                .unwrap_or(1)
                .max(1);

            let mut packed = vec![0i32; batch_len * max_legal];
            for (u, moves) in unique_moves.iter().enumerate() {
                let row_off = u * max_legal;
                for (j, &(_, idx)) in moves.iter().enumerate() {
                    packed[row_off + j] = idx as i32;
                }
            }
            (unique_moves, packed, max_legal)
        });

        self.unique_legal_moves = unique_moves;
        let legal_arr = PyArray1::from_vec(py, packed)
            .reshape([batch_len, max_legal])
            .unwrap();
        (states_arr, legal_arr)
    }

    /// Apply GPU-gathered legal-move probabilities [B, max_legal] and values [B] in parallel.
    fn apply_gathered_evaluations(
        &mut self,
        py: Python<'_>,
        gathered_probs: PyReadonlyArray2<f32>,
        values: PyReadonlyArray1<f32>,
    ) -> PyResult<()> {
        let pol_view = gathered_probs.as_array();
        let val_view = values.as_array();
        let stride = pol_view.ncols();
        let pol_flat: Vec<f32> = pol_view.iter().copied().collect();
        let val_vec: Vec<f32> = val_view.iter().copied().collect();

        let pending = std::mem::take(&mut self.pending);
        let unique_moves = std::mem::take(&mut self.unique_legal_moves);

        let expl = self.exploration_noise;
        let alpha = self.dirichlet_alpha;
        let eps = self.dirichlet_epsilon;

        py.allow_threads(|| {
            // Map each slot_idx -> its pending request (at most 1 per slot)
            let mut slot_reqs: Vec<Option<PendingEval>> =
                (0..self.active.len()).map(|_| None).collect();
            for req in pending {
                let s = req.slot_idx;
                slot_reqs[s] = Some(req);
            }

            self.active
                .par_iter_mut()
                .zip(slot_reqs.into_par_iter())
                .for_each(|(game, opt_req)| {
                    if let Some(req) = opt_req {
                        let moves = &unique_moves[req.unique_idx];
                        let n_legal = moves.len();
                        let row_off = req.unique_idx * stride;
                        let probs_slice = &pol_flat[row_off..row_off + n_legal];
                        let value = val_vec[req.unique_idx];

                        game.expand_from_gathered(req.node_idx, moves, probs_slice, value);
                        match req.path {
                            None => {
                                let mut rng = game.rng.clone();
                                game.compute_root_priors(expl, alpha, eps, &mut rng);
                                game.rng = rng;
                            }
                            Some(path) => {
                                let node = &game.arena[req.node_idx as usize];
                                let eval = node.evaluation;
                                let turn_white = node.turn_white;
                                game.backup(&path, eval, turn_white);
                                game.sims_done += 1;
                            }
                        }
                    }
                });

            self.advance_completed_moves();
        });

        Ok(())
    }

    /// Apply GPU policy [B, 4672] and value [B] outputs, back up, and advance completed moves.
    fn apply_evaluations(
        &mut self,
        policies: PyReadonlyArray2<f32>,
        values: PyReadonlyArray1<f32>,
    ) -> PyResult<()> {
        let pol_view = policies.as_array();
        let val_view = values.as_array();

        let pending = std::mem::take(&mut self.pending);
        for req in pending {
            let row = pol_view.row(req.unique_idx);
            let pol_slice: Vec<f32> = match row.as_slice() {
                Some(s) => s.to_vec(),
                None => row.iter().copied().collect(),
            };
            let value = val_view[req.unique_idx];

            let game = &mut self.active[req.slot_idx];
            game.expand_from_policy(req.node_idx, &pol_slice, value);
            match req.path {
                None => {
                    game.compute_root_priors(
                        self.exploration_noise,
                        self.dirichlet_alpha,
                        self.dirichlet_epsilon,
                        &mut self.rng,
                    );
                }
                Some(path) => {
                    let node = &game.arena[req.node_idx as usize];
                    let eval = node.evaluation;
                    let turn_white = node.turn_white;
                    game.backup(&path, eval, turn_white);
                    game.sims_done += 1;
                }
            }
        }

        self.advance_completed_moves();
        Ok(())
    }

    /// Return completed self-play games and stats dict.
    fn take_results<'py>(&mut self, py: Python<'py>) -> PyResult<(PyObject, PyObject)> {
        let games = std::mem::take(&mut self.completed);
        let py_games = PyList::empty(py);

        let mut white_wins = 0usize;
        let mut black_wins = 0usize;
        let mut draws = 0usize;
        let mut capped_draws = 0usize;
        let mut total_positions = 0usize;

        for g in games {
            if g.white_result > 0.0 {
                white_wins += 1;
            } else if g.white_result < 0.0 {
                black_wins += 1;
            } else {
                draws += 1;
            }
            if g.terminated_by_cap {
                capped_draws += 1;
            }
            total_positions += g.n_moves;

            let states_arr = PyArray1::from_vec(py, g.states)
                .reshape([g.n_moves, 19, 8, 8])
                .unwrap();
            let pi_list = PyList::empty(py);
            for idx_vec in g.policy_indices {
                pi_list.append(PyArray1::from_vec(py, idx_vec))?;
            }
            let pp_list = PyList::empty(py);
            for prob_vec in g.policy_probs {
                pp_list.append(PyArray1::from_vec(py, prob_vec))?;
            }
            py_games.append((
                states_arr,
                pi_list,
                pp_list,
                g.white_result,
                g.n_moves,
                g.terminated_by_cap,
            ))?;
        }

        let stats = PyDict::new(py);
        if self.eval_vs_random {
            let total = (self.eval_wins + self.eval_draws + self.eval_losses).max(1) as f64;
            stats.set_item("wins", self.eval_wins)?;
            stats.set_item("draws", self.eval_draws)?;
            stats.set_item("losses", self.eval_losses)?;
            stats.set_item("win_rate", (self.eval_wins as f64) / total)?;
            stats.set_item(
                "score",
                (self.eval_wins as f64 + 0.5 * self.eval_draws as f64) / total,
            )?;
            stats.set_item("avg_moves", (self.eval_total_moves as f64) / total)?;
        } else {
            let n_completed = white_wins + black_wins + draws;
            stats.set_item("n_games", n_completed)?;
            stats.set_item("white_wins", white_wins)?;
            stats.set_item("black_wins", black_wins)?;
            stats.set_item("draws", draws)?;
            stats.set_item("capped_draws", capped_draws)?;
            stats.set_item(
                "decisive_rate",
                ((white_wins + black_wins) as f64) / (n_completed.max(1) as f64),
            )?;
            stats.set_item("total_positions", total_positions)?;
            stats.set_item(
                "avg_moves",
                (total_positions as f64) / (n_completed.max(1) as f64),
            )?;
            stats.set_item("nn_batches", self.nn_batches)?;
            stats.set_item(
                "avg_batch_size",
                (self.nn_evals as f64) / (self.nn_batches.max(1) as f64),
            )?;
        }

        Ok((py_games.into(), stats.into()))
    }
}

impl BatchedSelfPlayRunner {
    fn advance_completed_moves(&mut self) {
        let mut i = 0;
        while i < self.active.len() {
            let root_idx = self.active[i].root_idx;
            if !self.active[i].arena[root_idx as usize].is_expanded
                || self.active[i].sims_done < self.n_simulations
            {
                i += 1;
                continue;
            }

            if self.active[i].arena[root_idx as usize].children_len == 0 {
                self.finalize_slot(i, false);
                continue;
            }

            let temp = if self.eval_vs_random {
                0.0
            } else if self.active[i].n_moves < self.temp_decay_steps {
                self.temperature
            } else {
                self.temp_final
            };

            let (mv, child_idx) = self.active[i].select_move_with_temperature(temp, &mut self.rng);
            if !self.eval_vs_random {
                let (p_idx, p_prob) = self.active[i].extract_sparse_policy();
                let base = self.active[i].states.len();
                self.active[i].states.resize(base + STATE_SIZE, 0.0);
                let pos_clone = self.active[i].pos.clone();
                write_board_state(&pos_clone, &mut self.active[i].states[base..base + STATE_SIZE]);
                self.active[i].policy_indices.push(p_idx);
                self.active[i].policy_probs.push(p_prob);
            }

            self.active[i].advance_move(&mv, Some(child_idx));

            let hit_cap = self.max_moves > 0 && self.active[i].n_moves >= self.max_moves;
            if self.active[i].is_game_over() || hit_cap {
                self.finalize_slot(i, hit_cap);
            } else {
                i += 1;
            }
        }
    }

    fn finalize_slot(&mut self, slot_idx: usize, hit_cap: bool) {
        let finished = if self.games_spawned < self.total_games {
            let gid = self.games_spawned;
            self.games_spawned += 1;
            let color = if self.eval_vs_random {
                Some(gid < self.total_games / 2)
            } else {
                None
            };
            let gseed = self.base_seed ^ (gid as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            std::mem::replace(&mut self.active[slot_idx], ActiveGame::new(color, gseed))
        } else {
            self.active.swap_remove(slot_idx)
        };

        let white_res = finished.white_result();
        if self.eval_vs_random {
            let model_white = finished.model_is_white.unwrap();
            let model_res = if model_white { white_res } else { -white_res };
            if model_res > 0.0 {
                self.eval_wins += 1;
            } else if model_res < 0.0 {
                self.eval_losses += 1;
            } else {
                self.eval_draws += 1;
            }
            self.eval_total_moves += finished.n_moves;
        } else {
            let terminated_by_cap = hit_cap && !finished.is_game_over();
            self.completed.push(CompletedGame {
                states: finished.states,
                policy_indices: finished.policy_indices,
                policy_probs: finished.policy_probs,
                white_result: white_res,
                n_moves: finished.n_moves,
                terminated_by_cap,
            });
        }
    }
}

// ============================================================================
// PyO3 Exposed: RustBoard (for parity tests and direct Python usage)
// ============================================================================

#[pyclass]
pub struct RustBoard {
    pos: Chess,
    history_counts: FxHashMap<u64, u8>,
}

#[pymethods]
impl RustBoard {
    #[new]
    fn new() -> Self {
        let pos = Chess::default();
        let mut history_counts = FxHashMap::default();
        history_counts.insert(pos_hash(&pos), 1);
        Self {
            pos,
            history_counts,
        }
    }

    fn state<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f32>> {
        let mut buf = vec![0.0f32; STATE_SIZE];
        write_board_state(&self.pos, &mut buf);
        PyArray1::from_vec(py, buf).reshape([19, 8, 8]).unwrap()
    }

    fn legal_moves<'py>(&self, py: Python<'py>) -> PyResult<PyObject> {
        let list = PyList::empty(py);
        for mv in self.pos.legal_moves() {
            let (from_sq, to_sq, promo) = move_to_coords(&mv);
            let src = (from_sq / 8, from_sq % 8);
            if promo > 0 {
                list.append((src, (to_sq / 8, to_sq % 8, promo as usize)))?;
            } else {
                list.append((src, (to_sq / 8, to_sq % 8)))?;
            }
        }
        Ok(list.into())
    }

    #[pyo3(signature = (from_row, from_col, to_row, to_col, promo = None))]
    fn make_move(
        &mut self,
        from_row: usize,
        from_col: usize,
        to_row: usize,
        to_col: usize,
        promo: Option<u8>,
    ) -> bool {
        let want_from = from_row * 8 + from_col;
        let want_to = to_row * 8 + to_col;
        let want_promo = promo.unwrap_or(0);
        for mv in self.pos.legal_moves() {
            let (f, t, p) = move_to_coords(&mv);
            if f == want_from && t == want_to && p == want_promo {
                self.pos.play_unchecked(&mv);
                *self.history_counts.entry(pos_hash(&self.pos)).or_insert(0) += 1;
                return true;
            }
        }
        false
    }

    fn is_game_over(&self) -> bool {
        let h = pos_hash(&self.pos);
        let rep = *self.history_counts.get(&h).unwrap_or(&0);
        terminal_value_stm(&self.pos, rep).is_some()
    }

    #[pyo3(signature = (perspective_color = None))]
    fn game_result(&self, perspective_color: Option<u8>) -> Option<f32> {
        let h = pos_hash(&self.pos);
        let rep = *self.history_counts.get(&h).unwrap_or(&0);
        let stm_val = terminal_value_stm(&self.pos, rep)?;
        let turn_color = if self.pos.turn() == Color::White { 0 } else { 1 };
        let persp = perspective_color.unwrap_or(turn_color);
        if persp == turn_color {
            Some(stm_val)
        } else {
            Some(-stm_val)
        }
    }

    fn current_turn(&self) -> u8 {
        if self.pos.turn() == Color::White { 0 } else { 1 }
    }
}

#[pymodule]
fn chesszero_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<BatchedSelfPlayRunner>()?;
    m.add_class::<RustBoard>()?;
    Ok(())
}
