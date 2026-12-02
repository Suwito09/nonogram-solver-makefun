// Nonogram solver: line solving (exact DP) + probing + depth-first search.
// Grid cells: 0 unknown, 1 filled, 2 empty. Deterministic: all budgets are
// work-based (line solves / nodes), never time-based.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0, FILLED = 1, EMPTY = 2;
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------- line solver (forward/backward DP) ----------
let _L = 0, _K = 0;
let _fwd, _bwd, _noE, _noF, _canE, _fillMark;
function ensureScratch(L, K) {
  if (L > _L || K > _K) {
    _L = Math.max(L, _L); _K = Math.max(K, _K);
    _fwd = new Uint8Array((_K + 1) * (_L + 1));
    _bwd = new Uint8Array((_K + 1) * (_L + 2));
    _noE = new Int32Array(_L + 1);
    _noF = new Int32Array(_L + 1);
    _canE = new Uint8Array(_L);
    _fillMark = new Int32Array(_L + 1);
  }
}
// Solve one line exactly; writes forced values into `out`. False on contradiction.
function solveLine(line, clue, out) {
  const L = line.length, k = clue.length;
  ensureScratch(L, k);
  const W1 = L + 1, W2 = L + 2;
  for (let j = 1; j <= k; j++) _fwd[j * W1] = 0;
  for (let j = 0; j < k; j++) { _bwd[j * W2 + L] = 0; _bwd[j * W2 + L + 1] = 0; }
  for (let i = 0; i < L; i++) {
    _noE[i + 1] = _noE[i] + (line[i] === EMPTY ? 1 : 0);
    _noF[i + 1] = _noF[i] + (line[i] === FILLED ? 1 : 0);
  }
  for (let i = 0; i <= L; i++) _fwd[i] = _noF[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1, pbase = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (_fwd[base + i - 1] === 1 && line[i - 1] !== FILLED) ok = 1;
      const s = i - len;
      if (!ok && s >= 0 && _noE[i] - _noE[s] === 0) {
        if (j === 1) ok = _fwd[s] === 1 ? 1 : 0;
        else if (s >= 1 && line[s - 1] !== FILLED && _fwd[pbase + s - 1] === 1) ok = 1;
      }
      _fwd[base + i] = ok;
    }
  }
  if (_fwd[k * W1 + L] !== 1) return false;
  for (let i = 0; i <= L; i++) _bwd[k * W2 + i] = _noF[L] - _noF[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2, nbase = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && _bwd[base + i + 1] === 1) ok = 1;
      const e = i + len;
      if (!ok && e <= L && _noE[e] - _noE[i] === 0) {
        if (j === k - 1) ok = _bwd[k * W2 + e] === 1 ? 1 : 0;
        else if (e < L && line[e] !== FILLED && _bwd[nbase + e + 1] === 1) ok = 1;
      }
      _bwd[base + i] = ok;
    }
  }
  _canE.fill(0, 0, L); _fillMark.fill(0, 0, L + 1);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (_fwd[j * W1 + c] === 1 && _bwd[j * W2 + c + 1] === 1) { _canE[c] = 1; break; }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (_noE[s + len] - _noE[s] !== 0) continue;
      const left = j === 0 ? _fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && _fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? _bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && _bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      _fillMark[s]++; _fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += _fillMark[c];
    const f = run > 0, e = _canE[c] === 1;
    if (!f && !e) return false;
    out[c] = line[c] === FILLED ? FILLED : f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// ---------- propagation (reused buffers) ----------
let _pW = 0, _pH = 0;
let _rowDirty, _colDirty, _rowBuf, _rowOut, _colBuf, _colOut;
function ensurePropScratch(W, H) {
  if (W > _pW || H > _pH) {
    _pW = Math.max(W, _pW); _pH = Math.max(H, _pH);
    _rowDirty = new Uint8Array(_pH); _colDirty = new Uint8Array(_pW);
    _rowBuf = new Int8Array(_pW); _rowOut = new Int8Array(_pW);
    _colBuf = new Int8Array(_pH); _colOut = new Int8Array(_pH);
  }
}
// Line-solve to a fixpoint. opts: budget, changed (receives set cell indices),
// seedRow/seedCol (only these lines dirty at start). Returns {status, work}.
function propagate(puzzle, grid, opts = {}) {
  const { width: W, height: H, rows, cols } = puzzle;
  ensurePropScratch(W, H);
  const budget = opts.budget ?? Infinity;
  const changed = opts.changed || null;
  const rowDirty = _rowDirty, colDirty = _colDirty;
  rowDirty.fill(0, 0, H); colDirty.fill(0, 0, W);
  if (opts.seedRow !== undefined) { rowDirty[opts.seedRow] = 1; colDirty[opts.seedCol] = 1; }
  else { rowDirty.fill(1, 0, H); colDirty.fill(1, 0, W); }
  let work = 0;
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { _rowBuf[x] = grid[y * W + x]; if (!_rowBuf[x]) unk++; }
      if (!unk) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(_rowBuf.subarray(0, W), rows[y], _rowOut.subarray(0, W))) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (_rowOut[x] !== _rowBuf[x]) { grid[y * W + x] = _rowOut[x]; colDirty[x] = 1; more = true; if (changed) changed.push(y * W + x); }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { _colBuf[y] = grid[y * W + x]; if (!_colBuf[y]) unk++; }
      if (!unk) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(_colBuf.subarray(0, H), cols[x], _colOut.subarray(0, H))) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (_colOut[y] !== _colBuf[y]) { grid[y * W + x] = _colOut[y]; rowDirty[y] = 1; more = true; if (changed) changed.push(y * W + x); }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (!grid[i]) return { status: 'stuck', work };
  return { status: verify(puzzle, grid) ? 'solved' : 'contradiction', work };
}

function lineClueOf(cells) {
  const out = []; let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}
function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(lineClueOf(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(lineClueOf(col), cols[x])) return false;
  }
  return true;
}

// Marker array for intersecting changed-cell lists without allocating Sets.
let _seen = new Int32Array(0), _stamp = 0;
function ensureSeen(n) {
  if (n > _seen.length) _seen = new Int32Array(n);
}

// ---------- probing ----------
// Try each unknown cell both ways (row-major order); a value that contradicts is
// ruled out; cells both trials agree on are set. Modifies grid in place.
function probe(puzzle, grid, budget) {
  const { width: W } = puzzle;
  ensureSeen(grid.length);
  let work = 0;
  let r = propagate(puzzle, grid, { budget });
  work += r.work;
  if (r.status !== 'stuck') return { status: r.status, work };
  for (let moved = true; moved && work <= budget;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (work > budget) return { status: 'stuck', work };
      if (grid[cell] !== UNKNOWN) continue;
      const y = (cell / W) | 0, x = cell % W;
      const gA = grid.slice(); gA[cell] = FILLED;
      const chA = [];
      const a = propagate(puzzle, gA, { budget: budget - work, changed: chA, seedRow: y, seedCol: x });
      work += a.work;
      if (a.status === 'solved') { grid.set(gA); return { status: 'solved', work }; }
      const gB = grid.slice(); gB[cell] = EMPTY;
      const chB = [];
      const b = propagate(puzzle, gB, { budget: budget - work, changed: chB, seedRow: y, seedCol: x });
      work += b.work;
      if (work > budget) return { status: 'stuck', work };
      if (b.status === 'solved') { grid.set(gB); return { status: 'solved', work }; }
      if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', work };
      if (a.status === 'contradiction') { grid.set(gB); moved = true; }
      else if (b.status === 'contradiction') { grid.set(gA); moved = true; }
      else {
        _stamp++;
        for (const i of chB) _seen[i] = _stamp;
        let changed = false;
        for (const i of chA) {
          if (grid[i] === UNKNOWN && _seen[i] === _stamp && gA[i] === gB[i]) { grid[i] = gA[i]; changed = true; }
        }
        if (changed) {
          moved = true;
          const rr = propagate(puzzle, grid, { budget: budget - work });
          work += rr.work;
          if (rr.status !== 'stuck') return { status: rr.status, work };
        }
      }
    }
  }
  return { status: 'stuck', work };
}

// ---------- DFS ----------
// Branch cell: first unknown cell of the line (row or column) with fewest unknowns.
// Value order: FILLED first. Iterative (no recursion). Work-based budgets only.
function branchCell(puzzle, g) {
  const { width: W, height: H } = puzzle;
  let best = -1, bestN = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0, first = -1;
    for (let x = 0; x < W; x++) if (!g[y * W + x]) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestN) { bestN = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0, first = -1;
    for (let y = 0; y < H; y++) if (!g[y * W + x]) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestN) { bestN = n; best = first; }
  }
  return best;
}

function solvePuzzle(puzzle, budget) {
  const { width: W, height: H } = puzzle;
  const grid = new Int8Array(W * H);
  let work = 0;
  const pr = probe(puzzle, grid, budget.probe);
  work += pr.work;
  if (pr.status === 'solved') return { grid, solved: true, work };
  if (pr.status === 'contradiction') return { grid, solved: false, work };
  let nodes = 0;
  const stack = [{ g: grid, cell: -1, next: 0, settled: false, seed: null, depth: 0 }];
  while (stack.length) {
    const f = stack[stack.length - 1];
    if (nodes > budget.nodes || work > budget.work) return { grid: f.g, solved: false, work };
    if (!f.settled) {
      f.settled = true;
      const r = f.seed
        ? propagate(puzzle, f.g, { budget: budget.work - work, seedRow: f.seed.y, seedCol: f.seed.x })
        : propagate(puzzle, f.g, { budget: budget.work - work });
      work += r.work;
      if (r.status === 'solved') return { grid: f.g, solved: true, work };
      if (r.status === 'contradiction') { stack.pop(); continue; }
      // Shallow probing (medium puzzles only): probing near the root collapses
      // the search tree (fresh1-i006: 9 nodes vs 45,808 without it). Capped
      // per node so a stubborn puzzle cannot burn the whole run.
      if (budget.probeDepth > 0 && f.depth <= budget.probeDepth) {
        const p2 = probe(puzzle, f.g, Math.min(budget.probeNode, budget.work - work));
        work += p2.work;
        if (p2.status === 'solved') return { grid: f.g, solved: true, work };
        if (p2.status === 'contradiction') { stack.pop(); continue; }
      }
      f.cell = branchCell(puzzle, f.g);
      if (f.cell < 0) { stack.pop(); continue; }
      f.next = 0;
    }
    if (f.next >= 2) { stack.pop(); continue; }
    const v = f.next++ === 0 ? FILLED : EMPTY;
    const gg = f.g.slice(); gg[f.cell] = v;
    nodes++;
    stack.push({ g: gg, cell: -1, next: 0, settled: false, seed: { y: (f.cell / W) | 0, x: f.cell % W }, depth: f.depth + 1 });
  }
  return { grid, solved: false, work };
}

// ---------- belief propagation (for big puzzles) ----------
// Weighted placement DP: marginal probability that each cell of a line is
// filled, given per-cell log-odds weights w (clamped to +-8 so exp() cannot
// overflow). Verified against brute-force enumeration on random lines.
// Used only by the BP decimation below; the exact solver above stays separate.
function lineMarginals(L, clue, w) {
  const k = clue.length;
  const ew = new Float64Array(L);
  for (let i = 0; i < L; i++) ew[i] = Math.exp(Math.max(-8, Math.min(8, w[i])));
  const fwd = Array.from({ length: k + 1 }, () => new Float64Array(L + 1));
  const bwd = Array.from({ length: k + 1 }, () => new Float64Array(L + 2));
  fwd[0][0] = 1;
  for (let i = 1; i <= L; i++) fwd[0][i] = 1;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 0; i <= L; i++) {
      let v = i > 0 ? fwd[j][i - 1] : 0;
      if (i >= len) {
        let prod = 1;
        for (let t = i - len; t < i; t++) prod *= ew[t];
        const prev = i - len - 1 >= 0 ? fwd[j - 1][i - len - 1] : (j === 1 && i - len === 0 ? 1 : 0);
        v += prod * prev;
      }
      fwd[j][i] = v;
    }
  }
  for (let i = 0; i <= L; i++) bwd[k][i] = 1;
  bwd[k][L + 1] = 1;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L; i >= 0; i--) {
      let v = i < L ? bwd[j][i + 1] : 0;
      if (i + len <= L) {
        let prod = 1;
        for (let t = i; t < i + len; t++) prod *= ew[t];
        const after = i + len + 1 <= L ? bwd[j + 1][i + len + 1] : (j === k - 1 && i + len === L ? 1 : 0);
        v += prod * after;
      }
      bwd[j][i] = v;
    }
  }
  const Z = fwd[k][L];
  if (Z <= 0 || !isFinite(Z)) return null;
  const marg = new Float64Array(L);
  for (let i = 0; i < L; i++) {
    let num = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = Math.max(0, i - len + 1); s <= Math.min(i, L - len); s++) {
        if (s + len - 1 < i || s > i) continue;
        let prod = 1;
        for (let t = s; t < s + len; t++) prod *= ew[t];
        const before = s - 1 >= 0 ? fwd[j][s - 1] : (j === 0 && s === 0 ? 1 : 0);
        const after = s + len + 1 <= L ? bwd[j + 1][s + len + 1] : (j === k - 1 && s + len === L ? 1 : 0);
        num += prod * before * after;
      }
    }
    marg[i] = num / Z;
  }
  return marg;
}
const _clamp8 = (v) => Math.max(-8, Math.min(8, v));
// Loopy belief propagation with cavity messages: the row factor's message to a
// cell excludes that cell's own column message (and vice versa). Without this
// the beliefs go confidently wrong. Fixed cells enter as +-8 weights.
// Returns per-cell marginal probability of FILLED. Deterministic.
function runBP(puzzle, grid, iters, damp) {
  const { width: W, height: H, rows, cols } = puzzle;
  let rowMsg = new Float64Array(W * H);
  let colMsg = new Float64Array(W * H);
  for (let it = 0; it < iters; it++) {
    const newRow = new Float64Array(W * H);
    for (let y = 0; y < H; y++) {
      const w = new Float64Array(W);
      for (let x = 0; x < W; x++) {
        const c = y * W + x;
        w[x] = grid[c] === FILLED ? 8 : grid[c] === EMPTY ? -8 : _clamp8(colMsg[c]);
      }
      const m = lineMarginals(W, rows[y], w);
      if (!m) continue;
      for (let x = 0; x < W; x++) {
        const c = y * W + x;
        if (grid[c]) { newRow[c] = grid[c] === FILLED ? 8 : -8; continue; }
        const pr = Math.max(1e-6, Math.min(1 - 1e-6, m[x]));
        newRow[c] = _clamp8(Math.log(pr / (1 - pr)) - colMsg[c]);
      }
    }
    const newCol = new Float64Array(W * H);
    for (let x = 0; x < W; x++) {
      const w = new Float64Array(H);
      for (let y = 0; y < H; y++) {
        const c = y * W + x;
        w[y] = grid[c] === FILLED ? 8 : grid[c] === EMPTY ? -8 : _clamp8(rowMsg[c]);
      }
      const m = lineMarginals(H, cols[x], w);
      if (!m) continue;
      for (let y = 0; y < H; y++) {
        const c = y * W + x;
        if (grid[c]) { newCol[c] = grid[c] === FILLED ? 8 : -8; continue; }
        const pr = Math.max(1e-6, Math.min(1 - 1e-6, m[y]));
        newCol[c] = _clamp8(Math.log(pr / (1 - pr)) - rowMsg[c]);
      }
    }
    for (let i = 0; i < W * H; i++) {
      rowMsg[i] = (1 - damp) * rowMsg[i] + damp * newRow[i];
      colMsg[i] = (1 - damp) * colMsg[i] + damp * newCol[i];
    }
  }
  const marg = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) {
    const lo = Math.max(-30, Math.min(30, rowMsg[i] + colMsg[i]));
    marg[i] = 1 / (1 + Math.exp(-lo));
  }
  return marg;
}
// DFS starting from a partially filled grid (the decimated one). Same cheap
// branching as solvePuzzle, plus shallow probing.
function dfsFrom(puzzle, startGrid, budget) {
  const { width: W, height: H } = puzzle;
  let nodes = 0, work = 0;
  const stack = [{ g: startGrid.slice(), cell: -1, next: 0, settled: false, seed: null, depth: 0 }];
  while (stack.length) {
    const f = stack[stack.length - 1];
    if (nodes > budget.nodes || work > budget.work) return { grid: f.g, solved: false, work };
    if (!f.settled) {
      f.settled = true;
      const r = f.seed
        ? propagate(puzzle, f.g, { budget: budget.work - work, seedRow: f.seed.y, seedCol: f.seed.x })
        : propagate(puzzle, f.g, { budget: budget.work - work });
      work += r.work;
      if (r.status === 'solved') return { grid: f.g, solved: true, work };
      if (r.status === 'contradiction') { stack.pop(); continue; }
      if (budget.probeDepth > 0 && f.depth <= budget.probeDepth) {
        const p2 = probe(puzzle, f.g, Math.min(budget.probeNode, budget.work - work));
        work += p2.work;
        if (p2.status === 'solved') return { grid: f.g, solved: true, work };
        if (p2.status === 'contradiction') { stack.pop(); continue; }
      }
      f.cell = branchCell(puzzle, f.g);
      if (f.cell < 0) { stack.pop(); continue; }
      f.next = 0;
    }
    if (f.next >= 2) { stack.pop(); continue; }
    const v = f.next++ === 0 ? FILLED : EMPTY;
    const gg = f.g.slice(); gg[f.cell] = v;
    nodes++;
    stack.push({ g: gg, cell: -1, next: 0, settled: false, seed: { y: (f.cell / W) | 0, x: f.cell % W }, depth: f.depth + 1 });
  }
  return { grid: startGrid, solved: false, work };
}
// Big-puzzle solver: BP decimation (fix only extreme-confidence cells,
// |p-0.5| > 0.49, in small batches of 100, re-running BP after each batch),
// then DFS on the few hundred cells that remain. A batch that contradicts is
// reverted and the batch size halved once; if that still contradicts, fall
// back to the plain solver on the empty grid.
function solveBig(puzzle, fallbackBudget) {
  const { width: W, height: H } = puzzle;
  const decimate = (K) => {
    const grid = new Int8Array(W * H);
    let rounds = 0;
    while (rounds < 100) {
      rounds++;
      const r = propagate(puzzle, grid, { budget: 1000000 });
      if (r.status === 'solved') return { grid, status: 'solved' };
      if (r.status === 'contradiction') return { grid, status: 'contradiction' };
      const marg = runBP(puzzle, grid, 15, 0.5);
      const cells = [];
      for (let i = 0; i < W * H; i++) {
        if (!grid[i] && Math.abs(marg[i] - 0.5) > 0.49) cells.push([Math.abs(marg[i] - 0.5), i, marg[i]]);
      }
      cells.sort((a, b) => b[0] - a[0]);
      if (!cells.length) return { grid, status: 'stuck' };
      for (const [, i, m] of cells.slice(0, K)) grid[i] = m > 0.5 ? FILLED : EMPTY;
    }
    return { grid, status: 'stuck' };
  };
  let d = decimate(100);
  if (d.status === 'contradiction') d = decimate(50);
  if (d.status === 'solved') return { grid: d.grid, solved: true, work: 0 };
  if (d.status === 'contradiction') return solvePuzzle(puzzle, fallbackBudget);
  const dfsBudget = { nodes: 8000, work: 250000, probeDepth: 2, probeNode: 100000 };
  const r = dfsFrom(puzzle, d.grid, dfsBudget);
  if (r.solved) return { grid: r.grid, solved: true, work: r.work };
  return { grid: d.grid, solved: false, work: r.work };
}

// ---------- I/O ----------
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width, height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

for (const id of readdirSync(I).sort()) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const cells = puzzle.width * puzzle.height;
  // Budgets scale with size; the whole set must stay well under 60 s.
  // Big puzzles (>=3000 cells): line solving + root probe barely move them and
  // probing never pays; keep a small budget and answer a valid grid fast.
  // Medium puzzles (1200-3000 cells): shallow probing near the DFS root is the
  // difference between solving and not; give it a per-node probe budget.
  // Small puzzles: root probe + cheap DFS solves them in milliseconds.
  const budget = cells >= 3000
    ? { probe: 150000, nodes: 1500, work: 300000, probeDepth: 0, probeNode: 0 }
    : cells >= 1200
      ? { probe: 200000, nodes: 3000, work: 400000, probeDepth: 10, probeNode: 120000 }
      : { probe: 200000, nodes: 20000, work: 1000000, probeDepth: 0, probeNode: 0 };
  const { grid } = cells >= 3000 ? solveBig(puzzle, budget) : solvePuzzle(puzzle, budget);
  const rows = [];
  for (let y = 0; y < puzzle.height; y++) {
    let s = '';
    for (let x = 0; x < puzzle.width; x++) s += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    rows.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
