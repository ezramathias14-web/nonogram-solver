// Nonogram solver for make.fun bounty nonogram-solver-01-run-20261202.
// One file, no dependencies, deterministic: every limit is a work count
// (line solves / search nodes), never the wall clock, so two runs agree.
// Strategy: exact line DP propagation to a fixed point, full probing,
// then deterministic DFS whose branch cell is chosen by line-placement
// marginals. Large puzzles (over 2500 cells) instead use loopy belief
// propagation: each row/column is a factor whose messages are its
// placement marginals under the other direction's log-odds (log-space
// forward-backward DP, cavity-corrected, damped). The most confident
// cells (|combined logit| >= 8) are decimated with exact propagation
// after each fix (a fix that contradicts is flipped, which is sound);
// a probe consistency check then guards the result, and if decimation
// ever poisons the grid the solver rewinds to an earlier round snapshot
// and re-decimates with the suspect cells blocked. DFS is the fallback.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Clue = number[];
interface Puzzle { width: number; height: number; rows: Clue[]; cols: Clue[] }

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): Clue => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width: width!, height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

// Does a fully determined line match its clue exactly?
function lineMatches(line: Int8Array, clue: Clue): boolean {
  let bi = 0;
  let run = 0;
  for (let c = 0; c < line.length; c++) {
    if (line[c] === FILLED) run++;
    else if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
      run = 0;
    }
  }
  if (run > 0) {
    if (bi >= clue.length || clue[bi] !== run) return false;
    bi++;
  }
  return bi === clue.length;
}

// Solve one line exactly. `line` is read, `out` receives the forced cells
// (UNKNOWN where the line's placements disagree). `marg` receives, for
// every cell, the fraction of placements that fill it (0..1). Returns
// false when no placement fits the line.
function solveLine(line: Int8Array, clue: Clue, out: Int8Array, marg: Float64Array): boolean {
  const L = line.length;
  const k = clue.length;
  const emptyBefore = new Int32Array(L + 1);
  const filledBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b]! - emptyBefore[a]! === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b]! - filledBefore[a]! === 0;
  // fwd[j*(L+1)+i]: ways to place blocks 0..j-1 in [0,i). bwd[j*(L+2)+i]: ways for blocks j..k-1 in [i,L).
  const W1 = L + 1;
  const fwd = new Float64Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let w = fwd[j * W1 + i - 1]! * (line[i - 1] === FILLED ? 0 : 1);
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        const left = j === 1 ? fwd[s]! : (s >= 1 && line[s - 1] !== FILLED ? fwd[(j - 1) * W1 + s - 1]! : 0);
        w += left;
      }
      fwd[j * W1 + i] = w;
    }
  }
  const total = fwd[k * W1 + L]!;
  if (total === 0) return false;
  const W2 = L + 2;
  const bwd = new Float64Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let w = (line[i] !== FILLED ? bwd[j * W2 + i + 1]! : 0);
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        const right = j === k - 1 ? bwd[k * W2 + e]! : (e < L && line[e] !== FILLED ? bwd[(j + 1) * W2 + e + 1]! : 0);
        w += right;
      }
      bwd[j * W2 + i] = w;
    }
  }
  // Reachability (exact, boolean) for forced cells; counts for marginals.
  const fwdOk = new Uint8Array((k + 1) * W1);
  const bwdOk = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) fwdOk[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let ok = fwdOk[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        ok = j === 1 ? fwdOk[s] === 1 : (s >= 1 && line[s - 1] !== FILLED && fwdOk[(j - 1) * W1 + s - 1] === 1);
      }
      fwdOk[j * W1 + i] = ok ? 1 : 0;
    }
  }
  for (let i = 0; i <= L; i++) bwdOk[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwdOk[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        ok = j === k - 1 ? bwdOk[k * W2 + e] === 1 : (e < L && line[e] !== FILLED && bwdOk[(j + 1) * W2 + e + 1] === 1);
      }
      bwdOk[j * W2 + i] = ok ? 1 : 0;
    }
  }
  const canEmpty = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwdOk[j * W1 + c] === 1 && bwdOk[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  const fillWays = new Float64Array(L);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s]! : (s >= 1 && line[s - 1] !== FILLED ? fwd[j * W1 + s - 1]! : 0);
      if (left === 0) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e]! : (e < L && line[e] !== FILLED ? bwd[(j + 1) * W2 + e + 1]! : 0);
      if (right === 0) continue;
      const w = left * right;
      for (let c = s; c < e; c++) fillWays[c]! += w;
    }
  }
  for (let c = 0; c < L; c++) {
    const p = fillWays[c]! / total;
    marg[c] = p;
    if (line[c] === FILLED) { out[c] = FILLED; continue; }
    const canFill = p > 0;
    const canE = canEmpty[c] === 1;
    if (!canFill && !canE) return false;
    out[c] = canFill && canE ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return true;
}

// ---------- Loopy belief propagation (line factors) ----------
// log(a+b) for log-space values; -Infinity-safe.
function logaddexp(a: number, b: number): number {
  if (a === -Infinity) return b;
  if (b === -Infinity) return a;
  const m = a > b ? a : b;
  const d = a > b ? b - a : a - b; // <= 0
  return m + Math.log1p(Math.exp(d));
}
const CLAMP = 30;
// Reusable scratch for the BP line DP (grows to the largest line seen).
const bpScratch: { Lf: Float64Array; Lb: Float64Array; S: Float64Array; logFill: Float64Array; cap: number } =
  { Lf: new Float64Array(0), Lb: new Float64Array(0), S: new Float64Array(0), logFill: new Float64Array(0), cap: 0 };
function bpScratchFor(L: number, k: number): void {
  const need = (k + 1) * (L + 2);
  if (bpScratch.cap < need || bpScratch.S.length < L + 1 || bpScratch.logFill.length < L) {
    const cap = Math.max(need, 4096);
    bpScratch.Lf = new Float64Array(cap);
    bpScratch.Lb = new Float64Array(cap);
    bpScratch.S = new Float64Array(Math.max(L + 1, 128));
    bpScratch.logFill = new Float64Array(Math.max(L, 128));
    bpScratch.cap = cap;
  }
}

// Factor-to-variable messages for one line under loopy BP.
// `line` holds current values, `clue` the blocks, `lam` the incoming
// log-odds per cell from the OTHER direction (0 for fixed cells; fixed
// cells are enforced as hard constraints). `out` receives, per cell, the
// log-odds that the cell is filled under this line's placement
// distribution tilted by `lam`, with the cell's own incoming message
// subtracted (cavity correction), clamped to [-CLAMP, CLAMP].
// Returns false when no placement fits the line.
function bpLineMessages(line: Int8Array, clue: Clue, lam: Float64Array, out: Float64Array): boolean {
  const L = line.length;
  const k = clue.length;
  bpScratchFor(L, k);
  const { Lf, Lb, S, logFill } = bpScratch;
  const W1 = L + 1;
  const W2 = L + 2;
  S[0] = 0;
  for (let i = 0; i < L; i++) S[i + 1] = S[i] + lam[i]!;
  const emptyBefore = new Int32Array(L + 1);
  const filledBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b]! - emptyBefore[a]! === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b]! - filledBefore[a]! === 0;
  // Forward log-weights: Lf[j*(L+1)+i] = log weight of blocks 0..j-1 in [0,i).
  // (Scratch is reused across calls, so every entry read below is written here.)
  for (let i = 0; i <= L; i++) Lf[i] = noFilled(0, i) ? 0 : -Infinity;
  for (let j = 1; j <= k; j++) Lf[j * W1] = -Infinity;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let best = -Infinity;
      if (line[i - 1] !== FILLED) best = Lf[j * W1 + i - 1]!;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        const left = j === 1 ? Lf[s]! : (s >= 1 && line[s - 1] !== FILLED ? Lf[(j - 1) * W1 + s - 1]! : -Infinity);
        if (left > -Infinity) best = logaddexp(best, left + (S[i]! - S[s]!));
      }
      Lf[j * W1 + i] = best;
    }
  }
  const logZ = Lf[k * W1 + L]!;
  if (logZ === -Infinity) return false;
  // Backward log-weights: Lb[j*(L+2)+i] = log weight of blocks j..k-1 in [i,L).
  for (let i = 0; i <= L; i++) Lb[k * W2 + i] = noFilled(i, L) ? 0 : -Infinity;
  for (let j = 0; j < k; j++) Lb[j * W2 + L] = -Infinity;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let best = -Infinity;
      if (line[i] !== FILLED) best = Lb[j * W2 + i + 1]!;
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        const right = j === k - 1 ? Lb[k * W2 + e]! : (e < L && line[e] !== FILLED ? Lb[(j + 1) * W2 + e + 1]! : -Infinity);
        if (right > -Infinity) best = logaddexp(best, right + (S[e]! - S[i]!));
      }
      Lb[j * W2 + i] = best;
    }
  }
  // Marginals: log P(cell c filled).
  for (let c = 0; c < L; c++) logFill[c] = -Infinity;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const e = s + len;
      const left = j === 0 ? Lf[s]! : (s >= 1 && line[s - 1] !== FILLED ? Lf[j * W1 + s - 1]! : -Infinity);
      if (left === -Infinity) continue;
      const right = j === k - 1 ? Lb[k * W2 + e]! : (e < L && line[e] !== FILLED ? Lb[(j + 1) * W2 + e + 1]! : -Infinity);
      if (right === -Infinity) continue;
      const t = left + (S[e]! - S[s]!) + right;
      for (let c = s; c < e; c++) logFill[c] = logaddexp(logFill[c]!, t);
    }
  }
  for (let c = 0; c < L; c++) {
    if (line[c] !== UNKNOWN) { out[c] = 0; continue; }
    const lf = logFill[c]!;
    if (lf === -Infinity) { out[c] = -CLAMP; continue; }
    const pFill = Math.exp(lf - logZ);
    if (!(pFill > 0)) { out[c] = -CLAMP; continue; }
    if (pFill >= 1) { out[c] = CLAMP; continue; }
    let m = Math.log(pFill / (1 - pFill)) - lam[c]!;
    if (m > CLAMP) m = CLAMP;
    if (m < -CLAMP) m = -CLAMP;
    out[c] = m;
  }
  return true;
}

// One BP sweep over all lines: rows use the column messages as incoming
// log-odds and vice versa, with damping. `work` counts line DPs.
function bpSweep(p: Puzzle, grid: Int8Array, rowMsg: Float64Array, colMsg: Float64Array, iters: number, damp: number, work: { n: number }): void {
  const W = p.width, H = p.height;
  const M = Math.max(W, H);
  const line = new Int8Array(M);
  const lam = new Float64Array(M);
  const out = new Float64Array(M);
  for (let it = 0; it < iters; it++) {
    for (let y = 0; y < H; y++) {
      let unk = false;
      for (let x = 0; x < W; x++) { line[x] = grid[y * W + x]!; if (line[x] === UNKNOWN) unk = true; }
      if (!unk) continue;
      for (let x = 0; x < W; x++) lam[x] = grid[y * W + x]! === UNKNOWN ? colMsg[y * W + x]! : 0;
      if (!bpLineMessages(line.subarray(0, W), p.rows[y]!, lam.subarray(0, W), out.subarray(0, W))) continue;
      for (let x = 0; x < W; x++) { const i = y * W + x; rowMsg[i] = rowMsg[i]! * (1 - damp) + out[x]! * damp; }
      work.n++;
    }
    for (let x = 0; x < W; x++) {
      let unk = false;
      for (let y = 0; y < H; y++) { line[y] = grid[y * W + x]!; if (line[y] === UNKNOWN) unk = true; }
      if (!unk) continue;
      for (let y = 0; y < H; y++) lam[y] = grid[y * W + x]! === UNKNOWN ? rowMsg[y * W + x]! : 0;
      if (!bpLineMessages(line.subarray(0, H), p.cols[x]!, lam.subarray(0, H), out.subarray(0, H))) continue;
      for (let y = 0; y < H; y++) { const i = y * W + x; colMsg[i] = colMsg[i]! * (1 - damp) + out[y]! * damp; }
      work.n++;
    }
  }
}

function unkCount(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}
function maxLogit(rowMsg: Float64Array, colMsg: Float64Array, grid: Int8Array): number {
  let m = 0;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const a = Math.abs(rowMsg[i]! + colMsg[i]!);
    if (a > m) m = a;
  }
  return m;
}

class Solver {
  work = 0; // line solves spent, the deterministic budget unit
  budget: number;
  constructor(budget: number) { this.budget = budget; }

  // Line propagation to a fixed point, in place. Starts from the dirty
  // lines given (all of them by default), so a trial only re-solves the
  // lines its cell can affect. Returns 'solved' | 'stuck' | 'contradiction'.
  lineSolve(p: Puzzle, grid: Int8Array, dirtyRows?: Uint8Array, dirtyCols?: Uint8Array): string {
    const W = p.width, H = p.height;
    const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
    const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
    const rowBuf = new Int8Array(W);
    const rowOut = new Int8Array(W);
    const rowMarg = new Float64Array(W);
    const colBuf = new Int8Array(H);
    const colOut = new Int8Array(H);
    const colMarg = new Float64Array(H);
    for (let more = true; more;) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unk = 0;
        for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]!; if (rowBuf[x] === UNKNOWN) unk++; }
        // A fully determined line must still be verified against its clue:
        // its cells may have been fixed by guesses (decimation / DFS), not
        // by this line's own solving, so skipping it would accept a grid
        // that violates the clue.
        if (unk === 0) {
          if (!lineMatches(rowBuf, p.rows[y]!)) return 'contradiction';
          continue;
        }
        if (++this.work > this.budget) return 'stuck';
        if (!solveLine(rowBuf, p.rows[y]!, rowOut, rowMarg)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]!; colDirty[x] = 1; more = true; }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unk = 0;
        for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]!; if (colBuf[y] === UNKNOWN) unk++; }
        if (unk === 0) {
          if (!lineMatches(colBuf, p.cols[x]!)) return 'contradiction';
          continue;
        }
        if (++this.work > this.budget) return 'stuck';
        if (!solveLine(colBuf, p.cols[x]!, colOut, colMarg)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]!; rowDirty[y] = 1; more = true; }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return 'solved';
  }

  private trial(p: Puzzle, grid: Int8Array, cell: number, value: number): { grid: Int8Array; status: string } {
    const g = grid.slice();
    g[cell] = value;
    const W = p.width, H = p.height;
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    dr[(cell / W) | 0] = 1;
    dc[cell % W] = 1;
    const status = this.lineSolve(p, g, dr, dc);
    return { grid: g, status };
  }

  // Full probing: try every unknown cell both ways; a contradicting value
  // is ruled out, and cells both trials agree on are set. Repeats until a
  // full pass changes nothing. In place. Returns status.
  probe(p: Puzzle, grid: Int8Array): string {
    let r = this.lineSolve(p, grid);
    if (r !== 'stuck' || this.work > this.budget) return r;
    for (let moved = true; moved;) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.work > this.budget) return 'stuck';
        const a = this.trial(p, grid, cell, FILLED);
        if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
        const b = this.trial(p, grid, cell, EMPTY);
        if (this.work > this.budget) return 'stuck';
        if (b.status === 'solved' && a.status === 'contradiction') { grid.set(b.grid); return 'solved'; }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        let changed = false;
        if (a.status === 'contradiction') { grid.set(b.grid); changed = true; }
        else if (b.status === 'contradiction') { grid.set(a.grid); changed = true; }
        else {
          const dr = new Uint8Array(p.height);
          const dc = new Uint8Array(p.width);
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i]!; changed = true;
              dr[(i / p.width) | 0] = 1; dc[i % p.width] = 1;
            }
          }
          if (changed) {
            const s = this.lineSolve(p, grid, dr, dc);
            if (s !== 'stuck') return s;
          }
        }
        if (changed) moved = true;
      }
    }
    return 'stuck';
  }

  // Marginal-guided branch cell: for every unknown cell combine its row
  // and column fill probabilities (naive-Bayes), pick the one closest to 1/2.
  private branchCell(p: Puzzle, grid: Int8Array): { cell: number; pFill: number } {
    const W = p.width, H = p.height;
    const rowP = new Float64Array(W * H);
    const colP = new Float64Array(W * H);
    const buf = new Int8Array(Math.max(W, H));
    const out = new Int8Array(Math.max(W, H));
    const marg = new Float64Array(Math.max(W, H));
    for (let y = 0; y < H; y++) {
      let unk = false;
      for (let x = 0; x < W; x++) { buf[x] = grid[y * W + x]!; if (buf[x] === UNKNOWN) unk = true; }
      if (!unk) continue;
      this.work++;
      if (!solveLine(buf.subarray(0, W), p.rows[y]!, out.subarray(0, W), marg.subarray(0, W))) continue;
      for (let x = 0; x < W; x++) rowP[y * W + x] = marg[x]!;
    }
    for (let x = 0; x < W; x++) {
      let unk = false;
      for (let y = 0; y < H; y++) { buf[y] = grid[y * W + x]!; if (buf[y] === UNKNOWN) unk = true; }
      if (!unk) continue;
      this.work++;
      if (!solveLine(buf.subarray(0, H), p.cols[x]!, out.subarray(0, H), marg.subarray(0, H))) continue;
      for (let y = 0; y < H; y++) colP[y * W + x] = marg[y]!;
    }
    let best = -1;
    let bestScore = Infinity;
    let bestP = 0.5;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const pr = rowP[i]!;
      const pc = colP[i]!;
      const num = pr * pc;
      const den = num + (1 - pr) * (1 - pc);
      const pc2 = den > 0 ? num / den : 0.5;
      const score = Math.abs(pc2 - 0.5);
      if (score < bestScore) { bestScore = score; best = i; bestP = pc2; }
    }
    return { cell: best, pFill: bestP };
  }

  // DFS from a given (possibly partial) grid: line propagation +
  // marginal-guided branching. No probing here: on large puzzles probing
  // burns the whole budget for a handful of cells.
  private dfs(grid: Int8Array, p: Puzzle): Int8Array | null {
    const self = this;
    const visit = (g: Int8Array): Int8Array | null => {
      if (self.work > self.budget) return null;
      const status = self.lineSolve(p, g);
      if (status === 'solved') return g;
      if (status !== 'stuck' || self.work > self.budget) return null;
      const { cell, pFill } = self.branchCell(p, g);
      if (cell < 0) return null;
      const order = pFill >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
      for (const v of order) {
        const g2 = g.slice();
        g2[cell] = v;
        const r = visit(g2);
        if (r) return r;
        if (self.work > self.budget) return null;
      }
      return null;
    };
    return visit(grid);
  }

  // BP + decimation rounds on `grid` (mutating it). Returns 'solved' when
  // a fix completes the grid, 'stalled' when no confident cells remain or
  // a round is poisoned, 'budget' when the work budget runs out.
  // `snapshots`, when given, collects the grid at the start of each round
  // (for rewind recovery); `roundFixed`, when given, collects in parallel
  // the cells each round fixed directly by decimation (not by propagation).
  // `blocked` cells are never fixed directly by decimation (propagation
  // may still determine them). BP messages are warm-started across rounds.
  // Every limit is a work count, so two runs agree.
  private decimate(p: Puzzle, grid: Int8Array, rowMsg: Float64Array, colMsg: Float64Array, thresh: number, batch: number, maxRounds: number, snapshots: Int8Array[] | null, roundFixed: number[][] | null, blocked: Uint8Array | null): string {
    const W = p.width, H = p.height;
    const bpWork = { n: 0 };
    for (let round = 0; round < maxRounds; round++) {
      if (this.work > this.budget) return 'budget';
      if (snapshots) snapshots.push(grid.slice());
      if (roundFixed) roundFixed.push([]);
      bpSweep(p, grid, rowMsg, colMsg, round === 0 ? 20 : 8, 0.5, bpWork);
      this.work += bpWork.n; bpWork.n = 0;
      const cands: { cell: number; logit: number }[] = [];
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== UNKNOWN) continue;
        if (blocked && blocked[i]) continue;
        const logit = rowMsg[i]! + colMsg[i]!;
        if (Math.abs(logit) >= thresh) cands.push({ cell: i, logit });
      }
      if (cands.length === 0) { if (DEBUG) console.error(`  round ${round}: unk=${unkCount(grid)} maxLogit=${maxLogit(rowMsg, colMsg, grid).toFixed(2)} no candidates, break`); return 'stalled'; }
      if (DEBUG) console.error(`  round ${round}: unk=${unkCount(grid)} cands=${cands.length} maxLogit=${maxLogit(rowMsg, colMsg, grid).toFixed(2)} work=${this.work}`);
      cands.sort((a, b) => Math.abs(b.logit) - Math.abs(a.logit) || a.cell - b.cell);
      // Fix the batch one cell at a time with propagation after each fix.
      // A fix that contradicts is flipped (sound: the other value is then
      // forced). If the flip contradicts too, the grid was already
      // inconsistent before this cell: restore the round-start snapshot
      // and retry the round with a tiny batch.
      const roundStart = grid.slice();
      let batchSize = Math.min(batch, cands.length);
      let poisoned = false;
      for (let attempt = 0; attempt < 2 && !poisoned; attempt++) {
        let progressed = false;
        let budgetHit = false;
        for (const { cell, logit } of cands.slice(0, batchSize)) {
          if (grid[cell] !== UNKNOWN) continue; // fixed by propagation meanwhile
          if (this.work > this.budget) { budgetHit = true; break; }
          const want = logit > 0 ? FILLED : EMPTY;
          const before = grid.slice();
          grid[cell] = want;
          const dr = new Uint8Array(H);
          const dc = new Uint8Array(W);
          dr[(cell / W) | 0] = 1;
          dc[cell % W] = 1;
          let s = this.lineSolve(p, grid, dr, dc);
          if (s === 'solved') return 'solved';
          if (s === 'contradiction') {
            grid.set(before);
            grid[cell] = want === FILLED ? EMPTY : FILLED;
            const dr2 = new Uint8Array(H);
            const dc2 = new Uint8Array(W);
            dr2[(cell / W) | 0] = 1;
            dc2[cell % W] = 1;
            s = this.lineSolve(p, grid, dr2, dc2);
            if (s === 'solved') return 'solved';
            if (s === 'contradiction') {
              grid.set(roundStart);
              poisoned = true;
              batchSize = 4;
              if (DEBUG) console.error(`  round ${round}: double contradiction at cell ${cell}, retry tiny batch`);
              break;
            }
          }
          if (this.work > this.budget) { budgetHit = true; break; }
          if (roundFixed) roundFixed[round]!.push(cell);
          progressed = true;
        }
        if (poisoned) continue; // retry with tiny batch
        if (budgetHit) return 'budget';
        if (!progressed) return 'stalled';
        break; // batch done, next BP round
      }
      if (poisoned) return 'stalled'; // tiny-batch retry also poisoned
    }
    return 'stalled';
  }

  // Large puzzles: loopy-BP + decimation, probe as a sound consistency
  // check (and fixer), rewind recovery when decimation poisons the grid,
  // then DFS as fallback.
  solveLarge(p: Puzzle): { grid: Int8Array; solved: boolean } {
    const W = p.width, H = p.height;
    const grid = new Int8Array(W * H);
    const st = this.lineSolve(p, grid);
    if (st === 'solved') return { grid, solved: true };
    if (st !== 'stuck') return { grid, solved: false };
    const rowMsg = new Float64Array(W * H);
    const colMsg = new Float64Array(W * H);
    const THRESH = 8; // |logit| >= 8 to decimate: at this confidence BP beliefs were error-free on the practice set
    const snapshots: Int8Array[] = [];
    const roundFixed: number[][] = [];
    let r = this.decimate(p, grid, rowMsg, colMsg, THRESH, 200, 40, snapshots, roundFixed, null);
    if (r === 'solved') return { grid, solved: true };
    // Sound consistency check on a copy (probe only fixes forced cells).
    if (this.work <= this.budget) {
      const chk = this.probe(p, grid.slice());
      if (DEBUG) console.error(`  probe-check: res=${chk} work=${this.work}`);
      if (chk === 'solved') {
        if (this.probe(p, grid) === 'solved') return { grid, solved: true };
      } else if (chk === 'contradiction') {
        // Poisoned by a wrong decimation fix. Rewind to an earlier round
        // and redo decimation with every cell that round (and later ones)
        // fixed directly now blocked: the culprit cannot be re-fixed, and
        // propagation may still determine those cells soundly.
        if (DEBUG) console.error(`  poisoned, ${snapshots.length} snapshots, trying exclude-rewinds`);
        const tried = new Set<number>();
        for (const back of [1, 2, 4, 8, 16, 32, 64]) {
          if (this.work > this.budget) break;
          let idx = snapshots.length - 1 - back;
          if (idx < 0) idx = 0;
          if (tried.has(idx)) break;
          tried.add(idx);
          const blocked = new Uint8Array(W * H);
          for (let rr = idx; rr < roundFixed.length; rr++) {
            for (const c of roundFixed[rr]!) blocked[c] = 1;
          }
          grid.set(snapshots[idx]!);
          rowMsg.fill(0);
          colMsg.fill(0);
          const rr = this.decimate(p, grid, rowMsg, colMsg, THRESH, 200, 40, null, null, blocked);
          if (rr === 'solved') return { grid, solved: true };
          const chk2 = this.probe(p, grid.slice());
          if (DEBUG) console.error(`  rewind idx=${idx}: decimate=${rr} probe=${chk2} unk=${unkCount(grid)} work=${this.work}`);
          if (chk2 === 'solved') {
            if (this.probe(p, grid) === 'solved') return { grid, solved: true };
          }
          if (chk2 !== 'contradiction') break;
          if (idx === 0) break;
        }
      }
    }
    // Sound probe fixes on the real grid, then DFS.
    if (this.work <= this.budget) this.probe(p, grid);
    if (this.work <= this.budget) {
      const found = this.dfs(grid, p);
      if (found) return { grid: found, solved: true };
    }
    return { grid, solved: false };
  }

  // DFS: full probing once at the root (it is powerful on mid-size
  // puzzles), then line propagation + marginal-guided branching below.
  // Returns the best grid found (the root-probed partial grid when the
  // search runs out of work) and whether it is solved.
  solve(p: Puzzle): { grid: Int8Array; solved: boolean } {
    const grid = new Int8Array(p.width * p.height);
    const self = this;
    const root = self.probe(p, grid);
    if (root === 'solved') return { grid, solved: true };
    if (root !== 'stuck') return { grid, solved: false };
    const found = self.dfs(grid, p);
    return found ? { grid: found, solved: true } : { grid, solved: false };
  }
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const DEBUG = process.env.NONO_DEBUG === '1';
for (const id of readdirSync(I).sort()) {
  const t0 = Date.now();
  const p = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const cells = p.width * p.height;
  // Work budget scales with size for puzzles the search can finish, and
  // is capped flat for the largest ones so the whole set stays well
  // inside the 60-second wall budget even when they do not solve.
  const budget = cells <= 2500 ? 6000 + cells * 120 : 80000;
  const solver = new Solver(budget);
  const { grid, solved } = cells <= 2500 ? solver.solve(p) : solver.solveLarge(p);
  let unk = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unk++;
  if (DEBUG) console.error(`${id} ${p.width}x${p.height} solved=${solved} unk=${unk} work=${solver.work} ms=${Date.now() - t0}`);
  const rows: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
