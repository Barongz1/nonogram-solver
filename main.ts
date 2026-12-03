// Nonogram solver for make.fun — "Build the best nonogram solver".
// Written from scratch. Technique: exact line solving (every placement of a
// line's blocks that fits the known cells, per-cell possibilities from a
// forward/backward pass) in O(k*n) per line using prefix sums and a
// difference array; propagation to a fixed point over a work queue seeded
// with only the lines a change touches; full probing (every unknown cell is
// tried both ways; a value that contradicts forces the other one); then
// backtracking search. The work budget is a node count, never the wall
// clock, so two runs are byte-identical. Node 22, standard library only.
//
// Budget note: the 60 s wall is shared by all 10 puzzles. Probing a nearly
// blank big puzzle (60-70 a side) forces about one cell yet burns the whole
// node budget in trials, so the search never gets a turn. Big puzzles
// therefore skip probing entirely and hand their budget to the backtracking
// search, which is the only step that can still move them. The small and
// medium puzzles solve in about two seconds and carry the score.
//
// Wall-clock sizing, measured on the practice set: a backtracking node on a
// big puzzle costs about 1.5 ms (the cell choice and the unknown count both
// scan the whole grid), so 20,000 nodes a puzzle ran 2 minutes for the set
// — far past the 60 s wall. Big puzzles therefore get 4,000 nodes each
// (about 6 s a puzzle, about 24 s for the four of them, about 27 s for the
// whole set), which keeps the run safely inside the wall while still giving
// the search a real turn on a big puzzle that happens to be a little easier.
//
// Usage: MAKEFUN_INPUT_DIR=<dir with i001..i010/puzzle.txt>
//        MAKEFUN_OUTPUT_DIR=<dir to write i001..i010/solution.txt>
//        node main.ts   (defaults /input and /output)
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = -1;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] => {
    const t = l.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

// Scratch buffers for one line solve, reused across calls (single thread).
// pref/suff are (k+1) rows of (n+1) cells: pref[i][j] = first i blocks fit in
// the first j cells; suff[i][j] = blocks i..k-1 fit in cells j..n-1.
// emp[j] = number of EMPTY cells among known[0..j); diff marks filled ranges.
// NOTE: the buffers are reused, so every cell the passes read must be written
// by this call first — including the boundary cells pref[i][0] and suff[i][n].
// NOTE: `line` is sized for the longer side, so callers must pass a subarray
// of exactly the line's length — a column is shorter than a row when the
// puzzle is not square, and stale trailing cells would corrupt the solve.
interface Scratch {
  pref: Uint8Array;
  suff: Uint8Array;
  line: Int8Array;
  out: Int8Array;
  emp: Int32Array;
  diff: Int32Array;
}

function makeScratch(maxN: number, maxK: number): Scratch {
  const size = (maxK + 1) * (maxN + 1);
  return {
    pref: new Uint8Array(size),
    suff: new Uint8Array(size),
    line: new Int8Array(maxN),
    out: new Int8Array(maxN),
    emp: new Int32Array(maxN + 1),
    diff: new Int32Array(maxN + 1),
  };
}

// Check a fully known line against its clue (fast path, no DP needed).
function lineMatches(clue: number[], known: Int8Array): boolean {
  let bi = 0;
  let run = 0;
  for (let j = 0; j < known.length; j++) {
    if (known[j] === FILLED) {
      run++;
    } else {
      if (run > 0) {
        if (bi >= clue.length || clue[bi] !== run) return false;
        bi++;
        run = 0;
      }
    }
  }
  if (run > 0) {
    if (bi >= clue.length || clue[bi] !== run) return false;
    bi++;
  }
  return bi === clue.length;
}

// Solve one line exactly in O(k*n). `known` holds the line's cells
// (UNKNOWN/FILLED/EMPTY). Writes the forced values into `out` (same length).
// Returns false when no placement of the clue fits the known cells.
function solveLine(clue: number[], known: Int8Array, sc: Scratch): boolean {
  const n = known.length;
  // Fast path: a fully known line only needs its clue checked.
  let hasUnknown = false;
  for (let j = 0; j < n; j++) {
    if (known[j] === UNKNOWN) {
      hasUnknown = true;
      break;
    }
  }
  if (!hasUnknown) {
    if (!lineMatches(clue, known)) return false;
    for (let j = 0; j < n; j++) sc.out[j] = known[j];
    return true;
  }

  const k = clue.length;
  const W = n + 1;
  const pref = sc.pref;
  const suff = sc.suff;
  const out = sc.out;
  const emp = sc.emp;
  const diff = sc.diff;

  // Prefix count of EMPTY cells, so "no EMPTY cell in [a, b)" is O(1).
  emp[0] = 0;
  for (let j = 0; j < n; j++) emp[j + 1] = emp[j] + (known[j] === EMPTY ? 1 : 0);

  // Boundary cells (never written by the loops below, must be set each call):
  // no block fits in zero cells, and no block fits after the last cell.
  for (let i = 1; i <= k; i++) pref[i * W] = 0;
  for (let i = 0; i < k; i++) suff[i * W + n] = 0;

  // Forward pass: pref[i][j] = first i blocks fit in the first j cells.
  pref[0] = 1;
  for (let j = 1; j <= n; j++) {
    pref[j] = pref[j - 1] && known[j - 1] !== FILLED ? 1 : 0;
  }
  for (let i = 1; i <= k; i++) {
    const b = clue[i - 1]!;
    const row = i * W;
    const prev = (i - 1) * W;
    for (let j = 1; j <= n; j++) {
      let ok = 0;
      if (pref[row + j - 1] && known[j - 1] !== FILLED) ok = 1;
      if (!ok && j >= b) {
        const s = j - b;
        if (
          (s === 0 || known[s - 1] !== FILLED) &&
          pref[prev + (s === 0 ? 0 : s - 1)] &&
          emp[j] - emp[s] === 0
        ) {
          ok = 1;
        }
      }
      pref[row + j] = ok;
    }
  }

  // Backward pass: suff[i][j] = blocks i..k-1 fit in cells [j, n).
  const last = k * W;
  suff[last + n] = 1;
  for (let j = n - 1; j >= 0; j--) {
    suff[last + j] = suff[last + j + 1] && known[j] !== FILLED ? 1 : 0;
  }
  for (let i = k - 1; i >= 0; i--) {
    const b = clue[i]!;
    const row = i * W;
    const next = (i + 1) * W;
    for (let j = n - 1; j >= 0; j--) {
      let ok = 0;
      if (suff[row + j + 1] && known[j] !== FILLED) ok = 1;
      if (!ok && j + b <= n) {
        if (
          (j + b === n || known[j + b] !== FILLED) &&
          suff[next + (j + b === n ? n : j + b + 1)] &&
          emp[j + b] - emp[j] === 0
        ) {
          ok = 1;
        }
      }
      suff[row + j] = ok;
    }
  }

  if (!pref[k * W + n]) return false;

  // canEmpty[j]: some split leaves cell j empty.
  // canFill[j]: some block covers cell j — marked with a difference array
  // over the valid start positions of each block, so it stays O(k*n).
  for (let j = 0; j <= n; j++) diff[j] = 0;
  for (let i = 0; i < k; i++) {
    const b = clue[i]!;
    for (let s = 0; s + b <= n; s++) {
      if (s > 0 && known[s - 1] === FILLED) continue;
      if (s + b < n && known[s + b] === FILLED) continue;
      if (!pref[i * W + (s === 0 ? 0 : s - 1)]) continue;
      if (!suff[(i + 1) * W + (s + b === n ? n : s + b + 1)]) continue;
      if (emp[s + b] - emp[s] !== 0) continue;
      diff[s]++;
      diff[s + b]--;
    }
  }

  let cover = 0;
  for (let j = 0; j < n; j++) {
    cover += diff[j];
    const canFill = cover > 0;
    let canEmpty = false;
    for (let i = 0; i <= k; i++) {
      if (pref[i * W + j] && suff[i * W + j + 1]) {
        canEmpty = true;
        break;
      }
    }
    if (!canEmpty && !canFill) return false;
    if (!canEmpty) out[j] = FILLED;
    else if (!canFill) out[j] = EMPTY;
    else out[j] = known[j];
  }
  return true;
}

// Propagate line solving to a fixed point, starting from the seeded lines
// only. `grid` is width*height cells. Returns false on contradiction.
// A trial that sets one cell seeds just that cell's row and column, so a
// trial costs a few line solves instead of the whole grid.
function propagate(
  p: Puzzle,
  grid: Int8Array,
  sc: Scratch,
  seedRows: number[],
  seedCols: number[],
): boolean {
  const { width, height } = p;
  const rowQ: number[] = [...seedRows];
  const colQ: number[] = [...seedCols];
  const rowIn = new Uint8Array(height);
  const colIn = new Uint8Array(width);
  for (const y of seedRows) rowIn[y] = 1;
  for (const x of seedCols) colIn[x] = 1;

  while (rowQ.length > 0 || colQ.length > 0) {
    while (rowQ.length > 0) {
      const y = rowQ.pop()!;
      rowIn[y] = 0;
      const base = y * width;
      for (let x = 0; x < width; x++) sc.line[x] = grid[base + x];
      if (!solveLine(p.rows[y]!, sc.line.subarray(0, width), sc)) return false;
      for (let x = 0; x < width; x++) {
        if (sc.out[x] !== UNKNOWN && grid[base + x] === UNKNOWN) {
          grid[base + x] = sc.out[x];
          if (!colIn[x]) {
            colQ.push(x);
            colIn[x] = 1;
          }
        }
      }
    }
    while (colQ.length > 0) {
      const x = colQ.pop()!;
      colIn[x] = 0;
      for (let y = 0; y < height; y++) sc.line[y] = grid[y * width + x];
      if (!solveLine(p.cols[x]!, sc.line.subarray(0, height), sc)) return false;
      for (let y = 0; y < height; y++) {
        if (sc.out[y] !== UNKNOWN && grid[y * width + x] === UNKNOWN) {
          grid[y * width + x] = sc.out[y];
          if (!rowIn[y]) {
            rowQ.push(y);
            rowIn[y] = 1;
          }
        }
      }
    }
  }
  return true;
}

function allRows(p: Puzzle): number[] {
  const out: number[] = [];
  for (let y = 0; y < p.height; y++) out.push(y);
  return out;
}

function allCols(p: Puzzle): number[] {
  const out: number[] = [];
  for (let x = 0; x < p.width; x++) out.push(x);
  return out;
}

function countUnknown(grid: Int8Array): number {
  let c = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) c++;
  return c;
}

// Pick the unknown cell in the most constrained line (fewest unknowns).
function pickCell(p: Puzzle, grid: Int8Array): number {
  const { width, height } = p;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < height; y++) {
    let c = 0;
    let first = -1;
    for (let x = 0; x < width; x++) {
      if (grid[y * width + x] === UNKNOWN) {
        c++;
        if (first < 0) first = y * width + x;
      }
    }
    if (c > 0 && c < bestCount) {
      bestCount = c;
      best = first;
    }
  }
  for (let x = 0; x < width; x++) {
    let c = 0;
    let first = -1;
    for (let y = 0; y < height; y++) {
      if (grid[y * width + x] === UNKNOWN) {
        c++;
        if (first < 0) first = y * width + x;
      }
    }
    if (c > 0 && c < bestCount) {
      bestCount = c;
      best = first;
    }
  }
  return best;
}

interface Budget {
  nodes: number;
  limit: number;
  aborted: boolean;
}

// Try one value of one cell with propagation seeded on that cell's lines.
// Returns true when the trial is consistent (no contradiction).
function trialOk(
  p: Puzzle,
  grid: Int8Array,
  cell: number,
  value: number,
  sc: Scratch,
): boolean {
  const trial = grid.slice();
  trial[cell] = value;
  const y = Math.floor(cell / p.width);
  const x = cell % p.width;
  return propagate(p, trial, sc, [y], [x]);
}

// Full probing: every unknown cell is tried both ways with propagation.
// A value that contradicts forces the other one. Rounds repeat while any
// cell is forced, so constraints travel across the whole grid. This cracks
// most puzzles that line solving alone leaves open, without deep search.
// Returns false on contradiction, true when nothing more is forced.
function probeAll(p: Puzzle, grid: Int8Array, sc: Scratch, budget: Budget): boolean {
  for (let round = 0; round < 6; round++) {
    if (countUnknown(grid) === 0) return true;
    let forced = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const y = Math.floor(cell / p.width);
      const x = cell % p.width;
      budget.nodes++;
      if (budget.nodes > budget.limit) {
        budget.aborted = true;
        return true;
      }
      if (!trialOk(p, grid, cell, FILLED, sc)) {
        grid[cell] = EMPTY;
        if (!propagate(p, grid, sc, [y], [x])) return false;
        forced = true;
        continue;
      }
      budget.nodes++;
      if (budget.nodes > budget.limit) {
        budget.aborted = true;
        return true;
      }
      if (!trialOk(p, grid, cell, EMPTY, sc)) {
        grid[cell] = FILLED;
        if (!propagate(p, grid, sc, [y], [x])) return false;
        forced = true;
        continue;
      }
    }
    if (!forced) return true;
    if (budget.aborted) return true;
  }
  return true;
}

// Depth-first search with propagation at every node. Returns a solved grid,
// or null when this branch is exhausted / the budget ran out.
function dfs(p: Puzzle, grid: Int8Array, sc: Scratch, budget: Budget): Int8Array | null {
  if (budget.aborted) return null;
  budget.nodes++;
  if (budget.nodes > budget.limit) {
    budget.aborted = true;
    return null;
  }
  if (countUnknown(grid) === 0) return grid;
  const cell = pickCell(p, grid);
  if (cell < 0) return grid;
  const y = Math.floor(cell / p.width);
  const x = cell % p.width;
  for (const value of [FILLED, EMPTY]) {
    const next = grid.slice();
    next[cell] = value;
    if (!propagate(p, next, sc, [y], [x])) continue;
    const solved = dfs(p, next, sc, budget);
    if (solved) return solved;
    if (budget.aborted) return null;
  }
  return null;
}

function solvePuzzle(p: Puzzle, budget: Budget): Int8Array {
  const maxN = Math.max(p.width, p.height);
  let maxK = 0;
  for (const c of [...p.rows, ...p.cols]) if (c.length > maxK) maxK = c.length;
  const sc = makeScratch(maxN, maxK);
  const grid = new Int8Array(p.width * p.height);
  if (!propagate(p, grid, sc, allRows(p), allCols(p))) {
    // Contradiction on the empty grid should not happen; fall back to all empty.
    return new Int8Array(p.width * p.height).fill(EMPTY);
  }
  if (countUnknown(grid) === 0) return grid;
  const big = p.width * p.height > 2600;
  if (!big) {
    // Small and medium puzzles: probing cracks most of what line solving
    // leaves open, and it is cheap there.
    if (!probeAll(p, grid, sc, budget)) {
      return new Int8Array(p.width * p.height).fill(EMPTY);
    }
    if (countUnknown(grid) === 0) return grid;
  }
  // Big puzzles skip probing: on a nearly blank grid it forces about one
  // cell while burning the whole node budget in trials, so the search
  // would never get a turn. The search gets the full budget instead.
  const solved = dfs(p, grid, sc, budget);
  if (solved) return solved;
  // Search failed or budget out: return the line-solved partial grid with
  // unknown cells emptied, so the answer is always in the stated format.
  const out = grid.slice();
  for (let i = 0; i < out.length; i++) if (out[i] === UNKNOWN) out[i] = EMPTY;
  return out;
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) {
      row += grid[y * p.width + x] === FILLED ? '#' : '.';
    }
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

// Node budgets: small and medium puzzles solve fast and get room. Big
// puzzles get 4,000 search nodes each — sized from measurement (about
// 1.5 ms a node, so about 6 s a puzzle and about 24 s for the four of
// them, about 27 s for the whole set), which keeps the run safely inside
// the 60 s wall while still giving the search a real turn. The shared cap
// keeps the whole 10-puzzle run well inside the wall.
const TOTAL_NODE_LIMIT = 120000;

function main(): void {
  const budget: Budget = { nodes: 0, limit: TOTAL_NODE_LIMIT, aborted: false };
  const ids = readdirSync(INPUT).sort();
  for (const id of ids) {
    const p = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
    const cells = p.width * p.height;
    const perPuzzle = cells <= 900 ? 20000 : cells <= 2600 ? 30000 : 4000;
    const savedLimit = budget.limit;
    budget.limit = Math.min(TOTAL_NODE_LIMIT, budget.nodes + perPuzzle);
    const grid = solvePuzzle(p, budget);
    budget.limit = savedLimit;
    budget.aborted = false;
    mkdirSync(join(OUTPUT, id), { recursive: true });
    writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(p, grid));
  }
}

main();
