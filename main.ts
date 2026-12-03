import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

type Puzzle = {
  width: number;
  height: number;
  rowClues: number[][];
  colClues: number[][];
};

type LineMachine = {
  states: number;
  accept: Uint8Array;
  onEmpty: Int16Array;
  onFilled: Int16Array;
};

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split(/\r?\n/);
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (line: string): number[] => {
    const values = line.trim().split(/\s+/).filter(Boolean).map(Number);
    return values.length === 1 && values[0] === 0 ? [] : values;
  };
  const rowClues: number[][] = [];
  const colClues: number[][] = [];
  for (let r = 0; r < height; r++) rowClues.push(clue(lines[1 + r] ?? "0"));
  for (let c = 0; c < width; c++) colClues.push(clue(lines[1 + height + c] ?? "0"));
  return { width, height, rowClues, colClues };
}

function makeLineMachine(blocks: number[]): LineMachine {
  // State layout:
  //   0..k              ready to start block j (previous cell empty/start)
  //   then, per block,  progress states and one just-completed state.
  const k = blocks.length;
  const progressStart: number[] = [];
  const completedState: number[] = [];
  let states = k + 1;
  for (let j = 0; j < k; j++) {
    progressStart.push(states);
    states += Math.max(0, blocks[j] - 1);
    completedState.push(states);
    states += 1;
  }
  const onEmpty = new Int16Array(states).fill(-1);
  const onFilled = new Int16Array(states).fill(-1);
  const accept = new Uint8Array(states);
  accept[k] = 1;
  if (k > 0) accept[completedState[k - 1]] = 1;

  for (let j = 0; j <= k; j++) {
    onEmpty[j] = j;
    if (j < k) {
      onFilled[j] = blocks[j] === 1 ? completedState[j] : progressStart[j];
    }
  }
  for (let j = 0; j < k; j++) {
    for (let t = 1; t < blocks[j]; t++) {
      const state = progressStart[j] + (t - 1);
      onFilled[state] = t + 1 === blocks[j] ? completedState[j] : state + 1;
    }
    onEmpty[completedState[j]] = j + 1;
  }
  return { states, accept, onEmpty, onFilled };
}

type WorkBudget = { remaining: number };

class Solver {
  readonly puzzle: Puzzle;
  readonly rowMachines: LineMachine[];
  readonly colMachines: LineMachine[];
  nodes = 0;
  lineSolves = 0;
  nodeLimit = Number.POSITIVE_INFINITY;
  private readonly lineCache = new Map<string, Int8Array | null>();
  // Belief-propagation state (reused buffers, no per-round allocation).
  private readonly bpFwd: Float64Array;
  private readonly bpBwd: Float64Array;
  private readonly bpWeightsE: Float64Array;
  private readonly bpWeightsF: Float64Array;
  private readonly bpInput: Float64Array;
  private readonly bpFixedLine: Int8Array;
  private readonly bpMarg: Float64Array;
  readonly rowMsg: Float64Array;
  readonly colMsg: Float64Array;
  readonly bpPrior: Float64Array;
  bpRounds = 0;
  // Deterministic work accounting (millisecond-equivalent units, never
  // clock-based): a shared global budget plus a per-phase allowance, so one
  // hard puzzle cannot starve the rest of the set or blow the wall budget.
  private readonly budget: WorkBudget;
  private allowance = Number.POSITIVE_INFINITY;
  budgetExhausted = false;

  constructor(puzzle: Puzzle, budget: WorkBudget) {
    this.puzzle = puzzle;
    this.budget = budget;
    this.rowMachines = puzzle.rowClues.map(makeLineMachine);
    this.colMachines = puzzle.colClues.map(makeLineMachine);
    const maxN = Math.max(puzzle.width, puzzle.height);
    let maxStates = 0;
    for (const m of [...this.rowMachines, ...this.colMachines]) {
      maxStates = Math.max(maxStates, m.states);
    }
    this.bpFwd = new Float64Array((maxN + 1) * maxStates);
    this.bpBwd = new Float64Array((maxN + 1) * maxStates);
    this.bpWeightsE = new Float64Array(maxN);
    this.bpWeightsF = new Float64Array(maxN);
    this.bpInput = new Float64Array(maxN);
    this.bpFixedLine = new Int8Array(maxN);
    this.bpMarg = new Float64Array(maxN);
    this.rowMsg = new Float64Array(puzzle.width * puzzle.height);
    this.colMsg = new Float64Array(puzzle.width * puzzle.height);
    this.bpPrior = new Float64Array(puzzle.width * puzzle.height);
  }

  setAllowance(units: number): void {
    this.allowance = units;
    this.budgetExhausted = false;
  }

  private charge(units: number): boolean {
    if (units > this.allowance || units > this.budget.remaining) {
      this.budgetExhausted = true;
      return false;
    }
    this.allowance -= units;
    this.budget.remaining -= units;
    return true;
  }

  private affordable(unitsPerItem: number, wanted: number): number {
    const available = Math.min(this.allowance, this.budget.remaining);
    return Math.max(0, Math.min(wanted, Math.floor(available / unitsPerItem)));
  }

  // Marginal filled probability of each cell of one line, given per-cell
  // log-odds inputs from the perpendicular direction and any fixed cells.
  private lineMarginals(
    machine: LineMachine,
    input: Float64Array,
    fixed: Int8Array,
    n: number,
  ): Float64Array {
    const s = machine.states;
    const fwd = this.bpFwd;
    const bwd = this.bpBwd;
    const wE = this.bpWeightsE;
    const wF = this.bpWeightsF;
    for (let p = 0; p < n; p++) {
      let e = 1;
      let f = Math.exp(Math.max(-30, Math.min(30, input[p])));
      if (fixed[p] === EMPTY) f = 0;
      else if (fixed[p] === FILLED) e = 0;
      const norm = e + f;
      wE[p] = e / norm;
      wF[p] = f / norm;
    }
    fwd.fill(0, 0, (n + 1) * s);
    bwd.fill(0, 0, (n + 1) * s);
    fwd[0] = 1;
    for (let p = 0; p < n; p++) {
      const base = p * s;
      const next = (p + 1) * s;
      const we = wE[p];
      const wf = wF[p];
      for (let state = 0; state < s; state++) {
        const fv = fwd[base + state];
        if (fv === 0) continue;
        const te = machine.onEmpty[state];
        if (te >= 0 && we > 0) fwd[next + te] += fv * we;
        const tf = machine.onFilled[state];
        if (tf >= 0 && wf > 0) fwd[next + tf] += fv * wf;
      }
    }
    for (let state = 0; state < s; state++) {
      if (machine.accept[state]) bwd[n * s + state] = 1;
    }
    for (let p = n - 1; p >= 0; p--) {
      const base = p * s;
      const next = (p + 1) * s;
      const we = wE[p];
      const wf = wF[p];
      for (let state = 0; state < s; state++) {
        let v = 0;
        const te = machine.onEmpty[state];
        if (te >= 0) v += we * bwd[next + te];
        const tf = machine.onFilled[state];
        if (tf >= 0) v += wf * bwd[next + tf];
        bwd[base + state] = v;
      }
    }
    const marg = this.bpMarg;
    for (let p = 0; p < n; p++) {
      const base = p * s;
      const next = (p + 1) * s;
      const we = wE[p];
      const wf = wF[p];
      let massE = 0;
      let massF = 0;
      for (let state = 0; state < s; state++) {
        const fv = fwd[base + state];
        if (fv === 0) continue;
        const te = machine.onEmpty[state];
        if (te >= 0) massE += fv * we * bwd[next + te];
        const tf = machine.onFilled[state];
        if (tf >= 0) massF += fv * wf * bwd[next + tf];
      }
      marg[p] = massE + massF > 0 ? massF / (massE + massF) : 0.5;
    }
    return marg;
  }

  // One full BP sweep (all rows, then all columns). Returns the largest
  // message change, as a convergence signal.
  bpRound(fixed: Int8Array, damp: number): number {
    const { width, height } = this.puzzle;
    if (!this.charge((width * height) / 650)) return 0;
    const clip = 12;
    let maxChange = 0;
    this.bpRounds++;
    for (let r = 0; r < height; r++) {
      for (let c = 0; c < width; c++) {
        this.bpInput[c] = this.colMsg[r * width + c] + this.bpPrior[r * width + c];
        this.bpFixedLine[c] = fixed[r * width + c];
      }
      const marg = this.lineMarginals(this.rowMachines[r], this.bpInput, this.bpFixedLine, width);
      for (let c = 0; c < width; c++) {
        const p = Math.max(1e-9, Math.min(1 - 1e-9, marg[c]));
        let msg = Math.log(p / (1 - p)) - this.bpInput[c];
        msg = Math.max(-clip, Math.min(clip, msg));
        const idx = r * width + c;
        const next = this.rowMsg[idx] + damp * (msg - this.rowMsg[idx]);
        const change = Math.abs(next - this.rowMsg[idx]);
        if (change > maxChange) maxChange = change;
        this.rowMsg[idx] = next;
      }
    }
    for (let c = 0; c < width; c++) {
      for (let r = 0; r < height; r++) {
        this.bpInput[r] = this.rowMsg[r * width + c] + this.bpPrior[r * width + c];
        this.bpFixedLine[r] = fixed[r * width + c];
      }
      const marg = this.lineMarginals(this.colMachines[c], this.bpInput, this.bpFixedLine, height);
      for (let r = 0; r < height; r++) {
        const p = Math.max(1e-9, Math.min(1 - 1e-9, marg[r]));
        let msg = Math.log(p / (1 - p)) - this.bpInput[r];
        msg = Math.max(-clip, Math.min(clip, msg));
        const idx = r * width + c;
        const next = this.colMsg[idx] + damp * (msg - this.colMsg[idx]);
        const change = Math.abs(next - this.colMsg[idx]);
        if (change > maxChange) maxChange = change;
        this.colMsg[idx] = next;
      }
    }
    return maxChange;
  }

  beliefs(): Float64Array {
    const out = new Float64Array(this.puzzle.width * this.puzzle.height);
    for (let i = 0; i < out.length; i++) {
      const lo = Math.max(-30, Math.min(30, this.rowMsg[i] + this.colMsg[i] + this.bpPrior[i]));
      out[i] = 1 / (1 + Math.exp(-lo));
    }
    return out;
  }

  // Returns the forced value of every cell in one line (-1 = either value is
  // still possible), or null when the line has no completion at all.
  private solveLine(machine: LineMachine, cells: Int8Array): Int8Array | null {
    const n = cells.length;
    const s = machine.states;
    const forward = new Uint8Array((n + 1) * s);
    const backward = new Uint8Array((n + 1) * s);
    forward[0] = 1;
    for (let p = 0; p < n; p++) {
      const cell = cells[p];
      const base = p * s;
      const next = (p + 1) * s;
      for (let state = 0; state < s; state++) {
        if (!forward[base + state]) continue;
        if (cell !== FILLED) {
          const t = machine.onEmpty[state];
          if (t >= 0) forward[next + t] = 1;
        }
        if (cell !== EMPTY) {
          const t = machine.onFilled[state];
          if (t >= 0) forward[next + t] = 1;
        }
      }
    }
    let anyAccept = false;
    for (let state = 0; state < s; state++) {
      if (machine.accept[state]) {
        backward[n * s + state] = 1;
        if (forward[n * s + state]) anyAccept = true;
      }
    }
    if (!anyAccept) return null;
    for (let p = n - 1; p >= 0; p--) {
      const cell = cells[p];
      const base = p * s;
      const next = (p + 1) * s;
      for (let state = 0; state < s; state++) {
        if (cell !== FILLED) {
          const t = machine.onEmpty[state];
          if (t >= 0 && backward[next + t]) {
            backward[base + state] = 1;
            continue;
          }
        }
        if (cell !== EMPTY) {
          const t = machine.onFilled[state];
          if (t >= 0 && backward[next + t]) backward[base + state] = 1;
        }
      }
    }
    const forced = new Int8Array(n).fill(UNKNOWN);
    for (let p = 0; p < n; p++) {
      let canEmpty = false;
      let canFilled = false;
      const base = p * s;
      const next = (p + 1) * s;
      for (let state = 0; state < s && !(canEmpty && canFilled); state++) {
        if (!forward[base + state]) continue;
        if (!canEmpty && cells[p] !== FILLED) {
          const t = machine.onEmpty[state];
          if (t >= 0 && backward[next + t]) canEmpty = true;
        }
        if (!canFilled && cells[p] !== EMPTY) {
          const t = machine.onFilled[state];
          if (t >= 0 && backward[next + t]) canFilled = true;
        }
      }
      if (!canEmpty && !canFilled) return null;
      if (canEmpty !== canFilled) forced[p] = canFilled ? FILLED : EMPTY;
    }
    return forced;
  }

  private cachedLine(
    kind: number,
    index: number,
    machine: LineMachine,
    cells: Int8Array,
  ): Int8Array | null {
    let key = kind + ":" + index + ":";
    for (let i = 0; i < cells.length; i++) key += cells[i] + 1;
    const hit = this.lineCache.get(key);
    if (hit !== undefined) return hit;
    this.lineSolves++;
    const result = this.solveLine(machine, cells);
    if (this.lineCache.size < 300000) this.lineCache.set(key, result);
    return result;
  }

  // Propagates line deductions to a fixed point, mutating grid.
  // Returns false on contradiction.
  propagate(grid: Int8Array): boolean {
    const { width, height } = this.puzzle;
    const rowQueue: number[] = [];
    const colQueue: number[] = [];
    const rowIn = new Uint8Array(height).fill(1);
    const colIn = new Uint8Array(width).fill(1);
    for (let r = 0; r < height; r++) rowQueue.push(r);
    for (let c = 0; c < width; c++) colQueue.push(c);
    const line = new Int8Array(Math.max(width, height));

    while (rowQueue.length > 0 || colQueue.length > 0) {
      while (rowQueue.length > 0) {
        const r = rowQueue.pop() as number;
        rowIn[r] = 0;
        const cells = line.subarray(0, width);
        for (let c = 0; c < width; c++) cells[c] = grid[r * width + c];
        const forced = this.cachedLine(0, r, this.rowMachines[r], cells);
        if (forced === null) return false;
        for (let c = 0; c < width; c++) {
          if (forced[c] !== UNKNOWN && grid[r * width + c] === UNKNOWN) {
            grid[r * width + c] = forced[c];
            if (!colIn[c]) {
              colIn[c] = 1;
              colQueue.push(c);
            }
          }
        }
      }
      while (colQueue.length > 0) {
        const c = colQueue.pop() as number;
        colIn[c] = 0;
        const cells = line.subarray(0, height);
        for (let r = 0; r < height; r++) cells[r] = grid[r * width + c];
        const forced = this.cachedLine(1, c, this.colMachines[c], cells);
        if (forced === null) return false;
        for (let r = 0; r < height; r++) {
          if (forced[r] !== UNKNOWN && grid[r * width + c] === UNKNOWN) {
            grid[r * width + c] = forced[r];
            if (!rowIn[r]) {
              rowIn[r] = 1;
              rowQueue.push(r);
            }
          }
        }
      }
    }
    return true;
  }

  private chooseCell(grid: Int8Array, beliefs?: Float64Array): number {
    const { width, height } = this.puzzle;
    const rowUnknown = new Int32Array(height);
    const colUnknown = new Int32Array(width);
    for (let r = 0; r < height; r++) {
      for (let c = 0; c < width; c++) {
        if (grid[r * width + c] === UNKNOWN) {
          rowUnknown[r]++;
          colUnknown[c]++;
        }
      }
    }
    let best = -1;
    let bestScore = -1;
    for (let r = 0; r < height; r++) {
      if (rowUnknown[r] === 0) continue;
      for (let c = 0; c < width; c++) {
        const idx = r * width + c;
        if (grid[idx] !== UNKNOWN) continue;
        let score: number;
        if (beliefs) {
          const uncertainty = 1 - Math.abs(beliefs[idx] - 0.5) * 2;
          score = (uncertainty * uncertainty) / (rowUnknown[r] + colUnknown[c]);
        } else {
          // Prefer cells in the most constrained row/column pair.
          score = 100000 / (rowUnknown[r] + colUnknown[c]) +
            1000 / Math.min(rowUnknown[r], colUnknown[c]);
        }
        if (score > bestScore) {
          bestScore = score;
          best = idx;
        }
      }
    }
    return best;
  }

  search(grid: Int8Array, beliefs?: Float64Array): Int8Array | null {
    if (++this.nodes > this.nodeLimit) return null;
    if (!this.charge((this.puzzle.width * this.puzzle.height) / 12000)) return null;
    if (!this.propagate(grid)) return null;
    const cell = this.chooseCell(grid, beliefs);
    if (cell < 0) return grid;
    const preferred = beliefs && beliefs[cell] < 0.5 ? EMPTY : FILLED;
    for (const value of [preferred, preferred === FILLED ? EMPTY : FILLED]) {
      const next = grid.slice();
      next[cell] = value;
      const solved = this.search(next, beliefs);
      if (solved !== null) return solved;
      if (this.nodes > this.nodeLimit) return null;
    }
    return null;
  }

  isSolution(grid: Int8Array): boolean {
    const { width, height, rowClues, colClues } = this.puzzle;
    const matches = (get: (i: number) => number, n: number, clue: number[]): boolean => {
      let block = 0;
      let run = 0;
      for (let i = 0; i <= n; i++) {
        const v = i < n ? get(i) : EMPTY;
        if (v === FILLED) run++;
        else if (run > 0) {
          if (clue[block++] !== run) return false;
          run = 0;
        }
      }
      return block === clue.length;
    };
    for (let r = 0; r < height; r++) {
      if (!matches((c) => grid[r * width + c], width, rowClues[r])) return false;
    }
    for (let c = 0; c < width; c++) {
      if (!matches((r) => grid[r * width + c], height, colClues[c])) return false;
    }
    return true;
  }

  private badLineCount(grid: Int8Array): number {
    const { width, height, rowClues, colClues } = this.puzzle;
    const matches = (get: (i: number) => number, n: number, clue: number[]): boolean => {
      let block = 0;
      let run = 0;
      for (let i = 0; i <= n; i++) {
        const v = i < n ? get(i) : EMPTY;
        if (v === FILLED) run++;
        else if (run > 0) {
          if (clue[block++] !== run) return false;
          run = 0;
        }
      }
      return block === clue.length;
    };
    let bad = 0;
    for (let r = 0; r < height; r++) {
      if (!matches((c) => grid[r * width + c], width, rowClues[r])) bad++;
    }
    for (let c = 0; c < width; c++) {
      if (!matches((r) => grid[r * width + c], height, colClues[c])) bad++;
    }
    return bad;
  }

  // Simulated-annealing repair of a near-solution candidate (typically the
  // thresholded BP beliefs). Deterministic: seeded PRNG, flip-count budget.
  localRepair(start: Int8Array, seedNum: number, flipBudget: number): Int8Array | null {
    flipBudget = this.affordable(0.0012, flipBudget);
    if (flipBudget < 1000 || !this.charge(flipBudget * 0.0012)) return null;
    const { width, height, rowClues, colClues } = this.puzzle;
    const area = width * height;
    const rowSum = rowClues.map((a) => a.reduce((x, y) => x + y, 0));
    const colSum = colClues.map((a) => a.reduce((x, y) => x + y, 0));
    let seed = seedNum | 0;
    const rnd = (): number => {
      seed = (seed + 0x6d2b79f5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    const grid = new Uint8Array(area);
    for (let i = 0; i < area; i++) grid[i] = start[i] === FILLED ? 1 : 0;
    const rowPen = new Int32Array(height);
    const colPen = new Int32Array(width);
    const rowFilled = new Int32Array(height);
    const colFilled = new Int32Array(width);
    const penalty = (runs: number[], clue: number[], filled: number, sum: number): number => {
      let cost = Math.abs(filled - sum) * 3 + Math.abs(runs.length - clue.length) * 2;
      const m = Math.max(runs.length, clue.length);
      for (let i = 0; i < m; i++) cost += Math.abs((runs[i] || 0) - (clue[i] || 0));
      return cost;
    };
    const rowRuns = (r: number): number[] => {
      const runs: number[] = [];
      let cur = 0;
      for (let c = 0; c < width; c++) {
        if (grid[r * width + c]) cur++;
        else if (cur) { runs.push(cur); cur = 0; }
      }
      if (cur) runs.push(cur);
      return runs;
    };
    const colRuns = (c: number): number[] => {
      const runs: number[] = [];
      let cur = 0;
      for (let r = 0; r < height; r++) {
        if (grid[r * width + c]) cur++;
        else if (cur) { runs.push(cur); cur = 0; }
      }
      if (cur) runs.push(cur);
      return runs;
    };
    const computeAll = (): number => {
      let total = 0;
      for (let r = 0; r < height; r++) {
        let f = 0;
        for (let c = 0; c < width; c++) f += grid[r * width + c];
        rowFilled[r] = f;
        rowPen[r] = penalty(rowRuns(r), rowClues[r], f, rowSum[r]);
        total += rowPen[r];
      }
      for (let c = 0; c < width; c++) {
        let f = 0;
        for (let r = 0; r < height; r++) f += grid[r * width + c];
        colFilled[c] = f;
        colPen[c] = penalty(colRuns(c), colClues[c], f, colSum[c]);
        total += colPen[c];
      }
      return total;
    };
    let total = computeAll();
    if (total === 0) return Int8Array.from(grid);
    let best = total;
    let bestGrid = grid.slice();
    let sinceImprove = 0;
    for (let iter = 0; iter < flipBudget; iter++) {
      // Pick a cell in a violated line when one is handy.
      let r = Math.floor(rnd() * height);
      let c = Math.floor(rnd() * width);
      for (let tries = 0; tries < 12; tries++) {
        if (rnd() < 0.5) {
          const rr = Math.floor(rnd() * height);
          if (rowPen[rr] > 0) { r = rr; c = Math.floor(rnd() * width); break; }
        } else {
          const cc = Math.floor(rnd() * width);
          if (colPen[cc] > 0) { c = cc; r = Math.floor(rnd() * height); break; }
        }
      }
      const idx = r * width + c;
      const before = rowPen[r] + colPen[c];
      grid[idx] ^= 1;
      const d = grid[idx] ? 1 : -1;
      const newRowPen = penalty(rowRuns(r), rowClues[r], rowFilled[r] + d, rowSum[r]);
      const newColPen = penalty(colRuns(c), colClues[c], colFilled[c] + d, colSum[c]);
      const delta = newRowPen + newColPen - before;
      const temperature = 2.2 * (1 - iter / flipBudget) + 0.04;
      if (delta <= 0 || rnd() < Math.exp(-delta / temperature)) {
        rowPen[r] = newRowPen;
        colPen[c] = newColPen;
        rowFilled[r] += d;
        colFilled[c] += d;
        total += delta;
        if (total === 0) return Int8Array.from(grid);
        if (total < best) {
          best = total;
          bestGrid = grid.slice();
          sinceImprove = 0;
        } else sinceImprove++;
      } else {
        grid[idx] ^= 1;
        sinceImprove++;
      }
      if (sinceImprove > 35000) {
        // Restart from the best grid seen, perturbed.
        grid.set(bestGrid);
        const flips = Math.max(4, Math.floor(area * 0.006));
        for (let j = 0; j < flips; j++) grid[Math.floor(rnd() * area)] ^= 1;
        total = computeAll();
        if (total === 0) return Int8Array.from(grid);
        if (total < best) {
          best = total;
          bestGrid = grid.slice();
        }
        sinceImprove = 0;
      }
    }
    return null;
  }

  // Min-conflicts repair: repeatedly pick a violated line and flip the cell
  // in it that most reduces the total line penalty (tabu + random walk).
  localRepairMC(start: Int8Array, seedNum: number, iterBudget: number): Int8Array | null {
    iterBudget = this.affordable(0.055, iterBudget);
    if (iterBudget < 200 || !this.charge(iterBudget * 0.055)) return null;
    const { width, height, rowClues, colClues } = this.puzzle;
    const area = width * height;
    const rowSum = rowClues.map((a) => a.reduce((x, y) => x + y, 0));
    const colSum = colClues.map((a) => a.reduce((x, y) => x + y, 0));
    let seed = seedNum | 0;
    const rnd = (): number => {
      seed = (seed + 0x6d2b79f5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    const grid = new Uint8Array(area);
    for (let i = 0; i < area; i++) grid[i] = start[i] === FILLED ? 1 : 0;
    const rowPen = new Int32Array(height);
    const colPen = new Int32Array(width);
    const rowFilled = new Int32Array(height);
    const colFilled = new Int32Array(width);
    // Penalty of one line, computed by scanning without allocations.
    const scanPenalty = (
      get: (i: number) => number,
      n: number,
      clue: number[],
      filled: number,
      sum: number,
    ): number => {
      let cost = Math.abs(filled - sum) * 3;
      let block = 0;
      let run = 0;
      let runs = 0;
      for (let i = 0; i <= n; i++) {
        const v = i < n ? get(i) : 0;
        if (v) run++;
        else if (run > 0) {
          cost += Math.abs(run - (clue[block] || 0));
          block++;
          runs++;
          run = 0;
        }
      }
      for (; block < clue.length; block++) cost += clue[block];
      cost += Math.abs(runs - clue.length) * 2;
      return cost;
    };
    const rowPenalty = (r: number): number =>
      scanPenalty((c) => grid[r * width + c], width, rowClues[r], rowFilled[r], rowSum[r]);
    const colPenalty = (c: number): number =>
      scanPenalty((r) => grid[r * width + c], height, colClues[c], colFilled[c], colSum[c]);
    const computeAll = (): number => {
      let total = 0;
      for (let r = 0; r < height; r++) {
        let f = 0;
        for (let c = 0; c < width; c++) f += grid[r * width + c];
        rowFilled[r] = f;
        rowPen[r] = rowPenalty(r);
        total += rowPen[r];
      }
      for (let c = 0; c < width; c++) {
        let f = 0;
        for (let r = 0; r < height; r++) f += grid[r * width + c];
        colFilled[c] = f;
        colPen[c] = colPenalty(c);
        total += colPen[c];
      }
      return total;
    };
    let total = computeAll();
    if (total === 0) return Int8Array.from(grid);
    let best = total;
    let bestGrid = grid.slice();
    let sinceImprove = 0;
    const tabu = new Int32Array(area);
    const badLines: number[] = [];
    for (let iter = 0; iter < iterBudget; iter++) {
      badLines.length = 0;
      for (let r = 0; r < height; r++) if (rowPen[r] > 0) badLines.push(r);
      for (let c = 0; c < width; c++) if (colPen[c] > 0) badLines.push(height + c);
      if (badLines.length === 0) return Int8Array.from(grid);
      const line = badLines[Math.floor(rnd() * badLines.length)];
      let bestDelta = Infinity;
      let candidates: number[] = [];
      const consider = (r: number, c: number): void => {
        const idx = r * width + c;
        const before = rowPen[r] + colPen[c];
        grid[idx] ^= 1;
        const d = grid[idx] ? 1 : -1;
        rowFilled[r] += d;
        colFilled[c] += d;
        const delta = rowPenalty(r) + colPenalty(c) - before;
        rowFilled[r] -= d;
        colFilled[c] -= d;
        grid[idx] ^= 1;
        if (tabu[idx] > iter && total + delta >= best) return;
        if (delta < bestDelta) {
          bestDelta = delta;
          candidates = [idx];
        } else if (delta === bestDelta) candidates.push(idx);
      };
      if (line < height) {
        for (let c = 0; c < width; c++) consider(line, c);
      } else {
        const c = line - height;
        for (let r = 0; r < height; r++) consider(r, c);
      }
      if (candidates.length === 0) continue;
      let idx: number;
      if (bestDelta > 0 && rnd() < 0.12) {
        idx = line < height
          ? line * width + Math.floor(rnd() * width)
          : Math.floor(rnd() * height) * width + (line - height);
        const r = Math.floor(idx / width);
        const c = idx % width;
        const before = rowPen[r] + colPen[c];
        grid[idx] ^= 1;
        const d = grid[idx] ? 1 : -1;
        rowFilled[r] += d;
        colFilled[c] += d;
        bestDelta = rowPenalty(r) + colPenalty(c) - before;
        rowFilled[r] -= d;
        colFilled[c] -= d;
        grid[idx] ^= 1;
      } else {
        idx = candidates[Math.floor(rnd() * candidates.length)];
      }
      const r = Math.floor(idx / width);
      const c = idx % width;
      grid[idx] ^= 1;
      const d = grid[idx] ? 1 : -1;
      rowFilled[r] += d;
      colFilled[c] += d;
      rowPen[r] = rowPenalty(r);
      colPen[c] = colPenalty(c);
      total += bestDelta;
      tabu[idx] = iter + 7 + Math.floor(rnd() * 12);
      if (total === 0) return Int8Array.from(grid);
      if (total < best) {
        best = total;
        bestGrid = grid.slice();
        sinceImprove = 0;
      } else if (++sinceImprove > 5000) {
        grid.set(bestGrid);
        const flips = Math.max(4, Math.floor(area * 0.008));
        for (let j = 0; j < flips; j++) grid[Math.floor(rnd() * area)] ^= 1;
        total = computeAll();
        if (total === 0) return Int8Array.from(grid);
        if (total < best) {
          best = total;
          bestGrid = grid.slice();
        }
        sinceImprove = 0;
      }
    }
    return null;
  }

  // Exact repair: trust the candidate outside its bad lines, re-solve the
  // cells inside bad rows/columns with propagation + belief-guided search.
  private exactRepair(candidate: Int8Array, beliefs: Float64Array): Int8Array | null {
    const { width, height, rowClues, colClues } = this.puzzle;
    const matches = (get: (i: number) => number, n: number, clue: number[]): boolean => {
      let block = 0;
      let run = 0;
      for (let i = 0; i <= n; i++) {
        const v = i < n ? get(i) : EMPTY;
        if (v === FILLED) run++;
        else if (run > 0) {
          if (clue[block++] !== run) return false;
          run = 0;
        }
      }
      return block === clue.length;
    };
    const badRow = new Uint8Array(height);
    const badCol = new Uint8Array(width);
    for (let r = 0; r < height; r++) {
      if (!matches((c) => candidate[r * width + c], width, rowClues[r])) badRow[r] = 1;
    }
    for (let c = 0; c < width; c++) {
      if (!matches((r) => candidate[r * width + c], height, colClues[c])) badCol[c] = 1;
    }
    const fixed = new Int8Array(width * height);
    for (let r = 0; r < height; r++) {
      for (let c = 0; c < width; c++) {
        fixed[r * width + c] = badRow[r] || badCol[c] ? UNKNOWN : candidate[r * width + c];
      }
    }
    this.nodes = 0;
    this.nodeLimit = 6000;
    const solved = this.search(fixed, beliefs);
    return solved !== null && this.isSolution(solved) ? solved : null;
  }

  private seedFromPuzzle(attempt: number): number {
    let h = 2166136261 ^ attempt * 16777619;
    const mix = (v: number) => {
      h ^= v + 1;
      h = Math.imul(h, 16777619);
    };
    mix(this.puzzle.width);
    mix(this.puzzle.height);
    for (const clue of [...this.puzzle.rowClues, ...this.puzzle.colClues]) {
      mix(clue.length);
      for (const v of clue) mix(v);
    }
    return h >>> 0;
  }

  // Belief-propagation decimation: run BP, fix the most confident cells,
  // hard-propagate, repeat; finish the residue with exact search. Returns
  // null when this attempt contradicts itself or exhausts its work budget.
  private bpDecimate(damp: number, perturb: number, attempt: number): Int8Array | null {
    const { width, height } = this.puzzle;
    const area = width * height;
    let seed = this.seedFromPuzzle(attempt);
    const rnd = (): number => {
      seed = (seed + 0x6d2b79f5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    for (let i = 0; i < area; i++) {
      this.rowMsg[i] = perturb * (rnd() * 2 - 1);
      this.colMsg[i] = perturb * (rnd() * 2 - 1);
      this.bpPrior[i] = 0;
    }
    let fixed = new Int8Array(area).fill(UNKNOWN);
    if (!this.propagate(fixed)) return null;
    const roundsAtStart = this.bpRounds;
    const roundBudget = 420;
    let residualTriedAt = Number.POSITIVE_INFINITY;
    let repairTried = false;

    for (let stage = 0; stage < 80; stage++) {
      const maxRounds = stage === 0 ? 60 : 20;
      for (let round = 0; round < maxRounds; round++) {
        const change = this.bpRound(fixed, damp);
        if (this.budgetExhausted) return null;
        if (change < 0.02) break;
        if (this.bpRounds - roundsAtStart > roundBudget) return null;
      }
      const beliefs = this.beliefs();
      const candidate = new Int8Array(area);
      let unknowns = 0;
      for (let i = 0; i < area; i++) {
        if (fixed[i] !== UNKNOWN) candidate[i] = fixed[i];
        else {
          candidate[i] = beliefs[i] > 0.5 ? FILLED : EMPTY;
          unknowns++;
        }
      }
      if (this.isSolution(candidate)) return candidate;
      if (unknowns === 0) return null;
      if (!repairTried && this.badLineCount(candidate) <= 28) {
        repairTried = true;
        const repaired = this.localRepair(candidate, this.seedFromPuzzle(100 + attempt), 220000);
        if (repaired !== null && this.isSolution(repaired)) return repaired;
      }

      if (unknowns <= 220 && unknowns < residualTriedAt * 0.6) {
        residualTriedAt = unknowns;
        this.nodes = 0;
        this.nodeLimit = 3000;
        const solved = this.search(fixed.slice(), beliefs);
        if (solved !== null && this.isSolution(solved)) return solved;
        if (this.nodes <= this.nodeLimit) return null; // residue proven impossible
      }

      const order: number[] = [];
      for (let i = 0; i < area; i++) if (fixed[i] === UNKNOWN) order.push(i);
      order.sort((a, b) => Math.abs(beliefs[b] - 0.5) - Math.abs(beliefs[a] - 0.5));
      let fixCount = 0;
      const maxFix = Math.max(4, Math.ceil(unknowns * 0.5));
      while (
        fixCount < order.length &&
        fixCount < maxFix &&
        Math.abs(beliefs[order[fixCount]] - 0.5) >= 0.499
      ) fixCount++;
      const minFix = Math.min(order.length, Math.max(4, Math.ceil(unknowns * 0.08)));
      if (fixCount < minFix) fixCount = minFix;
      for (let j = 0; j < fixCount; j++) {
        const i = order[j];
        fixed[i] = beliefs[i] > 0.5 ? FILLED : EMPTY;
      }
      if (!this.propagate(fixed)) return null;
    }
    return null;
  }

  // Reinforced BP: a slowly growing external field polarizes the beliefs
  // toward one assignment instead of hard-fixing cells. The thresholded
  // candidate is checked (and locally repaired) as it sharpens.
  private bpReinforced(alpha: number, maxRounds: number, attempt: number): Int8Array | null {
    const { width, height } = this.puzzle;
    const area = width * height;
    this.rowMsg.fill(0);
    this.colMsg.fill(0);
    this.bpPrior.fill(0);
    const fixed = new Int8Array(area).fill(UNKNOWN);
    if (!this.propagate(fixed)) return null;
    let repairTried = false;
    for (let round = 0; round < maxRounds; round++) {
      this.bpRound(fixed, 0.5);
      if (this.budgetExhausted) return null;
      const beliefs = this.beliefs();
      for (let i = 0; i < area; i++) {
        this.bpPrior[i] = Math.max(-20, Math.min(20, this.bpPrior[i] + alpha * (2 * beliefs[i] - 1)));
      }
      if (round % 25 === 24 || round === maxRounds - 1) {
        const candidate = new Int8Array(area);
        for (let i = 0; i < area; i++) {
          candidate[i] = fixed[i] !== UNKNOWN ? fixed[i] : beliefs[i] > 0.5 ? FILLED : EMPTY;
        }
        if (this.isSolution(candidate)) return candidate;
        if (!repairTried && round >= 300 && this.badLineCount(candidate) <= 14) {
          repairTried = true;
          const mc = this.localRepairMC(candidate, this.seedFromPuzzle(300 + attempt), 20000);
          if (mc !== null && this.isSolution(mc)) return mc;
          const exact = this.exactRepair(candidate, beliefs);
          if (exact !== null) return exact;
          const repaired = this.localRepair(candidate, this.seedFromPuzzle(200 + attempt), 260000);
          if (repaired !== null && this.isSolution(repaired)) return repaired;
        }
      }
    }
    return null;
  }

  // Phase 1 (every puzzle): exact search, then one BP decimation attempt.
  solveInitial(): Int8Array | null {
    const area = this.puzzle.width * this.puzzle.height;
    this.nodes = 0;
    this.nodeLimit = area <= 900 ? 60000 : 1500;
    const exact = this.search(new Int8Array(area).fill(UNKNOWN));
    if (exact !== null && this.isSolution(exact)) return exact;
    return this.bpDecimate(0.5, 0, 0);
  }

  // Phase 2 (only puzzles phase 1 left unsolved, spending leftover budget):
  // reinforced BP, further decimation variants, then a last exact search.
  solveMore(): Int8Array | null {
    const area = this.puzzle.width * this.puzzle.height;
    const reinforced = this.bpReinforced(0.02, 620, 0);
    if (reinforced !== null) return reinforced;
    const attempts: Array<[number, number]> = [
      [0.7, 0.35],
      [0.35, 0.7],
      [0.6, 1.2],
    ];
    for (let a = 0; a < attempts.length; a++) {
      if (this.budgetExhausted) return null;
      const solved = this.bpDecimate(attempts[a][0], attempts[a][1], a + 1);
      if (solved !== null) return solved;
    }
    // Further variants while budget remains (different polarization rates
    // and message perturbations reach different candidates).
    const extra: Array<() => Int8Array | null> = [
      () => this.bpReinforced(0.05, 620, 1),
      () => this.bpDecimate(0.5, 0.5, 4),
      () => this.bpReinforced(0.01, 620, 2),
      () => this.bpDecimate(0.85, 0.2, 5),
      () => this.bpDecimate(0.25, 1.8, 6),
    ];
    for (const run of extra) {
      if (this.budgetExhausted) return null;
      const solved = run();
      if (solved !== null) return solved;
    }
    if (this.budgetExhausted) return null;
    this.nodes = 0;
    this.nodeLimit = area <= 900 ? 60000 : 4000;
    const last = this.search(new Int8Array(area).fill(UNKNOWN));
    return last !== null && this.isSolution(last) ? last : null;
  }

  // In-format fallback so an unsolved instance is still answered.
  partial(): Int8Array {
    const area = this.puzzle.width * this.puzzle.height;
    const grid = new Int8Array(area).fill(UNKNOWN);
    this.propagate(grid);
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) grid[i] = EMPTY;
    }
    return grid;
  }
}

function render(puzzle: Puzzle, grid: Int8Array): string {
  const rows: string[] = [];
  for (let r = 0; r < puzzle.height; r++) {
    let row = "";
    for (let c = 0; c < puzzle.width; c++) {
      row += grid[r * puzzle.width + c] === FILLED ? "#" : ".";
    }
    rows.push(row);
  }
  return rows.join("\n") + "\n";
}

function main(): void {
  // One deterministic work budget for the whole set (~26 s of local-speed
  // work, leaving headroom inside the 60 s wall limit for a slower host).
  const budget: WorkBudget = { remaining: 26000 };
  type Entry = { id: string; puzzle: Puzzle; solver: Solver; grid: Int8Array | null };
  const entries: Entry[] = [];
  for (let i = 1; i <= 10; i++) {
    const id = "i" + String(i).padStart(3, "0");
    const inputPath = join("/input", id, "puzzle.txt");
    if (!existsSync(inputPath)) continue;
    const puzzle = parsePuzzle(readFileSync(inputPath, "utf8"));
    entries.push({ id, puzzle, solver: new Solver(puzzle, budget), grid: null });
  }
  for (const entry of entries) {
    const area = entry.puzzle.width * entry.puzzle.height;
    entry.solver.setAllowance(area <= 900 ? 2500 : area <= 2200 ? 3000 : 3800);
    entry.grid = entry.solver.solveInitial();
  }
  let unsolved = entries.filter((e) => e.grid === null);
  for (const entry of unsolved) {
    if (budget.remaining <= 0) break;
    // Split what is left evenly across the puzzles still unsolved; any
    // budget a puzzle does not spend is redistributed to the next ones.
    entry.solver.setAllowance(Math.ceil(budget.remaining / unsolved.length));
    entry.grid = entry.solver.solveMore();
    unsolved = entries.filter((e) => e.grid === null);
  }
  for (const entry of entries) {
    const grid = entry.grid ?? entry.solver.partial();
    const outDir = join("/output", entry.id);
    mkdirSync(outDir, { recursive: true });
    writeFileSync(join(outDir, "solution.txt"), render(entry.puzzle, grid));
  }
}

main();
