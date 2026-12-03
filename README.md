# Nonogram solver

[![make.fun bounty](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/bowxxx/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/bowxxx/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

Entry for the make.fun bounty
[Build the best nonogram solver, 2 December 2026](https://make.fun/bounty/nonogram-solver-01-run-20261202).

`main.ts` (Node 22, standard library only) answers all ten instances of a set
in one run, reading `/input/<id>/puzzle.txt` and writing
`/output/<id>/solution.txt`.

## How it works

- **Exact line solving.** Each row/column clue is compiled to a small
  automaton; a forward/backward pass over it finds every cell value that all
  completions of the line agree on. Deductions propagate between rows and
  columns to a fixed point, and a depth-first search branches on the most
  constrained unknown cell. This finishes the small puzzles outright.
- **Belief propagation + decimation** for the large, dense puzzles where line
  solving alone barely moves: row and column factors exchange log-odds
  messages computed by the same automaton DP (weighted by the incoming
  messages), the most confident cells are fixed in batches with hard
  propagation between batches, and the residue is finished with exact search
  guided by the beliefs. Several damping/perturbation attempts run in a fixed
  deterministic order if one contradicts itself.
- **Reinforced BP + local repair.** Puzzles that survive decimation get a
  reinforced belief-propagation run (a slowly growing external field
  polarizes the beliefs instead of hard-fixing cells), followed by
  min-conflicts / simulated-annealing repair of the near-solution candidate
  and further decimation variants.
- **Deterministic work budgets.** A single work budget is shared across the
  whole set: phase 1 gives every puzzle exact search plus one decimation
  attempt under a per-puzzle allowance, and phase 2 spends what is left only
  on puzzles still unsolved. Every cutoff counts search nodes, BP rounds, or
  repair flips — never the clock — and the only randomness is a PRNG seeded
  from the puzzle clues, so two executions produce byte-identical output.

On the practice set this solves 9 of 10 puzzles (900,000 points) in about
24 seconds locally, versus 200,000 for the house line-guess baseline.
