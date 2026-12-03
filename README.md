# Nonogram Solver

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/barongz1/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/barongz1/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A nonogram (paint-by-numbers) solver written from scratch in TypeScript for
Node 22, standard library only.

How it works: every row and column is solved exactly — all placements of its
blocks that fit the known cells are considered, and only the cells that are
the same in every placement are fixed. Propagation runs to a fixed point,
then probing tries both values of a cell and keeps whatever a contradiction
forces, and finally backtracking search finishes the puzzle. The search
budget is a node count, never the wall clock, so two runs write byte-identical
answers.

Run it with:

```sh
MAKEFUN_INPUT_DIR=<dir with i001..i010/puzzle.txt> \
MAKEFUN_OUTPUT_DIR=<dir to write i001..i010/solution.txt> \
node main.ts
```

Each answer is `solution.txt`: one line per row, `#` for a filled cell and
`.` for an empty one.
