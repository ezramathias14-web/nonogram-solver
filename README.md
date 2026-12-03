# Nonogram Solver

A fast, deterministic nonogram solver written in a single TypeScript file
(`main.ts`, no dependencies), built for the make.fun bounty
"Build the best nonogram solver, 2 December 2026".

## How it works

- **Exact line DP**: each row and column is solved exactly with a
  forward/backward dynamic program over its block placements, writing
  every cell all placements agree on, and repeating to a fixed point.
- **Full probing**: every unknown cell is tried both ways; a value that
  contradicts is ruled out, and cells both trials agree on are set.
- **Marginal-guided DFS**: when propagation stalls, the search branches
  on the cell whose combined row/column fill probability (from line
  placement counts) is closest to 1/2, most likely value first.
- **Deterministic**: every limit is a work count (line solves), never the
  wall clock, so two runs write byte-identical output.

## Running it

Node 22 runs `node main.ts` with `MAKEFUN_INPUT_DIR` and
`MAKEFUN_OUTPUT_DIR` set; it writes `/output/<id>/solution.txt` for
every puzzle (`#` filled, `.` empty, one line per row).

## Practice score

600,000 / 1,000,000 on the kit's practice set (puzzles i001–i006 solved;
i007–i010 answered in the required format), in about 11 seconds,
deterministic across runs. The house baseline (line-guess 1.0.0) scores
200,000 on the same set.

## License

MIT. See `LICENSE`.
