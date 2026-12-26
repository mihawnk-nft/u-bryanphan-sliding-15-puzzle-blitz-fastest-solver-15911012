# Sliding 15-Puzzle Blitz: Fastest Solver

![make.fun competition](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012.svg)
![rank](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/mihawnk-nft/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/rank.svg)
![reward](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/mihawnk-nft/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/reward.svg)

Entry for the make.fun competition
[Sliding 15-Puzzle Blitz: Fastest Solver](https://make.fun/c/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012).

## What it does

Reads boards from standard input — 16 integers per board (`0` is the
blank), boards back to back until EOF — and prints, one per line, the
minimum number of single-tile slides needed to reach the solved board
`1 2 3 4 / 5 6 7 8 / 9 10 11 12 / 13 14 15 0`. A single board works
exactly as the brief says; the sample board answers `9`.

## How

Exact A* search guided by **additive (disjoint) pattern databases**:

- The 15 tiles are partitioned into groups. For each group a table
  precomputed offline (`tables.txt`, rebuilt by `gen_tables.py`) gives,
  for every placement of the group's tiles, the minimum over all blank
  positions of the abstract distance to bring those tiles home, where
  sliding a group tile costs 1 and sliding any other tile costs 0.
- That value lower-bounds the number of moves of that group's tiles in
  any solution, so group values of one partition sum to an admissible
  heuristic; several partitions are combined by taking the max.
- The search keeps the board and tile positions packed into integers,
  updates only the moved tile's group value per partition, and breaks
  f-ties toward the deepest node, which cuts expansions several-fold.

Python 3 standard library only. Run it with:

```sh
python3 main.py < boards.txt
```

## License

MIT — see [LICENSE](LICENSE).
