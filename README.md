# csc212-octree-collision

C++17 3D Octree broad-phase collision detection benchmarked against a Uniform 3D Grid ($O(R^3)$ memory) and an $O(N^2)$ Brute Force baseline for CSC 212.

## Project Layout

- `include/math3d.hpp` — `Vec3`, `AABB`, `Body`, `CollisionPair`, `BroadPhaseStats`, and sphere intersection helper.
- `include/octree.hpp`, `src/octree.cpp` — Adaptive 3D Octree with flat node/entry pools, configurable node threshold & max depth, broad-phase collision detection, and `queryAABB`.
- `include/uniform_grid.hpp`, `src/uniform_grid.cpp` — Uniform 3D Grid baseline with $O(R^3)$ cell array allocation and active-cell iteration.
- `include/brute_force.hpp` — $O(N^2)$ brute-force reference detector for correctness parity and naive scaling comparisons.
- `include/simulation.hpp`, `src/simulation.cpp` — Uniform and clustered 3D space-debris generators and dynamic body stepping.
- `tests/test_collision.cpp` — Unit tests verifying 100% collision-pair parity across Octree, UniformGrid3D, and BruteForce on uniform, clustered, boundary, and coincident edge cases.
- `benchmarks/benchmark_spatial.cpp` — Sweeps $N$ across Uniform and Clustered scenarios, reporting build time, query time, memory footprint, structure units, and candidate checks (outputs CSV to `benchmarks/results.csv`).
- `src/main.cpp` — CLI simulation runner (ready to hook into a 3D `raylib` frontend next).

## Build, Test & Benchmark

```bash
make all    # Build CLI runner, unit tests, and benchmark binary
make test   # Run collision-parity and AABB query unit tests
make bench  # Run benchmarks and export benchmarks/results.csv
make run    # Run the CLI simulation preview (--uniform | --clustered --count N --frames F)
make clean  # Remove build artifacts
```
