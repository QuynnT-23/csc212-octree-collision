# csc212-octree-collision

C++17 3D Octree broad-phase collision detection benchmarked against a Uniform 3D Grid ($O(R^3)$ memory) and an $O(N^2)$ Brute Force baseline, paired with an interactive 3D `raylib` space-debris flight demo for CSC 212.

## Project Layout

- `include/math3d.hpp` — `Vec3`, `AABB`, `Body`, `CollisionPair`, `BroadPhaseStats`, and sphere intersection helper.
- `include/octree.hpp`, `src/octree.cpp` — Adaptive 3D Octree with flat node/entry pools, configurable node threshold & max depth, broad-phase collision detection, and `queryAABB`.
- `include/uniform_grid.hpp`, `src/uniform_grid.cpp` — Uniform 3D Grid baseline with $O(R^3)$ cell array allocation and active-cell iteration.
- `include/brute_force.hpp` — $O(N^2)$ brute-force reference detector for correctness parity and naive scaling comparisons.
- `include/simulation.hpp`, `src/simulation.cpp` — Uniform and orbiting clustered 3D space-debris generators and dynamic body stepping.
- `src/demo_raylib.cpp` — Interactive 3D flight / space-debris demo built with `raylib`.
- `tests/test_collision.cpp` — Unit tests verifying 100% collision-pair parity across Octree, UniformGrid3D, and BruteForce.
- `benchmarks/benchmark_spatial.cpp` — Sweeps $N$ across Uniform and Clustered scenarios, exporting CSV metrics to `benchmarks/results.csv`.
- `src/main.cpp` — Headless CLI simulation runner.
- `REPORT.md` — Working project report notes (Problem, Design, Analysis, Evaluation, AI Usage).

## Build, Test, Benchmark & 3D Demo

```bash
make all           # Build CLI runner, unit tests, and benchmark binary
make test          # Run collision-parity and AABB query unit tests
make bench         # Run benchmarks and export benchmarks/results.csv
make run           # Run the CLI simulation preview (--uniform | --clustered --count N --frames F)
make setup-raylib  # Clone and build raylib 5.5 locally into third_party/raylib
make demo          # Build and launch the interactive 3D raylib demo
make clean         # Remove build artifacts
```

### 3D Demo Controls
- `Tab`: Switch broad-phase solver (`Octree` → `Grid R=32` → `Grid R=64` → `BruteForce`)
- `M`: Toggle `Clustered (Orbit)` vs. `Uniform Scatter`
- `+` / `-` (`Shift` for ±2,500): Scale asteroid count (`500`–`25,000`)
- `V`: Toggle spatial wireframe overlay (Octree octants / Grid cells)
- `H`: Toggle collision highlighting
- `F`: Toggle `Chase Ship` vs. `Sector Orbit` camera
- `C`: Toggle full vs. compact tactical cockpit HUD
- `G`: Toggle `Arcade Mode` (Salvage Cores, Shields, Waves, Game Over) vs. `Sandbox Mode` (invulnerable)
- `K` or `1`–`5`: Cycle/select Omen ship skin (`Blue`, `Orange`, `Green`, `Purple`, `Red`)
- `Space` / `Left Click`: Fire twin wing-tip plasma blasters (swept `queryAABB` hit detection + target lock)
- `X` / `Right Click`: Fire EMP Repulsor Shockwave (queries & repels nearby asteroids, highlights queried octants/cells)
- `Mouse`: Pitch & steer ship (or orbit camera in Sector Orbit view); `L`: Toggle mouse cursor lock
- `W`/`S`, `A`/`D`, `Up`/`Down`, `Q`/`E`, `Shift`: Fly ship (`R` reset, `P` pause)
