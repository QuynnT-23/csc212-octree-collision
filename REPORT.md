# CSC 212 Final Project Report: Real-Time 3D Octree Broad-Phase Collision Detection

> **Working Notes & Report Draft** — *Updated continuously as we build, benchmark, and wire up the 3D `raylib` demo.*
> **Team:** Quynn Thompson (`quynn.thompson@uri.edu`), Ryan Phillips (`ryan.philips@uri.edu`)
> **Repository:** <https://github.com/QuynnT-23/csc212-octree-collision>

---

## 1. Problem

### What We Built and For Whom
Real-time 3D games, space-flight simulations, and physics engines frequently simulate hundreds or thousands of moving bodies (asteroids, spacecraft, projectiles, debris) inside large 3D volumes. Checking every object against every other object every frame requires $\binom{N}{2} = O(N^2)$ pair tests—for example, at $N = 5{,}000$ bodies, brute force performs $12{,}497{,}500$ distance checks per frame and takes **~20.3–23.8 ms/frame** on our CPU, already exceeding a 60 FPS frame budget (`16.67 ms`) before any rendering even occurs.

To solve this, we built a **C++17 3D Spatial Collision Engine & Real-Time Space Debris Simulation** comparing an adaptive **3D Octree** against a **Uniform 3D Grid** and an **$O(N^2)$ Brute Force** reference detector.

- **Target audience / use case:** Game developers, graphics/physics students, and real-time 3D simulation authors who need predictable frame times and low memory usage in large, mostly empty 3D worlds containing dense localized clusters (such as asteroid belts, debris fields, or planetary rings).
- **Primary project goals:**
  1. Partition continuous 3D space dynamically so collision queries only inspect nearby objects.
  2. Avoid the $O(R^3)$ memory blowup and cell-crowding bottleneck of fixed-resolution 3D grids.
  3. Prove **100% collision-pair parity** across all three detectors via automated unit tests.
  4. Demonstrate the algorithmic trade-offs visually and quantitatively in an interactive 3D `raylib` flight/space-debris demo and repeatable CSV benchmarks.

---

## 2. Design

### Core Data Types (`include/math3d.hpp`)
- **`Vec3` & `AABB`**: 3D vector math and axis-aligned bounding boxes (`min`, `max`, `center()`, `intersects()`).
- **`Body`**: Represents a dynamic spherical asteroid/debris object with `id`, `position`, `velocity`, `radius`, and `bounds()` (its bounding `AABB`).
- **`CollisionPair`**: Canonical ordered pair `(min(a, b), max(a, b))` for deterministic comparison and deduplication checks.
- **`BroadPhaseStats`**: Captures `memoryBytes`, `structureUnits` (nodes or grid cells), `activeUnits`, `candidateChecks`, and `maxDepthReached`.

### 3D Octree (`include/octree.hpp`, `src/octree.cpp`)
An Octree recursively subdivides a 3D cubic/rectangular volume (`worldBounds`) into **8 child octants** along its midpoint whenever a leaf exceeds `maxObjectsPerNode` (default `16`) and `depth < maxDepth` (default `7`).

Key design choices:
1. **Flat Arena Storage (`std::vector<OctreeNode>` + `std::vector<OctreeEntry>`)**:
   - Instead of heap-allocating pointers (`new OctreeNode` and per-node `std::vector<uint32_t>`) on every frame, all nodes live contiguously in `nodes_` (using `int32_t children[8]`) and leaf object memberships live in a flat singly-linked entry pool `entries_`.
   - `clear()` resets indices in $O(1)$ without thousands of `malloc`/`free` calls per frame.
2. **Handling Objects Straddling Octant Boundaries (Zero Duplicate Pairs)**:
   - Rather than trapping boundary-straddling objects in high-level parent nodes (which stalls subdivision near center planes), any object whose `AABB` overlaps multiple child octants is referenced in each overlapping leaf.
   - To guarantee each candidate pair `(A, B)` is checked **at most once**, `detectCollisions` uses a **deterministic leaf-ownership rule (`leafOwnsPoint`)**: the clamped minimum corner of `boxA ∩ boxB` falls in at most one half-open leaf `[min, max)`, so only that leaf runs `spheresCollide(a, b)`.
   - Any object completely outside `worldBounds` is tracked in `overflowIndices_` so no collisions are ever missed.
3. **Depth Cap (`maxDepth`)**:
   - Prevents infinite recursion when many objects cluster tightly or overlap at identical coordinates.
4. **Key Operations**:
   - `rebuild(bodies)`: Clears and inserts all bodies top-down, subdividing crowded leaves.
   - `detectCollisions(bodies, outPairs, outStats)`: Scans non-empty leaves using a reusable `leafScratch_` buffer, applies AABB pruning + ownership check + `spheresCollide`.
   - `queryAABB(region, bodies, outBodyIndices)`: Traverses only octants intersecting `region`, returning unique matching body indices via a visited bitmap (used for spatial region / proximity queries).

### Uniform 3D Grid Baseline (`include/uniform_grid.hpp`, `src/uniform_grid.cpp`)
- Divides `worldBounds` into a fixed $R \times R \times R$ array of cells (`resolution = 32` or `64`).
- Tracks `activeCellIndices_` so `clear()` and `detectCollisions()` only iterate over occupied cells ($O(\min(N, R^3))$ rather than scanning all $R^3$ cells per frame), while holding the full $O(R^3)$ grid allocation in memory.
- Uses the exact same overlap-corner cell-ownership check so candidate pairs are never tested twice.

### Simulation Scenarios (`include/simulation.hpp`, `src/simulation.cpp`)
- **`Uniform` mode**: Scatters $N$ moving spheres evenly across `[-1000, 1000]^3` with boundary reflection.
- **`Clustered` (Orbiting) mode**: Spawns $N$ bodies around 4 cluster hubs with tangential orbital velocity and a symplectic-Euler harmonic pull (`clusterOrbitStiffness = 0.8f`), keeping dense clusters swirling over arbitrarily many frames instead of dispersing into a uniform cloud.

---

## 3. Analysis (Time and Space Complexity)

Let $N$ = number of dynamic bodies, $R$ = spatial resolution per axis (for Octree, $R_{\text{eff}} = 2^{\text{maxDepth}}$; for Grid, $R$ cells per axis), $d \le \text{maxDepth} = \log_2 R_{\text{eff}}$ = tree depth, and $k$ = number of candidate overlapping pairs.

| Operation / Metric | Brute Force | Uniform 3D Grid ($R^3$) | 3D Octree (depth $d$) |
| :--- | :--- | :--- | :--- |
| **Build / Rebuild** | $O(1)$ | $O(N)$ (assuming bounded object-to-cell ratio) | $O(N \cdot d) = O(N \log R_{\text{eff}})$ average |
| **Single Query / Insert** | $O(N)$ | $O(1)$ expected (constant cell lookup) | $O(d) = O(\log R_{\text{eff}})$ average |
| **Broad-Phase All-Pairs** | $\Theta(N^2)$ | $O(N + \sum_c m_c^2)$ — $O(N)$ if uniform, **$O(N^2)$ if clustered into few cells** | $O(N \log N + k)$ typical; degrades to $O(N^2)$ only if $> \text{cap}$ bodies coincide within a single `maxDepth` leaf |
| **Space Complexity** | $O(N)$ (no index) | **$\Theta(R^3 + N)$** regardless of sparsity | **$O(N + \text{nodes})$** (allocates nodes only around occupied regions) |

### Key Analytical Trade-Offs
- **Uniform scatter:** A Uniform Grid achieves $O(1)$ coordinate-to-cell hashing with minimal constant factor, making `rebuild` faster than top-down Octree traversal. However, its memory still scales cubically as $O(R^3)$ (e.g., $64^3 = 262{,}144$ cells $\approx 6.2\text{ MB}$ even for $N = 500$ objects).
- **Clustered / sparse worlds:** When $N$ objects concentrate in small pockets of a large domain, a coarse grid (`R = 32`) suffers $O(m_c^2)$ blowup inside crowded cells, while a fine grid (`R = 64` or `128`) wastes megabytes on empty space. The Octree adapts its resolution locally—giving fine-grained leaf pruning inside clusters at a fraction of the memory.

---

## 4. Evaluation

### Experimental Setup
- **Correctness Parity (`tests/test_collision.cpp`):** Verified 100% identical collision-pair output across `Octree`, `UniformGrid3D`, and `BruteForceDetector` on empty/single-body inputs, origin/boundary/out-of-bounds straddlers, coincident max-depth clusters (40 overlapping bodies), 20 randomized uniform & clustered trials, and `queryAABB`.
- **Benchmarks (`benchmarks/benchmark_spatial.cpp`):** Swept $N \in \{500, 1000, 2500, 5000, 10000\}$ across `Uniform` and `Clustered` (orbiting) scenarios in a `[-1000, 1000]^3` world (3 warmup frames, 20 measured frames per configuration, `clang++ -O2` on Apple arm64).

### Key Observed Results (`benchmarks/results.csv`)
- **Brute Force Breakdown:** At $N = 5{,}000$, `BruteForce` requires `12,497,500` checks and **23.77 ms** (Uniform) / **22.29 ms** (Clustered), falling well below 60 FPS (`16.67 ms`).
- **Memory Scaling (Sparse & Dense):**
  - At `Uniform N = 500`: `Octree(16,d7)` = **10.4 KB** (`77` nodes) vs. `Grid(R=32)` = **775.1 KB** (74.5× larger) vs. `Grid(R=64)` = **6,152.5 KB** (591× larger).
  - At `Clustered N = 10,000`: `Octree(16,d7)` = **317.4 KB** (`1,990` nodes) vs. `Grid(R=32)` = **816.3 KB** vs. `Grid(R=64)` = **6,204.0 KB** (~19.5× larger than Octree).
- **Query & Frame Time under Clustering (`Clustered N = 10,000`):**
  - `Octree(16,d7)`: **3.744 ms build + 2.183 ms query = 5.927 ms total**
  - `Grid(R=32)`: **0.199 ms build + 13.721 ms query = 13.919 ms total** (Octree is **2.35× faster** overall and **6.29× faster** in query time)
  - `Grid(R=64)`: **0.359 ms build + 5.215 ms query = 5.575 ms total** (matches Octree total time, at **~19.5× the memory cost**)
- **Longer Orbiting Run (`./build/octree_sim --clustered --count 10000 --frames 120`):**
  - `Octree`: **6.850 ms/frame**, **279.910 KB** (`1,561` nodes), `24,261` pairs
  - `Grid(32)`: **15.144 ms/frame**, **815.625 KB** (`32,768` cells), `24,261` pairs
  - `Grid(64)`: **6.327 ms/frame**, **6,199.684 KB** (`262,144` cells), `24,261` pairs

- **`demo_raylib.cpp` Arcade Game Loop:** Added **Arcade Mode** (`[G]` toggle vs. Sandbox) featuring golden **Salvage Data Cores** spawned inside asteroid clusters, escalating **Waves** (`3,000` → `18,000` asteroids), **Shield integrity** (`100%` with `0.75s` impact grace frames and Game Over screen), and an **EMP Repulsor Shockwave** (`[X]` / Right-Click) that uses `queryAABB` to repel nearby rocks while briefly lighting up the queried Octree leaves / Grid cells.

> **TODO (Plots & 3D Demo Numbers):** Generate PNG/SVG plots from `benchmarks/results.csv` (Total Time vs. $N$, Query Time vs. $N$, and Memory vs. $N$ for Uniform & Clustered) and add live `raylib` 3D demo FPS measurements & screenshots once integrated.

---

## 5. AI Usage Log (What AI Helped With, Got Wrong, and How We Fixed It)


1. **Initial Octree Over-Allocation & Threshold Tuning (`std::vector` per node + `maxObjectsPerNode = 8`):**
   - *What went wrong:* The first generated `Octree` stored a separate `std::vector<uint32_t>` inside every `OctreeNode` and used `maxObjectsPerNode = 8`. On 10,000 objects, `rebuild()` allocated and freed thousands of small heap vectors per frame (~`4.8 ms` build time) and exploded to `10,801` nodes (`1,022.8 KB`—*more* memory than `Grid(32)` at `830.8 KB`!).
   - *How we fixed it:* Refactored `Octree` to use flat `nodes_` and `entries_` pools (zero per-node heap allocations) and tuned `maxObjectsPerNode` from `8` to `16`, dropping Clustered `N = 10,000` Octree memory to `~280–317 KB` (`1,561–1,990` nodes).
2. **Clustered Benchmark Dispersion Bug (`Clustered` drifting into `Uniform`):**
   - *What went wrong:* The initial `Clustered` generator gave clustered asteroids random outward velocities up to `25 units/s` with no central pull. Over 120 frames, the clusters dispersed across the arena (`final pairs` dropped from `9,985` to `1,609`), turning the "Clustered" test into a semi-uniform cloud where `Grid(32)` beat the Octree (`3.51 ms` vs. `6.08 ms`).
   - *How we fixed it:* Replaced random outward velocities with tangential orbital velocities + a symplectic-Euler central pull (`SimulationScene` + `clusterOrbitStiffness`) in a `$2000^3$` sector so clusters stay genuinely dense over long runs.
3. **CMake `.gitignore` Template Hiding `Makefile`:**
   - *What went wrong:* The GitHub C++ `.gitignore` template ignored `Makefile` (line 50), silently hiding our hand-written `Makefile` from `git status` before pushing.
   - *How we fixed it:* Audited `git ls-files` and `git check-ignore`, removed `Makefile` from `.gitignore`, and kept local IDE/CSV artifacts (`.vscode/`, `compile_commands.json`, `benchmarks/results.csv`) ignored.
4. **Editor IntelliSense Errors in `octree.cpp`:**
   - *What went wrong:* Opening `src/octree.cpp` showed cascading `#include "octree.hpp"` and C++17 errors in the IDE even though `make` passed cleanly.
   - *How we fixed it:* Diagnosed missing language-server flags (`-Iinclude -std=c++17`) and generated `compile_commands.json` + `.clangd` + `.vscode/c_cpp_properties.json`, verified with `clangd --check`.
5. **3D `raylib` Integration (`raymath.h` Warnings & Preserving Cluster Indices on Destruction):**
   - *Issues encountered:* Including `raymath.h` with `-I` triggered `-Wmissing-field-initializers` under `-Wall -Wextra -Werror` due to C `{ 0 }` aggregate initializers; additionally, erasing blasted asteroids from `scene.bodies` would shift `i % hubCount` indices and break orbital cluster assignments.
   - *How we fixed them:* Switched `raylib` include flags to `-isystem` in `Makefile`, added `UniformGrid3D::queryAABB` (verified against `Octree::queryAABB` in `tests/test_collision.cpp`) so swept blaster bolts and target-lock queries run on the active spatial structure, and respawned destroyed asteroids cleanly onto their cluster outer edge to keep $N$ and hub assignments invariant.
6. **3D Ship Asset Crash (`tinyobj_loader_c` N-Gon Assertion on `Omen.obj`):**
   - *What went wrong:* Launching `octree_demo` after integrating `assets/ship/Omen.obj` aborted immediately with `Assertion failed: (3 * num_f < TINYOBJ_MAX_FACES_PER_F_LINE)` inside `tinyobj_loader_c.h` because the exported Blender `.obj` contained 5-, 7-, and 8-vertex polygon faces.
   - *How we fixed it:* Fan-triangulated all faces in `assets/ship/Omen.obj` into 1,426 pure 3-vertex triangles, verified all 5 skin textures (`2048x2048`) load cleanly, and confirmed `octree_demo` launches without error.
7. **High-Poly Asteroid FBX & Rendering Upgrades:**
   - *What we rejected:* Importing the raw `asteroid.fbx` / `asteroid2.fbx` sculpts directly—each file was `7.3 MB` with `126,978` vertices (`~254k` triangles) and no embedded textures, which `raylib` cannot load natively and which would overwhelm the GPU at `10,000+` instances.
   - *How we solved it:* Radially resampled the sculpted FBX surface onto a `162`-vertex / `320`-triangle `assets/asteroids/asteroid.obj` mesh, paired it with a triplanar-mapped basalt texture (`assets/asteroids/asteroid_diffuse.png`) and precomputed 64-entry rotation table for zero-trig instancing, added a 360° equirectangular nebula skybox (`assets/space/space_skybox.png`), and upgraded blaster bolts/sparks to additive-blended glow beams.
6. **Direct mouse-flight lock, textured salvage planets & Wave 3+ enemy alien NPC squadrons:**
   - *Design additions:* Added direct mouse-flight aim lock (`L`), replaced wireframe `DataCore` pickups with 3D textured sphere planets (`assets/planets/planet_terran.png`, `planet_gas_giant.png`, `planet_ice.png` with planetary rings), and introduced hostile `AlienShip` NPCs from Wave 3 onward whose squadron count scales with wave and score (`2 + (wave - 3) * 2 + score / 12000`, capped at `12`).
   - *Spatial integration & custom skin hook:* Enemy ships reuse the active CSC 212 broad-phase (`queryActiveRegion`) for asteroid obstacle avoidance, engage with standoff/strafe steering and crimson plasma bolts, can be destroyed with player blasters or repelled/damaged by EMP pulses, and automatically load an external `assets/alien/alien.obj` + `assets/alien/alien_skin.png` skin if present (falling back to a procedural saucer-interceptor otherwise).

*(This section will continue tracking any bugs, rendering bottlenecks, or design changes encountered while expanding gameplay and generating benchmark plots.)*
