# CSC 212 Final Project Report: Real-Time 3D Octree Collision Detection

> **Course:** CSC 212 — Data Structures and Algorithms (Final Project)
> **Team:** Quynn Thompson (`quynn.thompson@uri.edu`), Ryan Phillips (`ryan.phillips@uri.edu`)
> **Repository:** <https://github.com/QuynnT-23/csc212-octree-collision>

---

## 1. Problem

In real-time 3D games and space simulations, thousands of asteroids, ships, and projectiles move through a huge 3D arena every frame. If a program checks whether every object is touching every other object (`N(N − 1) / 2` pairs), the workload grows quadratically (`O(N²)`). On our test machine, testing just `5,000` asteroids with brute force takes **12.5 million checks per frame** and **11.50 ms**—already using nearly **70%** of a 60 FPS frame budget (`16.67 ms`) before drawing a single ship or rock. By `10,000` objects, brute force slows down past real-time playability.

To solve this, we built a **C++17 3D Spatial Collision Engine and Interactive Space Game** (`./build/octree_demo`) for game developers and simulation programmers working in large, mostly empty 3D worlds that contain dense, localized clusters like asteroid belts. Our project set out to:
1. Divide 3D space dynamically with an adaptive **3D Octree** so checks stay local.
2. Compare speed and memory directly against a fixed **Uniform 3D Grid** and **Brute Force**.
3. Prove **100% identical collision results** across all three methods using automated tests.
4. Let users switch algorithms live while flying through real-time 3D asteroid fields.

---

## 2. Design

### 2.1 How the 3D Octree Works (`include/octree.hpp`, `src/octree.cpp`)
An **Octree** starts with one bounding box around the entire world (`[-1000, 1000]³`). Whenever a region holds more than `16` objects (and is shallower than depth `7`), it splits along its center into **8 smaller child boxes (octants)**. Empty areas stay undivided, while crowded asteroid clusters split deeper.

Three design choices make our Octree fast and accurate in real time:
- **Flat Memory Pools:** Instead of creating thousands of small heap objects every frame, all tree nodes and object entries live inside two reusable contiguous arrays (`nodes_` and `entries_`). Resetting the tree every frame is instant (`O(1)`).
- **No Duplicate Collisions on Boundaries:** Objects straddling a split plane are referenced in each overlapping leaf so subdivision never stalls. To guarantee every overlapping pair is tested only once, each pair is checked only by the single leaf that owns the shared overlap corner (`leafOwnsPoint`). Stray objects outside the world bounds are stored safely in a small overflow list.
- **Region Search (`queryAABB`):** Beyond all-pairs collision checks, the Octree supports fast box queries that return only nearby objects—powering our ship's blasters, radar, homing missiles, EMP wave, and enemy obstacle avoidance.

### 2.2 Uniform 3D Grid Baseline & Space Scenarios
To give our Octree a fair, strong baseline, we implemented `UniformGrid3D`, which divides the world into a fixed grid of equal boxes (`32 × 32 × 32 = 32,768` cells or `64 × 64 × 64 = 262,144` cells). It tracks only occupied cells during collision checks so empty cells don't waste CPU time, though the full grid array remains in memory.

We test every solver across three environments (`src/simulation.cpp`):
- **Uniform:** Asteroids spread randomly across the whole `[-1000, 1000]³` arena.
- **Clustered (Orbiting):** Asteroids orbit around 4 dense cluster hubs using gentle central gravity so clusters stay tightly packed over time instead of drifting apart.
- **Deep Space (Mixed):** Combines both patterns (`65%` dense orbiting clusters + `35%` free-roaming uniform meteors) to represent realistic space sectors in the 3D game.

---

## 3. Time and Space Analysis

In plain terms, **speed** depends on how evenly objects are spread out, while **memory** depends on whether a data structure pays for empty space.

| Operation / Resource | Brute Force | Uniform 3D Grid (`R³` cells) | 3D Octree (max depth `d = 7`) |
| :--- | :--- | :--- | :--- |
| **Rebuild Per Frame** | `O(1)` (no index) | `O(N)` (fast grid lookup) | `O(N · d)` average (walk tree depth) |
| **Region Query** | `O(N)` (scan all) | `O(1)` expected per cell | `O(d)` average tree search |
| **All-Pairs Broad-Phase** | `Θ(N²)` always | `O(N)` if uniform; slows toward `O(N²)` inside crowded cells | `O(N log N + k)` typical; stays fast inside clusters |
| **Memory Usage** | `O(N)` (none extra) | `Θ(R³ + N)` fixed—allocates every cell even if empty | `O(N + nodes)`—allocates only around real objects |

**The Key Trade-Off:** When rocks are evenly spread out, a Uniform Grid is slightly faster because jumping straight to a grid coordinate (`O(1)`) takes less work than walking down tree branches. However, a `64³` grid always allocates **~6.2 MB** of RAM even for a handful of asteroids, and a coarser `32³` grid slows way down when thousands of asteroids crowd into just a few cells. The Octree uses extra rebuild time to shrink empty space away, keeping both queries fast and memory small.

---

## 4. Evaluation

### 4.1 Correctness & Benchmark Setup
Our test suite (`./build/test_collision`) confirms **100% matching collision pairs and region queries** across `Octree`, `UniformGrid3D`, and `BruteForce` on empty worlds, origin straddlers, 40 stacked objects at one point, and randomized Uniform, Clustered, and Mixed worlds.

Our benchmark (`./build/benchmark_spatial`) measured `500` to `10,000` bodies across Uniform and Clustered modes on Apple silicon (`clang++ -O2`), averaging 20 frames per test:

| Scenario (`N`) | Metric | `Octree(16,d7)` | `Grid(R=32)` | `Grid(R=64)` | `Brute Force` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Uniform (5,000)** | Build + Query (`ms`) | **0.62 ms** (`0.55+0.08`) | **0.09 ms** | **0.10 ms** | **11.50 ms** |
| **Uniform (10,000)** | Build + Query (`ms`) | **1.39 ms** (`1.30+0.10`) | **0.20 ms** | **0.19 ms** | *(>45 ms est.)* |
| **Uniform (10,000)** | Memory Footprint | **412 KB** (`3,941` nodes) | **894 KB** | **6,310 KB** | — |
| **Clustered (5,000)** | Build + Query (`ms`) | **1.16 ms** (`0.86+0.30`) | **1.62 ms** | **0.63 ms** | **11.47 ms** |
| **Clustered (10,000)** | Build + Query (`ms`) | **2.93 ms** (`1.83+1.10`) | **6.76 ms** | **2.36 ms** | *(>45 ms est.)* |
| **Clustered (10,000)** | Memory Footprint | **317 KB** (`1,990` nodes) | **816 KB** | **6,204 KB** | — |

In longer 120-frame runs (`./build/octree_sim`, `N = 10,000`), `Octree` averaged **3.80 ms** / **280 KB** in Clustered mode (over **2× faster** than `Grid(32)` at `7.69 ms`, and **22× smaller** memory than `Grid(64)` at `6.20 MB`), and **2.53 ms** / **285 KB** in Mixed mode.

### 4.2 Plots & Takeaways

![Total Broad-Phase Time vs. Object Count](benchmarks/plots/frame_time_vs_n.svg)

*Total Frame Time:* When rocks spread uniformly (left), grids win thanks to direct cell hashing. Once rocks group into clusters (right), `Grid(32)` spikes to **6.76 ms**, while `Octree` stays at **2.93 ms** (**2.31× faster**)—both well under the `16.67 ms` 60 FPS target that Brute Force blows past.

![Collision Query Time vs. Object Count](benchmarks/plots/query_time_vs_n.svg)

*Query Speed Alone:* Looking only at collision queries in `Clustered N = 10,000`, `Octree` finishes in **1.10 ms**, beating `Grid(64)` (**2.23 ms**, **2.03× slower**) and beating `Grid(32)` (**6.66 ms**) by **6.07×**.

![Spatial Index Memory Footprint vs. Object Count](benchmarks/plots/memory_vs_n.svg)

*Memory Footprint:* `Grid(64)` spends **6.0–6.2 MB** regardless of object count. `Octree` adapts to actual occupancy—only **10 KB** at sparse `N = 500` (**591× smaller** than `Grid(64)`) and **317 KB** at `Clustered N = 10,000` (**19.5× smaller**).

![Clustered Workload Breakdown at N = 10,000](benchmarks/plots/clustered_10k_breakdown.svg)

*Build vs. Query Trade-Off:* `Octree` invests `1.83 ms` into rebuilding its tree so that collision queries drop to `1.10 ms` at just `317 KB`. `Grid(64)` reaches a similar speed (`2.36 ms`) only by spending **6.06 MB** on empty grid cells.

### 4.3 Live 3D Game Showcase (`./build/octree_demo`)
Our interactive `raylib` flight game brings these numbers to life. Players can fly in **Deep Space (Mixed)** mode—or press `[M]` for pure Uniform or Clustered fields—while pressing `[TAB]` to swap between Octree, Grids, and Brute Force in real time and watching the HUD frame-time bar respond immediately. Pressing `[V]` draws wireframe Octree boxes tightening around clusters, and `[X]` fires an EMP shockwave powered by `queryAABB` that flashes queried octants in cyan. Salvage planets spawn safely outside cluster cores (`≥ 158` units clear), while alien UFOs and the Wave 5+ Mothership steer around dense asteroid hubs using active spatial lookahead queries.

---

## 5. AI Usage Reflection

We used AI assistants to speed up `raylib` rendering boilerplate, shader/audio wiring, and chart generation, while writing, verifying, and benchmarking all core logic ourselves. Several AI mistakes required hands-on debugging and fixes:

- **Too Many Small Allocations:** The first Octree draft gave every node its own dynamic vector and split at `8` objects, creating `10,801` nodes (`1,023 KB`—larger than `Grid(32)`). Switching to flat arrays and tuning the limit to `16` cut memory by over `3×`.
- **Clusters Breaking Apart:** Initial clustered meteors flew outward instead of orbiting, turning the test back into uniform scatter after 120 frames. We replaced this with circular orbital gravity (`24,261` steady pairs).
- **3D Model & Memory Bugs:** Raw `7.3 MB` (`254k`-triangle) asteroid models would have stalled the GPU at `10,000` instances, so we resampled a lightweight `320`-triangle rock; we also triangulated N-gon faces in `Omen.obj` that crashed the OBJ loader, fixed a shutdown double-free across shared materials (`releaseMaterial`), added enemy separation so UFOs stopped clumping, and fixed unquoted commas (`"Octree(16,d7)"`) in CSV benchmark exports alongside a `.gitignore` rule that hid `Makefile`.

---

## 6. Team Contributions & Project History

### Shared Foundation & Division of Work
**Establishing the core Octree and spatial collision engine (`43ef869`) was a joint effort between both Quynn Thompson and Ryan Phillips.** We designed the `AABB`/`Body` data types, Octree splitting rules, duplicate-free boundary ownership logic, `UniformGrid3D` baseline, unit parity tests, and orbital cluster benchmarks together before committing the shared foundation under Quynn's git setup. From there, we built out the 3D flight simulation, HUD/weapons, alien AI, audio, cutscenes, plots, and final documentation collaboratively across our repository history.

### Major Feature Highlights & Commit Log (`main`)

| Commit | Date | Author (Git) | Highlight / Contribution |
| :--- | :--- | :--- | :--- |
| `bd73143` | 2026-10-26 | Quynn Thompson | Initial repository setup |
| `6b39344` | 2026-10-26 | Quynn Thompson | Project directory layout and build scaffold |
| `43ef869` | 2026-12-01 | **Quynn & Ryan (Joint)** | Core 3D Octree, `UniformGrid3D`, orbiting clusters, parity tests, and CLI benchmarks |
| `7cd114b` | 2026-12-03 | Quynn Thompson | Initial `raylib` 3D flight demo, `setup_raylib.sh`, and working report notes |
| `544a300` | 2026-12-03 | Quynn Thompson | Expanded project design and complexity notes in `REPORT.md` |
| `165129a` | 2026-12-03 | Quynn Thompson | Plasma blasters, spatial hit detection, target lock, and `UniformGrid3D::queryAABB` |
| `2e194d6` | 2026-12-03 | Ryan Phillips | Tactical cockpit HUD, compass tape, solver bars, and `90u` spatial radar |
| `1c05469` | 2026-12-07 | Quynn Thompson | `Omen` 3D player spacecraft with 5 switchable skins (`[K]` / `1–5`) |
| `ad6be11` | 2026-12-10 | Quynn Thompson | Resampled basalt asteroids, skybox, Arcade wave loop, EMP shockwave, and mouse-flight look |
| `835c288` | 2026-12-11 | Quynn Thompson | Wave 3+ alien interceptors, textured salvage planets, HiDPI font, and shader/camera polish |
| `25a9ad5` | 2026-12-15 | Quynn Thompson | Arcade polish, flight animations, `blue_ufo.glb` interceptors, and Wave 5+ `mothership.glb` boss |
| `b87a3ce` | 2026-12-16 | Ryan Phillips | Procedural synthesizer sound effects and audio mute toggle (`[U]`) |
| `f7041cf` | 2026-12-16 | Ryan Phillips | Off-screen threat chevrons and directional shield hit arcs |
| `0e22d33` | 2026-12-16 | Ryan Phillips | Multi-lock homing missiles (`[T]`), power-up drops, and two-row controls HUD |
| `4416293` | 2026-12-16 | Quynn Thompson | Game Phases (`I–IV`) and hyperspace fleet-arrival cutscenes (`[J]` / `[Enter]`) |
| *(Final)* | 2026-12-17 | **Quynn & Ryan** | `Deep Space (Mixed)` mode, cluster-safe planets, cluster-mindful AI, SVG evaluation plots (`scripts/generate_plots.py`), slideshow, and final report |
