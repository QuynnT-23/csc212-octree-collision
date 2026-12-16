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
- `T` / `Middle Click`: Launch multi-lock homing micro-missile salvo (up to 6 locked Boss/UFO/asteroid targets)
- `X` / `Right Click`: Fire EMP Repulsor Shockwave (queries & repels nearby asteroids, highlights queried octants/cells)
- `Mouse`: Pitch & steer ship (or orbit camera in Sector Orbit view); `L`: Toggle mouse cursor lock
- `W`/`S`, `A`/`D`, `Up`/`Down`, `Q`/`E`, `Shift`: Fly ship (`R` reset, `P` pause)
- `Space` / Left Click: Fire twin wing-tip plasma bolts (`X` / Right Click: EMP shockwave)
- `L`: Toggle direct mouse-flight lock (`K` / `1`-`5`: cycle Omen starfighter skins, `G`: Arcade/Sandbox mode, `U`: Mute/unmute synth SFX)

### Rendering Notes
- Rocks, ship, planets and aliens share a lit shader with distance fog toward the deep-space haze colour, a soft fresnel rim light, and a molten glow (instead of a flat red fill) for colliding asteroids.
- Octree / grid wireframes fade with distance using the same fog curve, so near octants stay readable without far-field clutter.
- The chase camera eases its heading toward the ship's (no positional lag) and pulls back slightly with speed.
- Textures use mipmaps with trilinear + 8x anisotropic filtering; the HUD uses `assets/fonts/anonymous_pro_bold.ttf` (SIL OFL) and the window renders at full Retina resolution.

### Arcade Features & Custom Skins
- **Game Phases & Hyperspace Cutscenes**: Arcade mode runs in four phases: **I Salvage Run** (waves 1-2), **II First Contact** (wave 3+), **III Invasion Fleet** (wave 5+) and **IV Last Stand** (wave 7+). Phases II-IV open with a cutscene of the alien fleet dropping out of hyperspace; the wave's real enemies then start from the positions shown, while the extra escorts jump away. The arrival clears asteroids from the jump zone with the active broad-phase's `queryAABB` and flashes the octants / cells it visited. `Enter` skips a cutscene; `J` jumps straight to the next phase (handy for presentations).
- **Salvage Planets**: Collect spinning 3D textured planets (`assets/planets/planet_terran.png`, `planet_gas_giant.png`, `planet_ice.png`) hidden inside asteroid clusters to advance waves and recharge shields.
- **Wave 3+ Alien Interceptors**: Starting on Wave 3, hostile NPC alien UFOs (`assets/alien/blue_ufo.glb`) spawn (scaling with wave number and score), steer around asteroids using the active CSC 212 spatial query, and fire plasma bolts at the player.
- **Wave 5+ Alien Mothership Boss**: Starting on Wave 5, an Alien Mothership boss (`assets/boss/mothership.glb`) enters the sector with pulsing reactor trims, twin heavy plasma batteries, a Phase II (`< 65%` HP) 5-bolt spread attack + interceptor escorts, and asteroid-parting spatial queries. Must be destroyed alongside salvaging all planets to clear the wave.
- **Custom Alien Skin Hook**: Drop your own `assets/alien/alien.obj` and `assets/alien/alien_skin.png` into `assets/alien/` to replace the procedural saucer-interceptor fallback automatically.

### Asset Credits
- **Alien Mothership (`assets/boss/mothership.glb`)**: *"Cool Alien Spaceship by Jungle Jim"* (<https://skfb.ly/pMSJX>) by Jungle Jim, licensed under **Creative Commons Attribution 4.0** (<http://creativecommons.org/licenses/by/4.0/>). Textures downscaled for real-time rendering.
