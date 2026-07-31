# ⬡ Gravity Field Simulator

> Real-time gravitational field engine built in C with raylib — space-time curvature mesh, Barnes-Hut O(N log N) physics, GLSL gravitational lensing shader.

![C](https://img.shields.io/badge/Language-C99-blue?style=flat)
![raylib](https://img.shields.io/badge/Framework-raylib-orange?style=flat)
![License](https://img.shields.io/badge/License-MIT-green?style=flat)

---

## Features

- **5000 bodies** — Barnes-Hut quadtree O(N log N) gravity
- **100×100 space-time mesh** — real-time curvature visualization, batched via rlgl
- **GLSL post-process shader** — gravitational lensing distortion + bloom around black holes
- **Velocity Verlet integration** — energy-conserving, 2 substeps per frame
- **4 body types** — Planet · Star · Black Hole · Neutron Star
- **Shockwave system** — radial impulse propagation on collisions and supernovas
- **Fragmentation** — high-speed collisions shatter bodies into pieces
- **Free 3D camera** — tilt, rotate, zoom, pan, fly
- **Adjustable perspective** — change the viewing angle of the rubber sheet in real-time

---

## Build

**Requirements:**
- gcc
- raylib (built from source in `~/raylib`)

**Build raylib** (once):
```bash
cd ~/raylib/src
make PLATFORM=PLATFORM_DESKTOP
```

**Compile and run:**
```bash
git clone https://github.com/Black-Mozart/gravity-sim-c.git
cd gravity-sim-c
make
./gravity_sim
```

If raylib is in a different location, edit the `RAYLIB` path in `Makefile`:
```makefile
RAYLIB = /path/to/your/raylib/src
```

---

## Controls

| Input | Action |
|-------|--------|
| `LMB drag` | Spawn body — drag direction + length = velocity |
| `LMB click` | Select / lock camera to that body |
| `RMB drag` | Pan camera |
| `Scroll wheel` | Zoom toward cursor |
| `WASD / arrows` | Free-fly through the field |
| `Q / E` | Tilt camera up / down |
| `Z / C` | Rotate camera left / right |
| `F` | Reset camera to default angle |
| `1` | Spawn type: Planet |
| `2` | Spawn type: Star |
| `3` | Spawn type: Black Hole |
| `4` | Spawn type: Neutron Star |
| `N` | Supernova nearest body to cursor |
| `M` | Supernova the biggest body |
| `SPACE` | Pause / unpause |
| `T` | Toggle motion trails |
| `G` | Toggle grid resolution |
| `B` | Toggle bloom + lensing shader |
| `R` | Reset demo configuration |
| `DEL` | Clear all bodies |

---

## Physics

| System | Complexity | Notes |
|--------|-----------|-------|
| BH Tree build | O(N log N) | Rebuilt each substep |
| Gravity query | O(N log N) | θ = 0.85 approximation |
| Grid deformation | O(N · G²) | N bodies, G=100 grid |
| Verlet integration | O(N) | 2 substeps per frame |
| Collision detection | O(N²) | Pairwise sphere overlap |
| Shockwave apply | O(W · N) | W ≤ 48 active waves |

The grid renders as a single batched draw call using `rlBegin(RL_LINES)` — all 19,800 line segments in one GPU submission.

---

## Project Structure

```
gravity-sim-c/
├── gravity_sim.c    ← full engine (~1100 lines)
├── Makefile         ← build system
└── README.md
```

---

*Part of the [Black-Mozart Interactive Lab](https://Black-Mozart.github.io) · [@saphlume_](https://instagram.com/saphlume_)*
