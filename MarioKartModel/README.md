# Evolving the Perfect Lap: Moo Moo Meadows

Four evolutionary algorithms optimise a one-lap time trial of **Moo Moo Meadows**
(Mario Kart 8 Deluxe, 150cc), with the course traced directly from its map image (`ref/moo_moo_map.png`). Every kart uses the same build:
**Yoshi + Teddy Buggy + Roller + Cloud Glider**, three mushrooms, drifting with mini-turbo boosts.
The algorithms evolve the racing line, where to drift, and when and how to use the mushrooms,
including shortcuts across the grass.

Open `web/index.html` in a browser for the project page: a replay of the final race,
convergence charts, a racing-line evolution viewer, the shortcut analysis and the method.
Open `web/race3d.html` (or click **Watch in 3D**) for a full 3D replay of the final race: chase, close-up,
TV, helicopter and free cameras, ghost karts, racing-line overlays, and a funny hat on every driver.
The 3D view replays the recorded 2D simulation; hills and kart bounce are cosmetic only.

## Layout

```
ref/moo_moo_map.png     the course map the track is traced from
src/track.py            segments the map into road / grass / walls, extracts the centre line, cows, props
                        (cached in ref/track_cache.npz; delete it to re-trace)
src/sim.py              kart stats -> physics, genome decoding, pure-pursuit driver, lap simulation (numba)
src/algorithms.py       GA, (mu+lambda) ES, CMA-ES, Differential Evolution + shared logger
src/run_experiments.py  runs all algorithms x seeds in parallel -> results/runs/*.pkl
src/export.py           results/summary.json, results/convergence.png, results/champions.png, web/data.js
web/index.html          the project website (reads web/data.js; no server needed)
web/mapdraw.js          shared course drawing (terrain raster, road edges, fences, buildings)
web/race3d.html         3D replay (Three.js r147, bundled in web/vendor/ so it works offline)
```

## Reproduce

```bash
pip install numpy scipy matplotlib numba scikit-image pillow
cd src
python run_experiments.py --budget 100000 --seeds 6 --workers 4   # ~75 s per run per core
python export.py
```

## Model summary

* **Kart stats** (MK8DX points, driver + body + tires + glider, menu value = (points+3)/4):
  Speed 8 (2.75), Acceleration 16 (4.75), Weight 6 (2.25), Handling 14 (4.25),
  Off-road 11 (3.5), Mini-Turbo 18 (5.25). These are mapped to physics constants in `sim.py`.
* **Physics** at 60 Hz: acceleration toward a speed cap; grip-limited cornering with speed scrub;
  drifting holds tighter arcs, is slightly slower, and charges blue / orange / purple mini-turbos
  (on road only); grass caps speed unless a boost is active; walls and cows cost most of your speed.
* **Genome** (78 genes in [-1, 1]): 36 lateral offsets of the racing line (up to 55 m),
  36 drift switches, 3 mushroom arming points, 3 mushroom modes (fire now / fire on first grass contact).
* **Fitness**: simulated lap time in seconds (lower is better); a lap not finished within 75 s
  scores 75 + 100 x (fraction of the lap remaining).
* **Fair comparison**: same initial distribution, same simulator, same number of fitness evaluations,
  several independent seeds per algorithm.

## Limitations

The course is traced from a flat 2D map, so the game's elevation is not modelled (the 3D view adds cosmetic
hills); the map has no scale bar, so the lap length (~900 m) is calibrated so optimised laps land near the real
150cc staff-ghost pace; the brown dashed road edges are treated as painted lines, not fences; Monty Moles and
the ramp's trick boost are not simulated. The physics constants are a calibration rather than measurements of the game, and there are no opponents, items besides your own mushrooms,
jumps, tricks or rocket starts. Cows move on fixed periodic paths so fitness is deterministic.

Not affiliated with Nintendo. Mario Kart and Moo Moo Meadows are Nintendo's.
