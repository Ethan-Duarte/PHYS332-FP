# Mice production and presentation animations

Movies are GIF; stills and viewing tables are PNG. These tools do not modify the GUI, solvers, Henry's folder, or existing results. Copy the tool files and bundled reference/model files into `Ethan/tools/`. Keep `_presentation_common.py` and `zeno_snapshot_bridge.c` beside the scripts.

## Ready-made movies

The delivery's `rendered/` folder contains:

- `mice_initial_geometry.gif`: a rotating 3D explanation of the actual initial disk orientations and point-mass reference paths. This is an orientation diagram, not extra simulated dynamics.
- `mice_cinematic_overlay.gif`: the selected high-resolution production encounter, camera settling into a fixed view, then a Hubble-reference fade-in. The endpoint is held for inspection.
- `mice_cinematic_model_only.gif`: the same selected view without the observed background.
- `direct_delta_v_bh_edge.gif`: edge-on counterpart of the earlier native-solver comparison, using the existing 6,144-particle matched histories. It is not the 98,304-particle Mice run.
- `direct_delta_v_bh.gif`: the matching face-on direct / velocity difference / Barnes-Hut comparison.
- PNG initial/preview frames and viewing sheets.

You can use these GIFs directly in the presentation without running a command. `movie_data/` contains the matched native-solver histories for later edits. The separately supplied `Mice_Production_Trajectory.npz` is the complete 81-frame, 98,304-particle production replay through t=1.25, including halo particles and velocities; rename it to `run_trajectory.npz` at the example location below. `production/` records the setup, basic file-integrity checks and median-bulge separation history.

Rendering needs only NumPy, Matplotlib and Pillow in the Python environment. The cinematic movies were rendered while the production completed, from an exact saved prefix. That prefix was subsequently checked against the full delivered trajectory, array for array. Render metadata records both hashes. These are completion/integrity checks, not additional physical validation.

To edit the native comparison, copy `movie_data/` under `results/presentation/` and run:

```powershell
.\.venv\Scripts\python.exe tools\presentation_movies.py compare `
  --direct results\presentation\movie_data\direct_trajectory.npz `
  --tree results\presentation\movie_data\tree_trajectory.npz `
  --out results\presentation\direct_delta_v_bh_v2.gif `
  --view face --frames 120 --fps 12 --limit 0.6
```

Change `--view face` to `--view edge` for the other projection. The middle panel colors each matched particle by the magnitude of its velocity difference, at its direct-run position. It is not an observational error map.

## Selected production setup

Two copies of the selected 49,152-particle progenitor, totaling 98,304 particles. Each galaxy has 12,288 disk, 4,096 bulge and 32,768 halo particles. The same finite-N realization is reused twice; the pair is not an independent-seed experiment.

The source is rigidly rotated using its measured disk angular momentum before placement, so the measured spin/orbit angles are +25 and +40 degrees. Internal distances and kinetic energy are preserved. Whole-galaxy mass centers and bulk velocities define the barycentric orbit.

Fixed evolution settings: Plummer epsilon=0.009375, dt=1/512, Zeno theta=0.7, quadrupoles on, t=0..1.25, snapshots every 8 steps. This is one production encounter, not a parameter or validation sweep.

The earlier size-screen orbit is retained: nominal separation=1, nominal point-mass pericenter=0.2, equal masses and a nominal parabolic point-mass reference. These are reference orbital elements; the actual extended live-core orbit can differ. Disk nodes are explicitly Rz(node) Rx(inclination), with node equal to the point-mass reference periapsis azimuth plus offsets [-30,+60] degrees. These offsets are not silently equated to the published argument omega. This remains a Mice-inspired model rather than an exact Barnes/Privon reproduction.

Zeno source: Joshua E. Barnes, https://github.com/joshuabarnes/zeno . The native direct/Barnes–Hut solver demonstration remains separate. This high-resolution physical production uses Zeno as an external evolution tool; it must not be presented as a benchmark of the native Python tree implementation.

## Re-render without a new simulation

Place the delivered full trajectory somewhere under `Ethan/results/`, for example:

`results/presentation/mice_production_v1/run_trajectory.npz`

Then, from Ethan:

```powershell
.\.venv\Scripts\python.exe tools\mice_stage_movies.py cinematic `
  --input results\presentation\mice_production_v1\run_trajectory.npz `
  --out results\presentation\mice_cinematic_v2.gif `
  --azimuth 75 --elevation 15 --after 0.125 `
  --frames 210 --fps 15
```

To hide the Hubble background, add `--reference-opacity 0`. For individual particles instead of the smoothed mass display, add `--style points`. New camera angles, reference opacity, marker settings or endpoints require only rendering, not another integration. Use a fresh output filename each time.

A short viewing table, with a single global two-core registration in every panel:

```powershell
.\.venv\Scripts\python.exe tools\mice_stage_movies.py views `
  --input results\presentation\mice_production_v1\run_trajectory.npz `
  --out results\presentation\mice_registered_views.png `
  --registered --after 0.125 0.1875 0.25 `
  --azimuths 45 60 75 --elevations -15 0 15
```

A first sustained minimum of median-bulge core separation defines the saved first passage. It is not the global minimum across all future encounters, nor a bound-core finder. Endpoint `--after` is relative to that saved first passage. Use `--time` for an explicit code-time endpoint instead.

## Reproduce the production dynamics only if deliberately wanted

The full trajectory is supplied separately so this is normally unnecessary. The bundled `selected_progenitor.npz` is the actual selected initial state. With the existing WSL Zeno installation:

```powershell
.\.venv\Scripts\python.exe tools\mice_production.py `
  --out results\presentation\mice_production_v2
```

This is a substantial 98,304-particle run. `--prepare-only` creates and checks the placed initial arrays without evolving anything. `--export-only --out EXISTING_RUN_FOLDER` recovers an existing saved Zeno snapshot stream without starting another integration. The runner needs NumPy and your existing WSL GCC/GSL/Zeno installation; no Windows AGAMA compilation is required.

## What the visualization does and does not imply

The main cinematic display is projected stellar mass, binned at fixed 512x384 resolution, smoothed with a Gaussian of one display bin, and mapped through a fixed asinh tone scale. Cyan/pink identify the two disks; bulges are orange. It is a display treatment of the actual particle coordinates, not a gas, stellar-population, synthetic-light or telescope-PSF model. `--style points` exposes the particles directly.

The reference registration uses exactly one translation, rotation and uniform scale for the whole pair, determined by two core positions. No independent galaxy translation, anisotropic stretching or tail warping is applied. Thus matching the two cores is a construction choice, not evidence validating the tails or orbit. Tail morphology and kinematics remain for the later validation work.

The selected isolated progenitor retains the previously measured residual evolution: +7.47% global thickness and +3.96% vertical dispersion over t=1.25. These movies do not establish new numerical convergence or observational validity.

## Reference image and sources

The bundled reference is the user-supplied 2047x1536 Hubble Mice image. `reference_alignment.json` records its two hand-selected core anchors in original top-left-origin pixel coordinates. `--swap-cores` reverses their galaxy assignment with one global proper similarity transform.

Image source and full credit: https://esahubble.org/images/heic0206h/ . NASA, H. Ford (JHU), G. Illingworth (UCSC/LO), M. Clampin (STScI), G. Hartig (STScI), the ACS Science Team, and ESA. The supplied reference is a resized/cropped presentation version; its alignment applies only to the exact bundled pixel dimensions.

Scientific context: Barnes (2004), https://arxiv.org/abs/astro-ph/0402248 ; Barnes & Hibbard (2009), https://arxiv.org/abs/0811.3039 ; Privon et al. (2013), https://arxiv.org/abs/1305.5865 . The reference-style mass model and chosen geometry are not claimed to exactly reproduce all parameters in those papers.
