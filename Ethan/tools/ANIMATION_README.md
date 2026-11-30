# Presentation animations: GIF movies, PNG stills

Copy the three Python files into your working `Ethan/tools/` directory. Create that directory if necessary. Keep `_presentation_common.py` beside `presentation_movies.py`. Run all commands from Ethan, using your existing `.venv`. No existing solver, results or installation is replaced.

If rendering dependencies are missing:

```powershell
.\.venv\Scripts\python.exe -m pip install -r tools\requirements-animations.txt
```

## 1. Face-on/edge-on movie from the completed final run

```powershell
.\.venv\Scripts\python.exe tools\presentation_movies.py components `
  --input "results\final_stellar_resolution_20261120_010801\run_trajectory.npz" `
  --out results\presentation\galaxy_components.gif `
  --limit 0.6
```

Use the actual run folder if its name differs. This reuses your complete 49,152-particle trajectory and does not evolve anything. Disk is cyan, bulge yellow-orange, halo pink. Main views crop the stellar region; the wide-field inset shows the extended halo. The camera frame and center are fixed from the initial disk, not refitted at every frame.

Also produced: `galaxy_components_initial.png` (for the construction slide), `galaxy_components_preview.png` (last rendered frame), and a render-settings JSON. All plots/stills are PNG; movies are GIF. Default movie: 120 display frames at 12 fps, about 10 seconds. Saved states are linearly interpolated for display only.

## 2. Native Direct | delta-v | Barnes–Hut

The delivery includes `rendered/direct_delta_v_bh.gif`, ready to use immediately, and its PNG initial/preview frames. Its two saved histories are under `movie_data/`; no repeat simulation is needed to revise the visuals. It uses a 6,144-particle demonstration drawn reproducibly from the selected 49,152-particle initial state. It is not the full-resolution validation run. The native project direct solver and native fast Barnes–Hut solver are used, not Zeno substituted under a different label.

To create/repeat those histories on your own machine:

```powershell
.\.venv\Scripts\python.exe tools\make_solver_movie_data.py `
  --source assets\initial_conditions\final_stellar_initial.npz `
  --out results\presentation\solver_pair_v1
```

This launches two animation-production runs: identical initial particles, masses, epsilon=0.009375, dt=1/512, duration=0.5, and native Barnes–Hut theta=0.7. Counts are 1,536 disk + 512 bulge + 4,096 halo. Component masses are retained, but reduced sampling has not been separately established as a stable physical galaxy. This demonstration addresses solver differences rather than observational validity. Native fast Barnes–Hut uses center-of-mass monopoles; the final high-resolution isolation used Zeno with quadrupoles, which is a different implementation.

The script warms compilation, forecasts force-only runtime, saves progress and retains completed output on Ctrl+C. It leaves your original trajectory unchanged. Use a fresh output folder; it will not overwrite a previous run. The optional `--full-resolution` uses all original particles, which may be much slower; it is deliberately not the default.

Then render (or, to reuse the bundled histories, substitute `tools\movie_data\direct_trajectory.npz` and `tools\movie_data\tree_trajectory.npz`):

```powershell
.\.venv\Scripts\python.exe tools\presentation_movies.py compare `
  --direct results\presentation\solver_pair_v1\direct_trajectory.npz `
  --tree results\presentation\solver_pair_v1\tree_trajectory.npz `
  --out results\presentation\direct_delta_v_bh.gif `
  --limit 0.6
```

The middle panel plots each displayed particle at its direct-run position, colored by the magnitude of its velocity difference. Direct and tree panels use their own actual evolving positions. All panels share one fixed projection, coordinate scale and initial origin. There is no per-run recentering or time stretching.

Default comparison displays disk+bulge particles for readability. `--show-halo` includes halo particles too. The RMS readout uses the particles selected for display. Velocity color limits stay fixed across the movie; values above the cap saturate, indicated by the colorbar extension. The automatic cap is the 99.5th percentile of sampled display errors; use `--delta-max VALUE` for a chosen physical limit. No per-frame renormalization is used.

For an edge-on version add `--view edge` and choose a different output filename. To use your own existing pair, supply its two histories; the renderer checks matching initial particle order/state, softening and timestep, and requires declared direct/tree solver metadata. It refuses unmatched histories.

## 3. Cinematic Mice renderer, once the production encounter exists

```powershell
.\.venv\Scripts\python.exe tools\presentation_movies.py encounter `
  --input "results\YOUR_ENCOUNTER\run_trajectory.npz" `
  --out results\presentation\mice_cinematic.gif `
  --start-azimuth -25 --start-elevation 35 `
  --end-azimuth 75 --end-elevation 0 --roll 0
```

Those angles are starting values, not a claimed observational fit. Use the measured viewing search to choose the final camera and `--end-time`. The camera settles during the last part of the movie while the supplied dynamics continue. All transformations apply globally; galaxies are not independently moved or reshaped.

This renderer does not construct a new encounter, correct old dynamics, add gas/star formation, or register a Hubble image. Production initial conditions and the measured spin guard remain separate. Existing low-resolution trajectories may be used for a rendering preview but must not be labeled as the new high-resolution encounter. Observation registration/crossfade is the next rendering step once the endpoint geometry is selected.

## Practical controls

- `--frames 180 --fps 15`: a 12-second movie with smoother display interpolation, at a larger file/memory cost.
- `--marker-size 4`: larger points.
- `--limit 0.5`: tighter fixed framing; outer particles can be cropped.
- `--end-time VALUE`: stop at a selected saved-data time, with no new integration.
- Choose a new GIF filename for each revision; existing GIFs are not overwritten.

GIF encoding uses Pillow and requires no ffmpeg. Rendering holds GIF frames in RAM; the default frame count avoids excessively large presentations. GIF previews use the same fixed coordinate/velocity scales as their movies.

The separate computation-time, force-error and kinematic figures discussed for the slides are not implemented in this first animation package. They will be PNG outputs when added.

`rendered/selected_model_initial.png` is a still of the actual selected 49,152-particle INITIAL state, not a later evolved snapshot. It is included for the component-construction slide. The evolving high-resolution component GIF must be rendered locally from your completed trajectory, which was not uploaded with the numerical summary.
