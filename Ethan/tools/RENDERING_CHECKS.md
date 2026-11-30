# Rendering checks

- Completed native solver comparison: 6,144 particles, 1,536 disk + 512 bulge + 4,096 halo; t=0..0.5, dt=1/512, Barnes–Hut theta=0.7. The two solvers started with identical particle arrays.
- Rendered the actual 120-frame comparison GIF, with an infinite loop and PNG stills.
- Component renderer exercised on the existing halo-refined trajectory and on the selected 49,152-particle initial state.
- Encounter renderer exercised on the earlier corrected-spin 16,384-particle trial as a software check. No high-resolution Mice production run is claimed.
- Checked interpolation at saved times, camera/disk-frame orthogonality, and rejection of deliberately mismatched initial conditions.
- Pipeline smoke tests used a tiny 96-particle system; those test movies are not included as scientific output.
- Source files compile. No existing user solver code was altered.

The included 49,152-particle component PNG is t=0. The full late-time 49,152-particle trajectory is local to the user and was not available here; its evolving component GIF must be rendered locally with the documented command.
