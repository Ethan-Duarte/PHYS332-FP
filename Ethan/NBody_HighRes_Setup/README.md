# N-Baddies high-resolution setup

Extract beside your existing project files in Ethan. The package creates its own NBody_HighRes_Setup directory. The launcher creates a new timestamped directory beneath Ethan/results. The default run contains 65,536 interacting particles and integrates through t=3.25, with an output every 1/64 and a fixed timestep of 1/512. No full high-resolution evolution was performed while preparing this kit.

## PowerShell from Ethan

    Expand-Archive -LiteralPath .\NBody_HighRes_Setup.zip -DestinationPath .
    powershell -ExecutionPolicy Bypass -File .\NBody_HighRes_Setup\run_highres.ps1 -CheckOnly
    powershell -ExecutionPolicy Bypass -File .\NBody_HighRes_Setup\run_highres.ps1

The Python used in PowerShell needs NumPy. The default WSL distribution needs Python 3, NumPy, SciPy, Matplotlib, Pillow, gcc and the configured Zeno programs and libraries used for the previous reference construction. If those Python packages are absent, install them in your existing WSL Python environment. The program prints specific missing tools. It checks ZENO_REFERENCE in WSL, then the standard home-relative installation nbody-tools/zeno-reference. If your installation lives elsewhere, pass its actual Linux path with -ZenoRoot. Example command structure:

    powershell -ExecutionPolicy Bypass -File .\NBody_HighRes_Setup\run_highres.ps1 -ZenoRoot "/your/actual/zeno/root"

Replace that placeholder with the existing configured directory. Git on Windows is unnecessary. Dependencies are checked before generation. Run -Smoke to generate the full particle count but integrate only eight steps, saving a separate results directory. The full encounter generates its own initial conditions again.

## Physical and numerical choices

Per galaxy: 12,288 disk + 4,096 bulge + 16,384 halo. Component masses remain 0.1875, 0.0625 and 1.0. The retained control's exact galaxy center positions, bulk velocities and measured disk spin poles are copied into the new encounter. Pink A is simulation ID 0 at i=20°, node=145° in the physical mirrored frame. Cyan B is ID 1 at i=25°, node=20°. The same sampled progenitor is used for both galaxies as in the reduced encounter. Particles are generated independently at the higher count, with seeds bulge=42, halo=43, disk=44. Repeated-particle data are used only in the local software regression and are discarded.

Construction uses the recovered Zeno reference recipe with its documented B13 radial derivative correction, original alpha=12 disk, height=0.0075, cutoff=1, and approximate isothermal-sheet vertical velocities. This is a fresh realization of the recovered sheet recipe. Exact phase-space correspondence with the old sample and equilibrium are unverified. Radial and vertical distributions should be reviewed if the higher-resolution morphology changes. The older vertical-Jeans-corrected model and the wider production progenitor have different construction histories and are separate models.

Evolution uses Plummer epsilon=0.0075, G=1, theta=0.5, BH86 opening, quadrupoles and double precision. It integrates in the unreflected parent numerical frame, then returns positions and velocities to the retained physical mirrored frame. The generator, initial state and executable provenance are saved. A platform-specific executable hash is recorded without requiring it to equal a Linux binary built on another machine.

Keep the computer awake during evolution. tree.log in the results directory contains step-by-step progress. encounter.snap remains the full saved-body output. An interrupted evolution needs inspection of its last saved state before continuation; this launcher starts a fresh run.

## Outputs and review

The automatic comparison uses the same physical line of sight (azimuth 83.9931°, elevation +7.1157°). It measures median bulge centers and the first sampled separation minimum before t=2.4. The preview is made 0.71875 time units after that minimum. One proper in-plane rotation, translation and shared scale align the two nuclei. Both tails and each galaxy retain their relative structure.

overlay.jpg shows the observation above the high-resolution overlay. matched.json records inner-axis error, both tail errors, supported slices and stellar velocity checks using the recovered analysis. It also records the projected separation under the original physical scale. An outer tail with four times as many particles changes the occupancy of the earlier slices. Compare geometry and density, as well as the scalar offsets. A higher-resolution result may differ dynamically and must be reviewed before replacing the accepted presentation candidate.

Return return_to_chat.zip. It contains the overlay, metrics, configuration and nine stellar frames around the matched epoch. Keep stellar_trajectory.npz and encounter.snap locally for animation and further checks.

## Tests completed while building

Python syntax and command-line help passed. Full 65,536-particle assembly was exercised with a discarded controlled fixture. Counts, masses and both disk poles passed. The preview and export were exercised against recovered low-resolution trajectory data. Windows PowerShell execution, fresh Zeno component generation on the user's installation and full high-resolution evolution remain pending. Tests do not establish scientific validation.

## References

Zeno source and build instructions, Joshua E. Barnes, recovered source revision e3f40434f4ba4bb4efd684892a5013b6ddd7fdc1. https://github.com/joshuabarnes/zeno/tree/e3f40434f4ba4bb4efd684892a5013b6ddd7fdc1

Privon et al. (2013), Dynamical Modeling of Galaxy Mergers Using Identikit. Published mass-model and encounter context. The current fitted view and modified A inclination are project choices. https://arxiv.org/abs/1305.5865

Wild et al. (2014), The Mice at play in the CALIFA survey. Stellar nuclear and straight-tail velocity checks, disk/bar observational orientation and its limitations. https://doi.org/10.1051/0004-6361/201321624
