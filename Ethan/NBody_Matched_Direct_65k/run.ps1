param([switch]$PlotTree,[switch]$Compare)
$ErrorActionPreference = "Stop"
$Ethan = (Resolve-Path ".").Path
$base = Join-Path $Ethan "results\mice_highres_20261129_193253"
$out = Join-Path $Ethan "results\mice_direct_65536_i20"
$inputState = Join-Path $base "initial_particles.npz"
$treeStars = Join-Path $base "stellar_trajectory.npz"
$direct = Join-Path $out "run_trajectory.npz"
$python = Join-Path $Ethan ".venv\Scripts\python.exe"
if (!(Test-Path -LiteralPath $python)) { $python = (Get-Command python -ErrorAction Stop).Source }
if (!(Test-Path -LiteralPath (Join-Path $Ethan "validation_suite\run_control.py"))) { throw "Start in the Ethan folder containing validation_suite\run_control.py." }
if ($Compare -or $PlotTree) {
    $plotArgs = @((Join-Path $PSScriptRoot "structure.py"), "--tree", $treeStars)
    if ($Compare) {
        $plotArgs += @("--direct",$direct,"--out",(Join-Path $Ethan "results\mice_structure_direct_tree"))
    } else {
        $plotArgs += @("--out",(Join-Path $Ethan "results\mice_structure_tree"))
    }
    & $python @plotArgs
    if ($LASTEXITCODE -ne 0) { throw "Structure measurement stopped." }
    return
}
if (Test-Path -LiteralPath $out) { throw "Output already exists. Inspect that run before starting another." }
& $python (Join-Path $PSScriptRoot "verify_initial.py") $base
if ($LASTEXITCODE -ne 0) { throw "Initial-state check failed. The direct run has not started." }
$threads = & $python -c "import numba; print(min(4,numba.config.NUMBA_NUM_THREADS))"
if ($LASTEXITCODE -ne 0) { throw "Use the project Python environment with NumPy and Numba installed." }
& $python -u .\validation_suite\run_control.py $inputState --repo-root . --mode replay-initial --solver direct --kernel plummer --G 1 --epsilon 0.0075 --dt 0.001953125 --duration 3.25 --save-interval 0.015625 --threads $threads --out $out
if ($LASTEXITCODE -ne 0) { throw "Direct solver stopped. Preserve its output and last checkpoint." }
