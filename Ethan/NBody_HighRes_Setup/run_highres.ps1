param([string]$ZenoRoot = "", [switch]$CheckOnly, [switch]$Smoke)
$ErrorActionPreference = "Stop"
$runner = Join-Path $PSScriptRoot "run_highres.py"
$pythonArgs = @($runner)
if ($ZenoRoot) { $pythonArgs += @("--zeno-root", $ZenoRoot) }
if ($CheckOnly) { $pythonArgs += "--check-only" }
if ($Smoke) { $pythonArgs += "--smoke" }
python @pythonArgs
if ($LASTEXITCODE -ne 0) { throw "High-resolution setup stopped. The error above identifies the failed dependency or stage." }
