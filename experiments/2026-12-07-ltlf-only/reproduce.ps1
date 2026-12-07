param([string]$Python = 'python')
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    & $Python -u run_ablation.py --dataset all
    if ($LASTEXITCODE -ne 0) { throw 'Ablation failed.' }
    & $Python -u summarize.py
    if ($LASTEXITCODE -ne 0) { throw 'Bootstrap failed.' }
    & $Python -u verify_checkpoints.py
    if ($LASTEXITCODE -ne 0) { throw 'Checkpoint verification failed.' }
} finally {
    Pop-Location
}
