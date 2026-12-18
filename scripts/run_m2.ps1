# Run the whole Milestone 2 pipeline in order (several hours on a laptop GPU). Usage: .\scripts\run_m2.ps1 [python.exe path]
param([string]$py = ".\.venv\Scripts\python.exe")
$ErrorActionPreference = "Stop"
foreach ($s in "m2_01_classifiers", "m2_02_random_search", "m2_03_semantic", "m2_04_instance", "m2_05_diagrams", "m2_06_cost_figure", "report_m2") {
    Write-Host "=== $s ==="
    & $py "scripts\$s.py"
    if ($LASTEXITCODE -ne 0) { throw "$s failed" }
}
