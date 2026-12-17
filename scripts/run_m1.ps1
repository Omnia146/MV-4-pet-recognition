# Run the whole Milestone 1 pipeline in order. Usage: .\scripts\run_m1.ps1 [python.exe path]
param([string]$py = ".\.venv\Scripts\python.exe")
$ErrorActionPreference = "Stop"
foreach ($s in "m1_01_data_splits", "m1_02_preprocessing", "m1_03_extract_features", "m1_04_knn", "m1_05_mrmr", "m1_06_cost", "m2_05_diagrams", "report_m1") {
    Write-Host "=== $s ==="
    & $py "scripts\$s.py"
    if ($LASTEXITCODE -ne 0) { throw "$s failed" }
}
