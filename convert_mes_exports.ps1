# Convert the four MES NT exports into dated tick datasets under output/datasets/.
$ErrorActionPreference = "Stop"
$py = ".\venv\Scripts\python.exe"

$jobs = @(
  @{
    Src = "C:\Users\Dylan\Downloads\MES_03-26_2025-12-11_to_2026-03-12\MES 03-26.Last.txt"
    Out = "output/datasets/tick_mes_2025-12-11_to_2026-03-12"
  },
  @{
    Src = "C:\Users\Dylan\Downloads\MES_06-26_2026-03-12_to_2026-06-11\MES 06-26.Last.txt"
    Out = "output/datasets/tick_mes_2026-03-12_to_2026-06-11"
  },
  @{
    Src = "C:\Users\Dylan\Downloads\MES_09-26_2026-06-11_to_2026-09-10\MES 09-26.Last.txt"
    Out = "output/datasets/tick_mes_2026-06-11_to_2026-09-10"
  },
  @{
    Src = "C:\Users\Dylan\Downloads\MES_12-26_2026-09-10_to_2026-10-30\MES 12-26.Last.txt"
    Out = "output/datasets/tick_mes_2026-09-10_to_2026-10-30"
  }
)

foreach ($j in $jobs) {
  Write-Host "==== $($j.Out) ====" -ForegroundColor Cyan
  & $py convert_ticks.py $j.Src --instrument mes --out $j.Out
  if ($LASTEXITCODE -ne 0) { throw "convert failed for $($j.Src)" }
}

Write-Host "All MES converts done." -ForegroundColor Green
