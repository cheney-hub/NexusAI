# 一键演示：NexusAI + SO-101 分拣上料（离线仿真）
# 在仓库根目录执行： powershell -ExecutionPolicy Bypass -File .\实践\run_demo.ps1

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

Write-Host "== 1) 正常运行：处理 3 个零件 ==" -ForegroundColor Cyan
python -B .\实践\pick_place_nexus.py --simulate --parts 3

Write-Host "`n== 2) 清理后模拟崩溃：第 1 件后中断 ==" -ForegroundColor Cyan
Remove-Item .\实践\demo\*.json -Force -ErrorAction SilentlyContinue
python -B .\实践\pick_place_nexus.py --simulate --parts 3 --crash-after 1
if ($LASTEXITCODE -ne 3) { throw "expected crash exit code 3" }

Write-Host "`n== 3) 从 checkpoint 恢复：只处理剩余零件 ==" -ForegroundColor Cyan
python -B .\实践\pick_place_nexus.py --simulate --parts 3 --resume

Write-Host "`n== 完成。查看汇总：.\实践\demo\summary.json ==" -ForegroundColor Green
