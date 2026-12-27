# One command for the demo:  powershell -ExecutionPolicy Bypass -File scripts/demo.ps1
# Builds the web app if needed, opens the SSH tunnel to the GPU box, starts the API (which also serves the web app on
# one port), checks the model server, and opens the browser. If the model server is unreachable the dashboard still
# works: live generations replay the last real answer from the cache and are marked as cached.
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = if (Test-Path "$root\.venv\Scripts\python.exe") { "$root\.venv\Scripts\python.exe" } else { "python" }
$hostFile = Join-Path $PSScriptRoot ".gpu_host"
$gpu = if ($env:PIVOT_GPU_HOST) { $env:PIVOT_GPU_HOST } elseif (Test-Path $hostFile) { (Get-Content $hostFile -TotalCount 1).Trim() } else { throw "Set PIVOT_GPU_HOST or write user@host into scripts/.gpu_host" }

function Test-Url($url, $sec = 4) { try { (Invoke-WebRequest -UseBasicParsing $url -TimeoutSec $sec).StatusCode -eq 200 } catch { $false } }

Write-Host "[1/5] web app" -ForegroundColor Cyan
if (-not (Test-Path "web\dist\index.html")) { Push-Location web; npm run build; Pop-Location }
if (-not (Test-Path "web\dist\index.html")) { Write-Host "  build failed: cannot continue" -ForegroundColor Red; exit 1 }
Write-Host "  built"

Write-Host "[2/5] tunnel to the model server on $gpu" -ForegroundColor Cyan
$tunnelUp = (Test-NetConnection 127.0.0.1 -Port 8765 -WarningAction SilentlyContinue).TcpTestSucceeded
if (-not $tunnelUp) {
  Start-Process -FilePath ssh -ArgumentList "-N","-o","ServerAliveInterval=30","-o","ExitOnForwardFailure=yes","-L","8765:127.0.0.1:8765",$gpu -WindowStyle Hidden
  Start-Sleep 5
}
$modelOk = Test-Url "http://127.0.0.1:8765/health" 6
if ($modelOk) { Write-Host "  model server reachable" -ForegroundColor Green }
else { Write-Host "  model server NOT reachable. On the GPU box run:  cd ~/pivot_train; tmux new -s serve; PYTHONPATH=shim python serve_model.py --model outputs/merged --port 8765   (live generation will replay cached answers until then)" -ForegroundColor Yellow }

Write-Host "[3/5] API" -ForegroundColor Cyan
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*pivot.api.server*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
Start-Sleep 1
$env:PYTHONPATH = "$root\src"; $env:PIVOT_REAL_OFFLINE = "1"; $env:PIVOT_MODEL_URL = "http://127.0.0.1:8765"
Start-Process -FilePath $py -ArgumentList "-m","pivot.api.server" -WorkingDirectory $root -RedirectStandardOutput "$root\out\api.log" -RedirectStandardError "$root\out\api.err" -WindowStyle Hidden
$up = $false
for ($i = 0; $i -lt 30; $i++) { Start-Sleep 1; if (Test-Url "http://127.0.0.1:8000/api/health" 3) { $up = $true; break } }
if (-not $up) { Write-Host "  API did not start; see out\api.err" -ForegroundColor Red; exit 1 }
Write-Host "  API up on http://127.0.0.1:8000" -ForegroundColor Green

Write-Host "[4/5] checks" -ForegroundColor Cyan
$st = Invoke-RestMethod "http://127.0.0.1:8000/api/model/status" -TimeoutSec 8
Write-Host ("  model: configured={0} reachable={1}" -f $st.configured, $st.ok)
$sc = Invoke-RestMethod "http://127.0.0.1:8000/api/scorecards" -TimeoutSec 20
Write-Host ("  scorecards loaded: {0}" -f (($sc.PSObject.Properties.Name) -join ", "))

Write-Host "[5/5] opening the browser" -ForegroundColor Cyan
Start-Process "http://127.0.0.1:8000/"
Write-Host "Ready. Landing: http://127.0.0.1:8000/   Dashboard: http://127.0.0.1:8000/dashboard" -ForegroundColor Green
