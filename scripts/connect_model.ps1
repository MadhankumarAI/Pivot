# Forward the model server on the GPU box to this machine: http://127.0.0.1:8765
# Keep this window open while you use the dashboard, then start the API with $env:PIVOT_MODEL_URL = "http://127.0.0.1:8765"
$hostFile = Join-Path $PSScriptRoot ".gpu_host"
$gpuHost = if ($env:PIVOT_GPU_HOST) { $env:PIVOT_GPU_HOST } elseif (Test-Path $hostFile) { (Get-Content $hostFile -TotalCount 1).Trim() } else { throw "Set PIVOT_GPU_HOST or write user@host into scripts/.gpu_host" }
ssh -N -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes -L 8765:127.0.0.1:8765 $gpuHost
