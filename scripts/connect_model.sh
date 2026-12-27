#!/usr/bin/env bash
# Forward the model server on the GPU box to this machine: http://127.0.0.1:8765
# Keep this running while you use the dashboard, then start the API with PIVOT_MODEL_URL=http://127.0.0.1:8765
# GPU host: $PIVOT_GPU_HOST, or the first line of scripts/.gpu_host (not committed), e.g. user@203.0.113.5
host="${PIVOT_GPU_HOST:-$(head -n1 "$(dirname "$0")/.gpu_host" 2>/dev/null)}"
[ -n "$host" ] || { echo "Set PIVOT_GPU_HOST or write user@host into scripts/.gpu_host" >&2; exit 1; }
exec ssh -N -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes -L 8765:127.0.0.1:8765 "$host"
