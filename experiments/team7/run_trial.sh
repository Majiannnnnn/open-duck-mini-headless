#!/usr/bin/env bash
# Run from the project root after activating the GPU environment.
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 || (${3:-} != "" && ${3:-} != --plan) ]]; then
    echo "Usage: bash $0 CONFIG NEW_OUTPUT_DIRECTORY [--plan]" >&2
    exit 2
fi
config=$1
out=$2
plan=$(JAX_PLATFORMS=cpu python -m miniduck.cli train --config "$config" --output "$out/train" --plan)
python -c '
import json, sys
plan = json.loads(sys.argv[1])
if plan["baseline"] not in ("team7_balance_v1", "team7_slow_forward_v1", "team7_in_place_v1", "team7_steady_v1"):
    raise SystemExit("Use a Team7 fixed-cadence config for this review.")
p = plan["ppo"]
print(plan["baseline"], p["num_envs"], "environments,", p["num_timesteps"], "samples")
print("Checkpoint steps", plan["expected_checkpoint_steps"])
' "$plan"
if [[ ${3:-} == --plan ]]; then
    exit 0
fi
export JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python -c 'import jax; print(jax.devices()); assert jax.default_backend() == "gpu"'
mkdir -p -- "$(dirname "$out")"
mkdir -- "$out"
printf '%s\n' "$plan" > "$out/plan.json"
if git rev-parse --verify HEAD >/dev/null 2>&1; then
    git rev-parse HEAD > "$out/commit.txt"
fi
python -u -m miniduck.cli train --config "$config" --output "$out/train" 2>&1 | tee "$out/train.log"
JAX_PLATFORMS=cpu python -u -m miniduck.step_review "$out/train" "$out/review" --extended 2>&1 | tee "$out/review.log"
