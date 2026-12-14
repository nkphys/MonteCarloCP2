#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
CODE_DIR=$(cd -- "$SCRIPT_DIR/../.." && pwd)
CONFIG="${2:-$SCRIPT_DIR/model_parameters.inp}"
RUN_DIR="${1:-$SCRIPT_DIR/runs/run_$(date +%Y%m%d_%H%M%S)}"

# The generator refuses to overwrite existing inputs or results.
python3 "$SCRIPT_DIR/generate_inputs.py" --config "$CONFIG" --output "$RUN_DIR"
RUN_DIR=$(cd -- "$RUN_DIR" && pwd)
make -C "$CODE_DIR" MC_CP2
# Keep the executable used for this run beside the complete input snapshot.
cp "$CODE_DIR/MC_CP2" "$RUN_DIR/MC_CP2"
sha256sum "$CODE_DIR/main.cpp" "$CODE_DIR/src/PTMCEngine.h" "$CODE_DIR/src/ParametersEngine.h" \
          "$CODE_DIR/src/StaticStructureFactor.h" > "$RUN_DIR/engine_source_sha256.txt"

cd -- "$RUN_DIR"
printf 'Run directory: %s\n' "$RUN_DIR"
./MC_CP2 input.inp 2>&1 | tee run.log
if compgen -G 'MicrostateNo_*_LocalObs_*.txt' > /dev/null; then
    python3 "$SCRIPT_DIR/analyze_snapshots.py" "$RUN_DIR"
fi
