#!/usr/bin/env bash
# Train all 20 runs one after another, then evaluate them and print the results tables.
# Same environment variables as scripts/train.sh and scripts/eval.sh. Runs that already
# finished resume at their last step and exit almost immediately, so this is safe to
# re-run after an interruption. A run that aborts on a non-finite loss (the Möbius runs,
# by design) does not stop the sweep.
set -uo pipefail
cd "$(dirname "$0")/.."
for RUN in $(python runs.py list); do
  scripts/train.sh "${RUN}" || echo "=== ${RUN}: training exited non-zero (expected for *_mobius)" >&2
done
scripts/eval.sh
