#!/usr/bin/env bash
# Oracle: apply the reference solution patch inside the container.
set -euo pipefail

cd /repo
git apply --whitespace=nowarn /solution/patch.diff
