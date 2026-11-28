#!/usr/bin/env bash
# Verifier: run task tests and write reward to /logs/verifier/reward.txt
set -uo pipefail

mkdir -p /logs/verifier

cd /repo

# Harbor copies task tests to /tests/; stage into repo tests dir
mkdir -p tests
cp /tests/test_task_005.py tests/test_task_005.py

# Run only the task-specific test file
if python -m pytest tests/test_task_005.py -v --tb=short; then
  printf '1.0' > /logs/verifier/reward.txt
else
  printf '0.0' > /logs/verifier/reward.txt
fi
