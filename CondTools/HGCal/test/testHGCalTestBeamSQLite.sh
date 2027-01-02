#!/bin/bash
set -euo pipefail

: "${CMSSW_BASE:?Set up a CMSSW runtime first}"
test_dir="${SCRAM_TEST_PATH:-${CMSSW_BASE}/src/CondTools/HGCal/test}"
test_work_dir="$(mktemp -d "${TMPDIR:-/tmp}/hgcal-testbeam-sqlite.XXXXXXXX")"

cleanup() {
  status=$?
  if [[ "$status" -ne 0 || "${HGCAL_TESTBEAM_KEEP_OUTPUT:-0}" == 1 ]]; then
    echo "HGCal test-beam results retained in $test_work_dir"
    if [[ "$status" -ne 0 ]]; then
      find "$test_work_dir" -type f -name 'step*.log' -exec tail -n 60 {} +
    fi
  else
    rm -rf -- "$test_work_dir"
  fi
}
trap cleanup EXIT

cd "$test_work_dir"
runTheMatrix.py -w standard -l 77.3 -j 1 -t 1 --nStreams 1 --command="--accelerators cpu"

workflow_dir="$test_work_dir/77.3_HGCal_TestBeam_SQLite"
python3 "$test_dir/checkHGCalTestBeamSQLite.py" "$workflow_dir"
echo "HGCal test-beam SQLite workflow passed: five payloads and reconstructed events checked."
