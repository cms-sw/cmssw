#!/bin/bash
# The validator accepts a candidate whose trackster is in a second product, and rejects a wrong track or map input.
CFG=${SCRAM_TEST_PATH}/testTICLCandidateValidator_cfg.py

cmsRun ${CFG} || { echo "FAIL: candidate with a trackster in a second product"; exit 1; }

expectFailure() {
  local message=$1
  shift
  if cmsRun ${CFG} "$@" > log.txt 2>&1; then
    echo "FAIL: cmsRun $* succeeded"
    exit 1
  fi
  grep -q "category 'Configuration'" log.txt && grep -q "${message}" log.txt ||
    { cat log.txt; echo "FAIL: no Configuration exception '${message}' for $*"; exit 1; }
}
expectFailure "a candidate track is in the product" recoTracks=testEvent:other
expectFailure "an associator map indexes the tracksters" mapsOnOwnTracksters=True
echo "OK"
