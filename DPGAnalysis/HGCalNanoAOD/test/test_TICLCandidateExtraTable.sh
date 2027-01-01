#!/bin/bash
# The extra table reads the trackster of a candidate from its own product, and warns once when that product is missing.
CFG=${SCRAM_TEST_PATH}/testTICLCandidateExtraTable_cfg.py
cmsRun ${CFG} || { echo "FAIL: write job"; exit 1; }
cmsRun ${CFG} readFile=True > read.log 2>&1 || { cat read.log; echo "FAIL: read job"; exit 1; }
warnings=$(grep -c "of a candidate is not in the event" read.log)
[ "${warnings}" -eq 1 ] || { cat read.log; echo "FAIL: ${warnings} warnings, expected 1"; exit 1; }
python3 ${SCRAM_TEST_PATH}/checkTICLCandidateExtraTable.py || { echo "FAIL: table values"; exit 1; }
echo "OK"
