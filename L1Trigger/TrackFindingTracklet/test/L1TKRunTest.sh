#!/bin/bash
set -e
# =============================================================================
# L1 Track CI Run Unit Test
#
# Runs each algorithm in ALGOS on one dataset, all in parallel:
#   HYBRID, HYBRID_NEWKF                   -> ttbar+PU200          (prompt tracking)
#   HYBRID_DISPLACED, HYBRID_SIM_DISPLACED -> displacedSUSY+PU200  (displaced tracking)
# Per algorithm: copy + edit cfg/plot macro/makeHists -> cmsRun -> makeHists.csh.
# Then compares the results with L1TKComparisonTest.py; the event count decides the check:
#   exactly 10 events -> light check against a fixed 10-event reference
#   750+ events       -> full check against the IB results (-i) and the long-term baseline
# Passes if every algorithm produces a non-empty results.out and the comparison passes.
#
# COMMAND-LINE ARGS:
#   -e <num-events>     events per algorithm (default: 10)
#   -j <threads>        threads per cmsRun (default: 1); one cmsRun per algorithm
#                       in ALGOS runs at once, so total cores = (number of ALGOS) x <threads>
#   -i <IB results dir> IB results for the full comparison (heavy runs only)
#
# HOW TO USE:
#   Input files are read by LFN. Run locally with a grid proxy until the
#   datasets are staged at the external (CI) site.
#   Registered in .../test/BuildFile.xml as L1TKRunTest (light: -e 10, for PRs).
#   For IB / heavy runs, set -e 750 there and add -i <IB results dir>. Then from src/:
#       scram b runtests                  (all registered tests)
#       scram b runtests_L1TKRunTest      (this test only)
#   Outputs go to <working dir>/<ALGO>/, i.e. under SCRAM:
#       $CMSSW_BASE/unit_tests/<TestName>/<ALGO>/
# =============================================================================

# =============================================================================
# CONFIGURATION
# =============================================================================
TEST_DIR="$CMSSW_BASE/src/L1Trigger/TrackFindingTracklet/test"
ORIG_CWD="$PWD"
# Algorithms to run (each in parallel). Remove entries to run a subset.
ALGOS=(HYBRID HYBRID_NEWKF HYBRID_DISPLACED HYBRID_SIM_DISPLACED)

EVENTS=10
JOBS=1
IB_DIR=""
while getopts "e:j:i:" opt; do
    case "$opt" in
        e) EVENTS="$OPTARG" ;;
        j) JOBS="$OPTARG" ;;
        i) IB_DIR="$OPTARG" ;;
    esac
done

# Input files (LFNs), written as Python list entries and pasted directly into
# cms.untracked.vstring(...) in the cfg. The shared directory is held in a
# variable, which bash fills in inside the double-quoted list.
# The lists cover at least 750 events per dataset; cmsRun stops once maxEvents is reached.
#
# ttbar+PU200 checks prompt tracking (HYBRID, HYBRID_NEWKF).
# From /RelValTTbar_14TeV/CMSSW_20_0_0_patch1-PU_150X_mcRun4_realistic_v1_STD_D121_RegeneratedGS_PU_20260904_125332_RV11-v1/GEN-SIM-DIGI-RAW
TTBAR_DIR="/store/relval/CMSSW_20_0_0_patch1/RelValTTbar_14TeV/GEN-SIM-DIGI-RAW/PU_150X_mcRun4_realistic_v1_STD_D121_RegeneratedGS_PU_20260904_125332_RV11-v1/2830000"
MC_FILES_PROMPT="
    '$TTBAR_DIR/00cab4a6-f121-4d1d-a394-b2f60eacacae.root',
    '$TTBAR_DIR/0499f31c-7f9e-4297-83b6-2e75f8e50aa6.root',
    '$TTBAR_DIR/0607b50c-9f95-4a85-8c2a-f96aea3442cf.root',
    '$TTBAR_DIR/06f6b789-aef3-44ad-8188-87890fe78688.root',
    '$TTBAR_DIR/07b5198b-2c50-4fe2-8e01-6817c42d0cc1.root',
    '$TTBAR_DIR/07c0b915-f17c-4598-9b3b-ee16c2e9ce6f.root',
    '$TTBAR_DIR/08b969ac-9516-449f-9554-4d8d7d9ab0eb.root',
    '$TTBAR_DIR/095a8cfe-2d80-4e55-99df-b3bc66081728.root',
"

# displacedSUSY+PU200 checks displaced tracking (HYBRID_DISPLACED, HYBRID_SIM_DISPLACED).
# From /RelValDisplacedSUSY_14TeV/CMSSW_20_0_0_patch1-PU_150X_mcRun4_realistic_v1_STD_D121_RegeneratedGS_PU_20260904_125332_RV11-v1/GEN-SIM-DIGI-RAW
DISPLACED_DIR="/store/relval/CMSSW_20_0_0_patch1/RelValDisplacedSUSY_14TeV/GEN-SIM-DIGI-RAW/PU_150X_mcRun4_realistic_v1_STD_D121_RegeneratedGS_PU_20260904_125332_RV11-v1/2830000"
MC_FILES_DISPLACED="
    '$DISPLACED_DIR/07110df8-02c7-43af-a201-37b28bbaa4ee.root',
    '$DISPLACED_DIR/0aba18e9-cc85-4b14-8d33-0b9dd80c4f28.root',
    '$DISPLACED_DIR/0cf787c3-2cec-44ed-bbb2-2a160bfddac9.root',
    '$DISPLACED_DIR/0e9d5abe-f07a-4889-94a4-79f267840132.root',
    '$DISPLACED_DIR/1061fc6c-b99e-4bdf-812c-c79fee651ff6.root',
    '$DISPLACED_DIR/10d33869-c17b-4d79-8afe-bc2980f0e7f8.root',
    '$DISPLACED_DIR/11dd4ad0-91d2-4535-abd0-064f6758e202.root',
    '$DISPLACED_DIR/14875c8f-47ea-420d-8513-0950002c3291.root',
    '$DISPLACED_DIR/167448b7-98b9-4569-b95e-d164c63c1808.root',
    '$DISPLACED_DIR/170fa482-2023-4525-b232-94dbf19e4bdd.root',
    '$DISPLACED_DIR/1740e128-54a9-4ce8-974f-7a06f0309234.root',
    '$DISPLACED_DIR/17bf2838-776c-4159-8dd4-e3e627744558.root',
    '$DISPLACED_DIR/18cda69a-6c07-4ad3-a0f7-1d5cc9cc1f2e.root',
    '$DISPLACED_DIR/18facaaf-13eb-4e06-bb78-98ee1da19534.root',
    '$DISPLACED_DIR/1e03bf90-aa3e-4094-8abd-f22b5c732975.root',
"

# =============================================================================
# HELPERS
# =============================================================================

# Copy a file, apply a sed -E edit, and fail loudly if the edit didn't land
# (e.g. if the line being replaced is ever renamed or reformatted upstream).
copy_and_edit() {   # <source> <destination> <sed-expression> <grep-check>
    cp "$1" "$2"
    sed -i -E "$3" "$2"
    grep -q "$4" "$2" || { echo "ERROR: edit '$3' did not apply to $2"; exit 1; }
}

# Stage 1a: give each algorithm its own edited copies, so parallel jobs never
# share a file and nothing is written under src/.
setup_job() {
    local ALGO=$1 DIR="$ORIG_CWD/$1"
    # cfg: select the algorithm
    copy_and_edit "$TEST_DIR/L1TrackNtupleMaker_cfg.py" "$DIR/job_cfg.py" \
        "s|L1TRKALGO = 'HYBRID'|L1TRKALGO = '$ALGO'|" "^L1TRKALGO = '$ALGO'"

    # Plot macro: its useDisplacedTrkCuts switch is turned on for displaced algorithms
    # (the pt and eta selection stays the macro default). Must keep its name -- ROOT calls
    # the function matching the file name.
    local CUTS=false
    [[ "$ALGO" = *DISPLACED* ]] && CUTS=true
    copy_and_edit "$TEST_DIR/L1TrackNtuplePlot.C" "$DIR/L1TrackNtuplePlot.C" \
        "s/(bool useDisplacedTrkCuts = )(true|false)/\1$CUTS/" "bool useDisplacedTrkCuts = $CUTS"

    # makeHists.csh: point the ROOT call at this job's macro copy
    copy_and_edit "$TEST_DIR/makeHists.csh" "$DIR/makeHists.csh" \
        "s|\\\$CMSSW_BASE/src/L1Trigger/TrackFindingTracklet/test/L1TrackNtuplePlot\.C|$DIR/L1TrackNtuplePlot.C|" \
        "$DIR/L1TrackNtuplePlot.C"

    # Append overrides to the END of job_cfg.py: the cfg runs top to bottom, so
    # these last assignments win over the defaults set earlier in the file.
    cat >> "$DIR/job_cfg.py" <<EOF
process.TFileService.fileName = cms.string('$DIR/histos.root')
process.maxEvents = cms.untracked.PSet(input = cms.untracked.int32($EVENTS))
process.options.numberOfThreads = cms.untracked.uint32($JOBS)
process.options.numberOfStreams = cms.untracked.uint32(0)
EOF
}

# Stage 1b: point the cfg at this algorithm's input files, then run L1 tracking.
run_cmsrun() {
    local ALGO=$1 DIR="$ORIG_CWD/$1" FILES="$MC_FILES_PROMPT"
    [[ "$ALGO" = *DISPLACED* ]] && FILES="$MC_FILES_DISPLACED"
    echo "--- cmsRun: algo=$ALGO ---"

    echo "process.source.fileNames = cms.untracked.vstring($FILES)" >> "$DIR/job_cfg.py"

    cd "$DIR" && cmsRun job_cfg.py
    echo "--- cmsRun $ALGO: SUCCESS ---"
}

# Stage 2: make plots and results.out. tcsh/ROOT can exit 0 on failure,
# so check results.out explicitly.
run_makehists() {
    local DIR="$ORIG_CWD/$1"
    echo "--- makeHists: algo=$1 ---"
    cd "$DIR" && tcsh makeHists.csh histos.root
    [ -s results.out ] || { echo "FAILURE - results.out missing or empty for $1"; exit 1; }
    echo "--- makeHists $1: SUCCESS ---"
}

# One algorithm end to end. Kept as plain sequential lines (not &&) so that
# set -e still applies inside each step.
run_pipeline() {
    setup_job "$1"
    run_cmsrun "$1"
    run_makehists "$1"
}

# =============================================================================
# MAIN
# =============================================================================

# Output dirs must exist before launching, since each job's log is written there
for a in "${ALGOS[@]}"; do mkdir -p "$ORIG_CWD/$a"; done

declare -A PIDS
for a in "${ALGOS[@]}"; do
    run_pipeline "$a" > "$ORIG_CWD/$a/unit_test_run.log" 2>&1 &
    PIDS[$a]=$!
done

# Collect results. On success print one line per algorithm; on failure print
# that algorithm's full log, since on Jenkins only stdout/stderr is kept.
OVERALL_FAIL=0
for a in "${ALGOS[@]}"; do
    if wait "${PIDS[$a]}"; then
        echo "$a: SUCCESS"
    else
        OVERALL_FAIL=1
        echo ""
        echo "================ $a: FAILURE -- log follows ================"
        cat "$ORIG_CWD/$a/unit_test_run.log"
    fi
done

echo ""
if (( OVERALL_FAIL )); then
    echo "=== RUN: FAILURE ==="
    exit 1
fi
echo "=== RUN: SUCCESS ==="

# Compare this run's results right away (the event count decides light or full check)
"$TEST_DIR/L1TKComparisonTest.py" -p "$ORIG_CWD" ${IB_DIR:+-i "$IB_DIR"}