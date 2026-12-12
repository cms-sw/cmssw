#!/bin/bash

# Usage: test_makeMETValidationPlots.sh [workflow id] (or WORKFLOW=<id> test_makeMETValidationPlots.sh)
# Runs test for MET and MHT validation for HLT and offline sequences using a 200PU Wprime sample

function die { echo "$1: status $2"; exit $2; }

LOCAL_TEST_DIR="${LOCAL_TEST_DIR:-${PWD}}"
NEVENTS=10
NTHREADS=4
SCRIPT="makeMETValidationPlots.py"

DEFAULT_WORKFLOW="38734.101" # RelValWprimeToLNu_M2000_14TeV
WORKFLOW="${1:-${WORKFLOW:-${DEFAULT_WORKFLOW}}}"

# HLT part
HLTSEQ="75e33"
HLTVALIDSEQ="@hltValidation"
HLTPROC="HLTX"

REDIRECTOR="root://eoscms.cern.ch/" # root://cms-xrd-global.cern.ch

# Input file: the latest pre-release with the sample is used if found, otherwise this default
DEFAULT_INPUT="/store/relval/CMSSW_20_1_0_pre5/RelValWprimeToLNu_M2000_14TeV/GEN-SIM-DIGI-RAW/PU_200X_mcRun4_realistic_v1_STD_D128_RegeneratedGS_PU_20261031_202411_RV37-v1/2830000/f4eac0c7-c50a-4488-8ed7-9d14aebff412.root"
RELVAL_DIR="/store/relval"
SAMPLE="RelValWprimeToLNu_M2000_14TeV"

# Input files cannot be read by a release older than the one that produced them, so the search is capped at the running
# release ${CMSSW_VERSION}: CUR_X, CUR_Y are its X, Y and, for a pre-release CMSSW_X_Y_0_preW, CUR_W is its W (empty for
# a full release or an IB, which have no cap on W within CMSSW_X_Y).
CUR_X=""; CUR_Y=""; CUR_W=""
if [[ "${CMSSW_VERSION}" =~ ^CMSSW_([0-9]+)_([0-9]+)_ ]]; then
    CUR_X="${BASH_REMATCH[1]}"
    CUR_Y="${BASH_REMATCH[2]}"
    if [[ "${CMSSW_VERSION}" =~ ^CMSSW_[0-9]+_[0-9]+_0_pre([0-9]+) ]]; then
        CUR_W="${BASH_REMATCH[1]}"
    fi
fi

# Succeeds if CMSSW_X_Y_0_preW (arguments X Y W) is not newer than the running release (see CUR_X, CUR_Y, CUR_W)
function release_not_newer {
    local x=$1 y=$2 w=$3
    [ -n "${CUR_X}" ] && [ "${x}" -eq "${CUR_X}" ] || return 1
    [ "${y}" -lt "${CUR_Y}" ] && return 0
    [ "${y}" -eq "${CUR_Y}" ] && { [ -z "${CUR_W}" ] || [ "${w}" -le "${CUR_W}" ]; }
}

# Looks for the first file of the pileup GEN-SIM-DIGI-RAW sample in the pre-releases CMSSW_X_Y_0_preW of ${RELVAL_DIR}
# (Z is fixed to 0) that are not newer than the running release. It starts at X_Y of the running release, with W going
# from min(highest W available, CUR_W) down to 0 (from the highest W available if CUR_W is empty). If none of them has
# the sample, Y is decreased by one (down to 0), with W going again from its highest value down to 0. Within a release,
# the first folder PU_200X_mcRun4* with the geometry number (_D<number>_) of the workflow, GEOM_D, is used.
# On success, sets INPUT; otherwise uses the default input. Every directory that is tried is printed, with its outcome.
function find_input {
    local releases x y w i dir pudir sub file
    if [ -z "${CUR_X}" ] || [ -z "${CUR_Y}" ]; then
        echo "Cannot parse the running release from CMSSW_VERSION='${CMSSW_VERSION}'."
        return 1
    fi
    releases=$(xrdfs ${REDIRECTOR} ls ${RELVAL_DIR} 2>/dev/null | sed 's|.*/||' \
                   | grep -E '^CMSSW_[0-9]+_[0-9]+_[0-9]+_pre[0-9]+$' | sort -V)
    if [ -z "${releases}" ]; then
        echo "No CMSSW_X_Y_Z_preW release found in ${REDIRECTOR}${RELVAL_DIR}."
        return 1
    fi
    echo "Running release: ${CMSSW_VERSION}, searching CMSSW_${CUR_X}_${CUR_Y}_0_preW and older."
    x=${CUR_X}
    for ((y=CUR_Y; y>=0; y--)); do
        # highest W available for CMSSW_x_y_0_preW, capped at the running pre-release
        w=$(echo "${releases}" | sed -nE "s/^CMSSW_${x}_${y}_0_pre([0-9]+)$/\1/p" | sort -n | tail -n 1)
        if [ -z "${w}" ]; then
            echo "  no pre-release CMSSW_${x}_${y}_0_preW in ${RELVAL_DIR}"
            continue
        fi
        if [ ${y} -eq ${CUR_Y} ] && [ -n "${CUR_W}" ] && [ ${w} -gt ${CUR_W} ]; then
            w=${CUR_W}
        fi
        for ((i=w; i>=0; i--)); do
            dir="${RELVAL_DIR}/CMSSW_${x}_${y}_0_pre${i}/${SAMPLE}/GEN-SIM-DIGI-RAW"
            pudir=$(xrdfs ${REDIRECTOR} ls ${dir} 2>/dev/null | grep -E "/PU_200X_mcRun4[^/]*_D${GEOM_D}_" | head -n 1)
            if [ -z "${pudir}" ]; then
                echo "  tried ${dir}: no PU_200X_mcRun4* folder with geometry D${GEOM_D}"
                continue
            fi
            for sub in $(xrdfs ${REDIRECTOR} ls ${pudir} 2>/dev/null | sort); do
                file=$(xrdfs ${REDIRECTOR} ls ${sub} 2>/dev/null | grep -E '\.root$' | head -n 1)
                if [ -n "${file}" ]; then
                    echo "  tried ${sub}: found ${file}"
                    INPUT="${file}"
                    return 0
                fi
                echo "  tried ${sub}: no root file"
            done
            echo "  tried ${pudir}: no root file in any sub-folder"
        done
    done
    return 1
}

WORKDIR=$(mktemp -d "${LOCAL_TEST_DIR}/metvalidation.XXXXXX") || die "cannot create work directory" 1
# the work directory (with the logs of each step) is only removed if the test succeeds
trap 'rc=$?; if [ ${rc} -eq 0 ]; then rm -rf "${WORKDIR}"; else echo "Test failed, keeping ${WORKDIR}"; fi' EXIT
cd "${WORKDIR}" || die "cannot enter ${WORKDIR}" 1

# ---------------------------------------------------------------------------------------------------------
# Parse the cmsDriver.py commands of the workflow
# ---------------------------------------------------------------------------------------------------------
mkdir matrix && (cd matrix && runTheMatrix.py -w upgrade -l ${WORKFLOW} --dryRun > matrix.log 2>&1) \
    || die "runTheMatrix.py failed for workflow ${WORKFLOW}" $?
RECOCMD=$(grep -h "cmsDriver.py step3" matrix/matrix.log | head -n 1)
[ -n "${RECOCMD}" ] || die "workflow ${WORKFLOW} has no RECO (step3) cmsDriver.py command" 1

# value of option $2 in command $1
function opt { echo "$1" | sed -nE "s/.* $2 +([^ ]+).*/\1/p"; }

GEOM=$(opt "${RECOCMD}" --geometry)
ERA=$(opt "${RECOCMD}" --era)
CONDS=$(opt "${RECOCMD}" --conditions)
AGING=$(opt "${RECOCMD}" --customise)
RECOSEQ=$(opt "${RECOCMD}" -s) 

HARVSEQ="HARVESTING:METPostProcessor"
RECOSEQ=$(echo "${RECOSEQ}" | sed -E 's/VALIDATION:[^,]*/VALIDATION:METValidation/')

for v in GEOM ERA CONDS AGING RECOSEQ HARVSEQ; do
    [ -n "${!v}" ] || die "could not parse ${v} from workflow ${WORKFLOW}" 1
done

GEOM_D=$(echo "${GEOM}" | sed -nE 's/.*D([0-9]+)$/\1/p')
[ -n "${GEOM_D}" ] || die "could not parse the geometry number from ${GEOM}" 1

INPUT=""
echo "Looking for the latest input file of ${SAMPLE}."
if find_input; then
    INPUT_KIND="found automatically, NOT the default"
else
    echo "No input file found, using the default."
    INPUT="${DEFAULT_INPUT}"
    INPUT_KIND="the default"
    # the default must have the geometry of the workflow and not be produced by a newer release than the running one
    DEF_GEOM_D=$(echo "${DEFAULT_INPUT}" | sed -nE 's|.*_D([0-9]+)_.*|\1|p')
    DEF_REL=$(echo "${DEFAULT_INPUT}" | sed -nE 's|.*/CMSSW_([0-9]+)_([0-9]+)_0_pre([0-9]+)/.*|\1 \2 \3|p')
    if [ "${DEF_GEOM_D}" != "${GEOM_D}" ] || [ -z "${DEF_REL}" ] || ! release_not_newer ${DEF_REL}; then
        echo "########################################################################################"
        echo "### WARNING: the MET/MHT validation was NOT tested."
        echo "### No input file is compatible with ${CMSSW_VERSION} and geometry ${GEOM} (D${GEOM_D}):"
        echo "###   - none found in ${REDIRECTOR}${RELVAL_DIR} for the releases searched above, and"
        echo "###   - the default input has geometry D${DEF_GEOM_D}, release '${DEF_REL}' (X Y W)."
        echo "### Add PU RelVals with this geometry, or update DEFAULT_INPUT, to re-enable this test."
        echo "########################################################################################"
        die "SKIPPING test, no input compatible with ${CMSSW_VERSION} and geometry ${GEOM}" 0
    fi
fi
echo "Input file used (${INPUT_KIND}): ${REDIRECTOR}${INPUT}"

xrdfs ${REDIRECTOR} locate ${INPUT} > /dev/null 2>&1
STATUS=$?
if [ ${STATUS} -ne 0 ]; then
    die "SKIPPING test, input ${INPUT} not reachable through ${REDIRECTOR}" 0
fi

printf "Using workflow ${WORKFLOW}, input ${INPUT}.\nRunning in ${WORKDIR}.\n"

# MHT cut scan (see addMHTScanHLT/addMHTScanOffline), with the per-pdgId folders of W' -> l nu
# The scan also supports different kinematic cuts, but those are not run here to reduce test duration
HLTSCAN="from Validation.RecoMET.hltMETValidation_cff import addMHTScanHLT; addMHTScanHLT(process, genWDecayPdgIds=(11,13,15))"
OFFSCAN="from Validation.RecoMET.METValidation_cfi import addMHTScanOffline; addMHTScanOffline(process, genWDecayPdgIds=(11,13,15))"

# HLT
echo "### DEBUG: running the HLT step (cmsDriver.py step2, then HARVESTING)"
echo "###   input        : ${REDIRECTOR}${INPUT} (${INPUT_KIND})"
echo "###   workflow     : ${WORKFLOW}"
echo "###   geometry/era : ${GEOM} / ${ERA}"
echo "###   conditions   : ${CONDS}"
echo "###   customise    : ${AGING}"
echo "###   HLT/valid.   : HLT:${HLTSEQ} / ${HLTVALIDSEQ} (process ${HLTPROC})"
echo "###   MHT scan     : ${HLTSCAN}"
echo "###   events/thread: ${NEVENTS} / ${NTHREADS}"
echo "###   logs         : ${WORKDIR}/hlt_step{2,3}.log"
(cmsDriver.py step2 -s L1P2GT,HLT:"${HLTSEQ}",DQM:trackingMonitorHLT,VALIDATION:"${HLTVALIDSEQ}" \
              --conditions "${CONDS}" \
              --datatier GEN-SIM-DIGI-RAW,DQMIO \
              -n ${NEVENTS} \
              --eventcontent FEVTDEBUGHLT,DQMIO \
              --geometry "${GEOM}" \
              --era "${ERA}" \
              --customise "${AGING}" \
              --customise_commands "${HLTSCAN}" \
              --filein ${REDIRECTOR}/${INPUT} \
              --fileout file:hlt_step2.root \
              --nThreads ${NTHREADS} \
              --hltProcess ${HLTPROC} \
              --processName ${HLTPROC} \
              --inputCommands='keep *, drop *_hlt*_*_HLT, keep *_hltParticleFlowTmpBarrel_*_*, drop triggerTriggerFilterObjectWithRefs_l1t*_*_HLT' \
              --outputCommands='keep *_hltParticleFlowTmpBarrel_*_HLTX, keep *_hltParticleFlowTmp_*_HLTX' \
              --python_filename hlt_step2_cfg.py > hlt_step2.log 2>&1) || die "HLT step2 failed (see hlt_step2.log)" $?

(cmsDriver.py step3 -s HARVESTING:"${HLTVALIDSEQ}" \
              --conditions "${CONDS}" \
              --mc \
              --geometry "${GEOM}" \
              --scenario pp \
              --filetype DQM \
              --era "${ERA}" \
              -n ${NEVENTS} \
              --hltProcess ${HLTPROC} \
              --filein file:hlt_step2_inDQM.root \
              --fileout file:hlt_step3.root \
              --python_filename hlt_step3_cfg.py > hlt_step3.log 2>&1) || die "HLT harvesting failed (see hlt_step3.log)" $?
# the HLT harvesting names its output as the offline one is produced next
HLTDQM="hlt_dqm.root"
mv DQM_V*.root ${HLTDQM} || die "no HLT DQM file produced (see hlt_step3.log)" 1

# Offline
echo "### DEBUG: running the offline step (cmsDriver.py step3, then HARVESTING)"
echo "###   input        : ${REDIRECTOR}${INPUT} (${INPUT_KIND})"
echo "###   workflow     : ${WORKFLOW}"
echo "###   geometry/era : ${GEOM} / ${ERA}"
echo "###   conditions   : ${CONDS}"
echo "###   customise    : ${AGING}"
echo "###   RECO seq.    : ${RECOSEQ}"
echo "###   harvesting   : ${HARVSEQ}"
echo "###   MHT scan     : ${OFFSCAN}"
echo "###   events/thread: ${NEVENTS} / ${NTHREADS}"
echo "###   logs         : ${WORKDIR}/offline_step{3,4}.log"
(cmsDriver.py step3 -s "${RECOSEQ}" \
              --conditions "${CONDS}" \
              --datatier GEN-SIM-RECO,MINIAODSIM,DQMIO \
              -n ${NEVENTS} \
              --eventcontent FEVTDEBUGHLT,MINIAODSIM,DQM \
              --geometry "${GEOM}" \
              --era "${ERA}" \
              --customise "${AGING}" \
              --customise_commands "${OFFSCAN}" \
              --filein ${REDIRECTOR}/${INPUT} \
              --fileout file:offline_step3.root \
              --nThreads ${NTHREADS} \
              --python_filename offline_step3_cfg.py > offline_step3.log 2>&1) || die "offline RECO failed (see offline_step3.log)" $?

(cmsDriver.py step4 -s "${HARVSEQ}" \
              --conditions "${CONDS}" \
              --mc \
              --geometry "${GEOM}" \
              --scenario pp \
              --filetype DQM \
              --era "${ERA}" \
              -n ${NEVENTS} \
              --filein file:offline_step3_inDQM.root \
              --fileout file:offline_step4.root \
              --python_filename offline_step4_cfg.py > offline_step4.log 2>&1) || die "offline harvesting failed (see offline_step4.log)" $?
OFFDQM="offline_dqm.root"
mv DQM_V*.root ${OFFDQM} || die "no offline DQM file produced (see offline_step4.log)" 1

# Plots
# collections booked in each DQM file (folders of the METValidation directory), as read from the file itself
function collections { python3 -I - "$1" "$2" <<'EOF'
import sys, ROOT
f = ROOT.TFile.Open(sys.argv[1])
d = f.Get(sys.argv[2])
print(' '.join(k.GetName() for k in d.GetListOfKeys() if k.IsFolder() and k.GetName() not in ('METvsMHT', 'genMetTrue')))
EOF
					 }

HLTCOLLS=$(collections "${HLTDQM}" "DQMData/Run 1/HLT/Run summary/JetMET/METValidation")
OFFCOLLS=$(collections "${OFFDQM}" "DQMData/Run 1/JetMET/Run summary/METValidation")
[ -n "${HLTCOLLS}" ] || die "No METValidation collections found in the HLT DQM file." 1
[ -n "${OFFCOLLS}" ] || die "No METValidation collections found in the offline DQM file." 1
echo "HLT collections: ${HLTCOLLS}"
echo "Offline collections: ${OFFCOLLS}"

${SCRIPT} --file ./${HLTDQM} --odir ./hlt --step HLT --sample_label Wprime --overlay_scan --met ${HLTCOLLS} \
    || die "failed running ${SCRIPT} on the HLT file" $?
${SCRIPT} --file ./${OFFDQM} --odir ./offline --step Offline --sample_label Wprime --overlay_scan --met ${OFFCOLLS} \
    || die "failed running ${SCRIPT} on the offline file" $?
${SCRIPT} --file ./${HLTDQM} --offline_file ./${OFFDQM} --odir ./comparison --sample_label Wprime \
		  --compare_hlt_offline hltPFPuppiMET:pfMetPuppi hltPFPuppiMHT:pfPuppiMHT hltPFMET:pfMet \
    || die "failed running ${SCRIPT} to compare the HLT and offline files" $?
