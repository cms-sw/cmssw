#!/bin/bash
#
# BTL digi -> raw -> digi closure test.
# Simulates a few TTbar events (GEN,SIM + DIGI) with the default MTD geometry, then runs the packer (btlDigiToRaw),
# the unpacker (btlRawToDigi) and BTLRawToDigiValidator, which compares the unpacked digis with the simulated ones
# and throws an exception for any mismatch (failOnMismatch=True).
# Argument: cpu, cuda or rocm (backend of the unpacker). The GPU tests are skipped if no such GPU is present.

# message, exit status and (optional) log file, whose last lines are printed
function die { echo "Failed $1: status $2" ; [ -n "$3" ] && tail -n 50 "$3" ; exit $2 ; }

if [ "$#" != "1" ]; then
  die "Need exactly 1 argument ('cpu', 'cuda', or 'rocm'), got $#" 1
fi
case "$1" in
  cpu)  ACCELERATORS=cpu ;;
  cuda) ACCELERATORS=gpu-nvidia
        cudaIsEnabled || { echo "No NVIDIA GPU detected, skipping the test"; exit 0; } ;;
  rocm) ACCELERATORS=gpu-amd
        rocmIsEnabled || { echo "No AMD GPU detected, skipping the test"; exit 0; } ;;
  *)    die "Argument needs to be 'cpu', 'cuda', or 'rocm'; got '$1'" 1 ;;
esac

if ! [ "${LOCALTOP}" ]; then
  export LOCALTOP=${CMSSW_BASE}
fi
TEST_DIR=${LOCALTOP}/src/EventFilter/MTDRawToDigi/test

# same geometry, era and conditions as the default MTD geometry used by btlRawToDigiValidator_cfg.py
read GEOMETRY ERA CONDITIONS <<< $(python3 -c "
from Configuration.PyReleaseValidation.upgradeWorkflowComponents import upgradeProperties
import Geometry.MTDCommonData.defaultMTDConditionsEra_cff as mtdgeo
p = upgradeProperties['Run4'][mtdgeo.MTD_DEFAULT_VERSION]
print(p['Geom'], p['Era'], p['GT'])") || die "Reading the default MTD geometry" $?
echo "Geometry ${GEOMETRY}, era ${ERA}, conditions ${CONDITIONS}"

# 5 TTbar events have about 2400 BTL digis in all the 144 FEDs
COMMON="--conditions ${CONDITIONS} --geometry ${GEOMETRY} --era ${ERA} --nThreads 1 -n 5"

mkdir -p testBTLDigiRawClosure_$1 && cd testBTLDigiRawClosure_$1 || die "Creating the work directory" $?

cmsDriver.py TTbar_14TeV_TuneCP5_cfi -s GEN,SIM --beamspot DBrealisticHLLHC \
  --datatier GEN-SIM --eventcontent FEVTDEBUG ${COMMON} \
  --fileout file:step1.root --python_filename step1_cfg.py --no_exec || die "cmsDriver.py step1" $?
cmsRun step1_cfg.py > step1.log 2>&1 || die "cmsRun step1_cfg.py (GEN,SIM)" $? step1.log

cmsDriver.py step2 -s DIGI:pdigi_valid \
  --datatier GEN-SIM-DIGI --eventcontent FEVTDEBUGHLT ${COMMON} \
  --filein file:step1.root --fileout file:step2.root --python_filename step2_cfg.py --no_exec || die "cmsDriver.py step2" $?
cmsRun step2_cfg.py > step2.log 2>&1 || die "cmsRun step2_cfg.py (DIGI)" $? step2.log

echo "cmsRun btlRawToDigiValidator_cfg.py accelerators=${ACCELERATORS}"
cmsRun ${TEST_DIR}/btlRawToDigiValidator_cfg.py inputFiles=file:step2.root accelerators=${ACCELERATORS} \
  failOnMismatch=True debug=False writeOutput=False || die "cmsRun btlRawToDigiValidator_cfg.py accelerators=${ACCELERATORS}" $?
