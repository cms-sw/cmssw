#!/bin/bash
# Write the Lorentz angle trees for the default Phase 2 geometry, with two threads, and check their content

function die { echo "$1: status $2"; exit $2; }

INPUT=/store/relval/CMSSW_20_1_0_pre6/RelValSingleMuPt10/GEN-SIM-RECO/201X_mcRun4_realistic_v1_STD_D128_RecycledGS_noPU_20261201_202412_RV40-v1/2830000/62dd728e-e58a-4d69-92c8-ad09d98711d6.root

cmsRun ${SCRAM_TEST_PATH}/SiPixelLorentzAngle_cfg.py inputFiles=${INPUT} maxEvents=100 nThreads=2 \
       outputFile=LATreesTest.root || die "Failure running SiPixelLorentzAngle_cfg.py" $?
python3 ${SCRAM_TEST_PATH}/checkSiPixelLorentzAngleTrees.py LATreesTest_numEvent100.root || die "Failure checking the trees" $?
