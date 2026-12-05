#!/bin/bash
# Compare Pool output across input file transitions with fast cloning enabled
# (copying ROOT tree baskets directly) and disabled (reading and rewriting events).
set -eu

for PART in 1 2 3; do
  cmsRun "${SCRAM_TEST_PATH}/poolFileBlockTransitionProduce_cfg.py" --part "$PART"
done
cmsRun -j transitionJobReport.xml "${SCRAM_TEST_PATH}/poolFileBlockTransitionMerge_cfg.py" --mode merge
cmsRun -j transitionNoCloneReport.xml "${SCRAM_TEST_PATH}/poolFileBlockTransitionMerge_cfg.py" --mode noclone
python3 "${SCRAM_TEST_PATH}/checkPoolFileBlockTransition.py" transitionJobReport.xml transitionNoCloneReport.xml
cmsRun "${SCRAM_TEST_PATH}/poolFileBlockTransitionRead_cfg.py"
