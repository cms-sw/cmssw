#!/bin/bash
# Test that RNTupleTempOutputModule forwards the storage parameters of the input
# files (streamer vs native top-level fields, column types of subfields, and
# compression) to the output. With several input files the storage parameters of
# the first input file are used, also for the data of later input files that are
# stored differently.
#
# Input files are written with ZLIB level 1, the copy output uses ZSTD level 5 (505)
# unless the compression is taken from the input (mergeJob, 101):
#   layout_input.root:               intprod and block streamer, subfield a of thing unsplit (Int32)
#   layout_input_thingasplit.root:   as layout_input.root, but a has the default column type (SplitInt32)
#   layout_input_intprodnative.root: as layout_input.root, but intprod is native

function die { echo "$1: status $2"; exit "$2"; }

CFG="${SCRAM_TEST_PATH}/rntupleLayout_cfg.py"
CHECK="${SCRAM_TEST_PATH}/testRNTupleLayoutCheck.py"
INPUT_COMPRESSION=(--compression-algorithm ZLIB --compression-level 1)

echo "Create the input files"
cmsRun "${CFG}" --output layout_input.root --first-run 1 "${INPUT_COMPRESSION[@]}" || die 'create layout_input.root' $?
cmsRun "${CFG}" --output layout_input_thingasplit.root --first-run 2 --thing-a-split "${INPUT_COMPRESSION[@]}" || die 'create layout_input_thingasplit.root' $?
cmsRun "${CFG}" --output layout_input_intprodnative.root --first-run 3 --intprod-native "${INPUT_COMPRESSION[@]}" || die 'create layout_input_intprodnative.root' $?

echo
echo "copy: without mergeJob only the streamer/native storage is taken from the input"
# 505 is ZSTD (algorithm 5) with level 5
cmsRun "${CFG}" --output layout_copy.root --input layout_input.root || die 'copy' $?
python3 "${CHECK}" --input layout_copy.root --compression 505 --intprod streamer --thing-column-type SplitInt32 \
  --entries 6 2 1 1 || die 'check copy' $?

echo
echo "merge: mergeJob also takes the compression and subfield column types from the input"
# 101 is ZLIB (algorithm 1) with level 1
cmsRun "${CFG}" --output layout_merge.root --input layout_input.root --merge-job || die 'merge' $?
python3 "${CHECK}" --input layout_merge.root --compression 101 --intprod streamer --thing-column-type Int32 \
  --entries 6 2 1 1 || die 'check merge' $?

echo
echo "copymixedtypes: without mergeJob the column types are not taken from any input file"
cmsRun "${CFG}" --output layout_copymixedtypes.root --input layout_input.root --input layout_input_thingasplit.root || die 'copymixedtypes' $?
python3 "${CHECK}" --input layout_copymixedtypes.root --compression 505 --intprod streamer --thing-column-type SplitInt32 \
  --entries 12 4 2 2 || die 'check copymixedtypes' $?

echo
echo "mergemixedtypes: with mergeJob the column types of the first input file (Int32) are used"
cmsRun "${CFG}" --output layout_mergemixedtypes.root --input layout_input.root --input layout_input_thingasplit.root --merge-job || die 'mergemixedtypes' $?
python3 "${CHECK}" --input layout_mergemixedtypes.root --compression 101 --intprod streamer --thing-column-type Int32 \
  --entries 12 4 2 2 || die 'check mergemixedtypes' $?

echo
echo "mergemixedtypesreversed: as mergemixedtypes, but the first input file has SplitInt32"
cmsRun "${CFG}" --output layout_mergemixedtypesreversed.root --input layout_input_thingasplit.root --input layout_input.root --merge-job || die 'mergemixedtypesreversed' $?
python3 "${CHECK}" --input layout_mergemixedtypesreversed.root --compression 101 --intprod streamer --thing-column-type SplitInt32 \
  --entries 12 4 2 2 || die 'check mergemixedtypesreversed' $?

echo
echo "copymixedstorage: the streamer/native storage of the first input file (streamer) is used"
cmsRun "${CFG}" --output layout_copymixedstorage.root --input layout_input.root --input layout_input_intprodnative.root || die 'copymixedstorage' $?
python3 "${CHECK}" --input layout_copymixedstorage.root --compression 505 --intprod streamer --thing-column-type SplitInt32 \
  --entries 12 4 2 2 || die 'check copymixedstorage' $?

echo
echo "copymixedstoragereversed: as copymixedstorage, but the first input file has intprod native"
cmsRun "${CFG}" --output layout_copymixedstoragereversed.root --input layout_input_intprodnative.root --input layout_input.root || die 'copymixedstoragereversed' $?
python3 "${CHECK}" --input layout_copymixedstoragereversed.root --compression 505 --intprod native --thing-column-type SplitInt32 \
  --entries 12 4 2 2 || die 'check copymixedstoragereversed' $?

echo
echo "override: overrideInputFileFieldStorage uses the configured storage (all native) instead of the input"
cmsRun "${CFG}" --output layout_override.root --input layout_input.root --input layout_input_intprodnative.root --override-input-field-storage || die 'override' $?
python3 "${CHECK}" --input layout_override.root --compression 505 --intprod native --block native --thing-column-type SplitInt32 \
  --entries 12 4 2 2 || die 'check override' $?

echo
echo "overridemerge: compression is still taken from the input, the column types are not"
cmsRun "${CFG}" --output layout_overridemerge.root --input layout_input.root --input layout_input_thingasplit.root --merge-job --override-input-field-storage || die 'overridemerge' $?
python3 "${CHECK}" --input layout_overridemerge.root --compression 101 --intprod native --block native --thing-column-type SplitInt32 \
  --entries 12 4 2 2 || die 'check overridemerge' $?
