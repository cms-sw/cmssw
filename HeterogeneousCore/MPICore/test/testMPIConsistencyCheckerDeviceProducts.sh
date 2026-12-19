#! /bin/bash
#
# Checks that the MPIConsistencyChecker stops an MPI job in which Alpaka modules
# consume a device product that the MPIReceiverPortable does not receive,
# directly from the receiver and through an EDAlias, and that the job ends
# instead of hanging.
#
# Only a GPU backend consumes edm::DeviceProduct<...>, so the test runs only on
# a machine with a GPU of the kind given as the argument ('cuda' or 'rocm').

function die {
  echo "Failed: $1"
  exit 1
}

if [ "$#" != "1" ] || ! [[ "$1" =~ ^(cuda|rocm)$ ]]; then
  die "need exactly one argument, 'cuda' or 'rocm'"
fi
if ! ${1}IsEnabled; then
  echo "No GPU for the '$1' backend is available, so the test is skipped."
  exit 0
fi

CFG="${CMSSW_BASE}/src/HeterogeneousCore/MPICore/test/device_check_cfg.py"
LOG=testMPIConsistencyCheckerDeviceProducts_$1.log
# Run on the GPU backend of the argument, also on a machine with GPUs of both kinds.
[ "$1" == "cuda" ] && ACCELERATOR=gpu-nvidia || ACCELERATOR=gpu-amd
# The MPIService ends the job with MPI_Abort(edm::errors::ExternalFailure), and
# mpirun reports the error code 8036 modulo 256.
EXPECTED_STATUS=100

# The CM pml leads to silent communication failures on some machines (see
# testMPICommWorld.sh).
export OMPI_MCA_pml='^cm'

# The timeout stops the job if the processes hang after the exception.
timeout --signal=SIGTERM 120 mpirun \
  -n 1 cmsRun $CFG --accelerators=$ACCELERATOR : -n 1 cmsRun $CFG --accelerators=$ACCELERATOR --follower > $LOG 2>&1
STATUS=$?

if [ $STATUS -ne $EXPECTED_STATUS ]; then
  cat $LOG
  die "exit status $STATUS instead of $EXPECTED_STATUS (0: the checker did not stop the job, 124: the job hung)"
fi
for PATTERN in \
  "Some modules consume device products that the MPI receivers do not receive" \
  "The module 'consumeDirectly' .* from the module 'receiver' with the product instance ''" \
  "The module 'consumeThroughAlias' .* from the EDAlias 'receiverAlias' with the product instance ''"; do
  # -a, because the Open MPI warnings can put binary bytes in the log
  if ! grep -a -q "$PATTERN" $LOG; then
    cat $LOG
    die "the output does not match \"$PATTERN\""
  fi
done
echo "The MPIConsistencyChecker stopped the MPI job as expected (exit status $STATUS)."
