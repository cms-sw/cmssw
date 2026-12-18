#!/bin/bash
# Out-of-range accesses to a SoAConstMultiView in device code (alpaka/testSoAConstMultiViewOutOfRange.dev.cc), each in
# its own process: with range checking the process must fail without completing the access; without range checking
# the same access must complete.
# On AMD GPUs the test runs only on an Instinct MI300X: a failed range check aborts the kernel, which on a Radeon Pro
# W7900 may hang the GPU and leave it unusable for later processes, while the MI300X seems able to cope with it.
# A process that does not finish within $TIMEOUT seconds (default 60) counts as a failure.
# Run by scram as the test of each backend's binary (using $SCRAM_ALPAKA_BACKEND), or by hand with the backends as
# arguments (SerialSync, CudaAsync, ROCmAsync).

BACKENDS=${*:-$SCRAM_ALPAKA_BACKEND}
if [ -z "$BACKENDS" ]; then
  echo "usage: $0 backend ..."
  exit 1
fi

TIMEOUT=${TIMEOUT:-60}
LOG=$(mktemp)
trap 'rm -f $LOG' EXIT
failures=0

# run the binary with the given arguments, output in $LOG; a process still running after $TIMEOUT seconds gets a
# SIGTERM, and a SIGKILL 10 seconds later: timeout then returns 124 or 137, reported as 124
run() {
  # the braces keep the shell from reporting the expected aborts
  { timeout -k 10 $TIMEOUT $BIN "$@" > $LOG 2>&1; } 2> /dev/null
  local rc=$?
  [ $rc -eq 137 ] && rc=124
  return $rc
}

fail() {
  echo "$backend, $access: $1"
  sed 's/^/    /' $LOG
  failures=$((failures + 1))
}
for backend in $BACKENDS; do
  BIN=TestDataFormatsPortableMultiViewOutOfRange$backend
  command -v $BIN > /dev/null || BIN=$CMSSW_BASE/test/$SCRAM_ARCH/$BIN
  if [ $backend == ROCmAsync ]; then
    gpu=$(rocmComputeCapabilities | awk '$1 == 0 { $1 = $2 = ""; print substr($0, 3) }')
    if [[ $gpu != *MI300X* ]]; then
      echo "$backend: skipped on $gpu (runs only on MI300X)"
      continue
    fi
  fi
  tests=0
  for access in "partial element -1" "partial element -2147483648" "partial element size" "partial element size+1" \
                "partial element 2147483647" "partial view -1" "partial view numViews" "partial view MaxSize" \
                "empty element -1" "empty element size" "empty element 2147483647" \
                "empty view -1" "empty view numViews" "empty view MaxSize"; do
    tests=$((tests + 1))
    # with range checking the access must fail without completing
    run $access
    rc=$?
    if [ $rc -eq 124 ]; then
      fail "the out-of-range access did not finish within $TIMEOUT s"
    elif [ $rc -eq 0 ] || grep -q "access completed" $LOG; then
      fail "the out-of-range access was not caught"
    fi
    # without range checking the same access must complete
    run $access unchecked
    rc=$?
    if [ $rc -eq 124 ]; then
      fail "the access without range checks did not finish within $TIMEOUT s"
    elif [ $rc -ne 0 ]; then
      fail "the access without range checks failed (exit $rc)"
    fi
  done
  echo "$backend: $tests out-of-range accesses tested"
done

echo "failures: $failures"
[ $failures -eq 0 ]
