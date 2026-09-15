#! /bin/bash

# Splits split_only_consumed_products_cfg.py, checks which data products each
# sender carries, runs the two parts over MPI, and checks that every module
# runs as many times as in the single process. The configuration describes what
# should be sent, and what should not.
#
# The configuration is split twice, once with MPISender/MPIReceiver, and once
# with MPISenderPortable/MPIReceiverPortable (--use-portable-mpi-modules), which
# also move the products of the Alpaka modules. The portable split runs again
# with the GPUs hidden, and must give the same configurations.

set -e

HERE=$(dirname "$(realpath "$0")")
CONFIG="$HERE/split_only_consumed_products_cfg.py"
DIR=./split_only_consumed_products_result
mkdir -p $DIR
FAIL=0

REMOTE_MODULES="fromSource viaSourceAlias fromLocalOther viaLocalAlias thingsViaMixed remoteSum remoteViaAlias"
LOCAL_MODULES="checkRemoteSum checkAliasOfRemoteSum checkRemoteViaAlias"
# the Alpaka modules, of which the remote ones are offloaded only with --use-portable-mpi-modules
PORTABLE_REMOTE_MODULES="remotePortable useLocalPortable checkLocalPortable"
PORTABLE_LOCAL_MODULES="localPortable useRemotePortable checkRemotePortable checkRemotePortableCollections"

# prints how many times the module $2 ran, from the summary in the log file $1
times_run() {
    awk '/---------- Module Summary ------------/ { f=1; next } f && $NF == "'"$2"'" { print $3; exit }' "$1"
}

# checks that the senders of the configuration $1 carry exactly the data
# products $2. $2 has one "sender [(label, instance, type), ...]" line per
# sender. The senders without data products are not listed.
check_senders() {
    local actual
    actual=$(python3 - "$1" <<'EOF'
import runpy
import sys

process = runpy.run_path(sys.argv[1])["process"]
for name, module in sorted(process.producers_().items()):
    if module.type_() in ("MPISender", "MPISenderPortable@alpaka") and len(module.products):
        print(name, sorted((p.name.getModuleLabel(), p.name.getProductInstanceLabel(), p.type.value())
                           for p in module.products))
EOF
)
    echo "$actual"
    if [ "$actual" != "$2" ]; then
        echo "  FAIL: expected"
        echo "$2"
        FAIL=1
    fi
}

# checks that each module $2... ran as many times in the log file $1 as in the single process
check_times_run() {
    local log=$1 module expected actual
    shift
    for module in "$@"; do
        expected=$(times_run $DIR/single.log $module)
        actual=$(times_run $log $module)
        echo "$module ran $actual times (expected $expected)"
        if [ -z "$actual" ] || [ "$actual" != "$expected" ]; then
            echo "  FAIL: mismatch for $module"
            FAIL=1
        fi
    done
}

# runs the local configuration $DIR/$1.py and the remote configuration
# $DIR/$2.py over MPI. Each one writes its summary to its own log file. Then
# checks that the remote modules $3 and the local modules $4 ran as many times
# as in the single process.
run_split() {
    echo "process.MessageLogger.files.$1_report = cms.untracked.PSet()" >> $DIR/$1.py
    echo "process.MessageLogger.files.$2_report = cms.untracked.PSet()" >> $DIR/$2.py
    if ! (cd $DIR && "$HERE/testMPICommWorld.sh" $1.py $2.py) > $DIR/$1_mpi_run.log 2>&1; then
        echo "FAIL: the processes of $1.py and $2.py did not run to completion; see $DIR/$1_mpi_run.log"
        exit 1
    fi
    check_times_run $DIR/$2_report.log $3
    check_times_run $DIR/$1_report.log $4
}

# 1. run the configuration in a single process
cmsRun $CONFIG > $DIR/single.log 2>&1

# 2. split the configuration, and check the data products sent in each direction
edmMpiSplitConfig $CONFIG --remote-modules $REMOTE_MODULES -l $DIR/local.py -r $DIR/remote.py
check_senders $DIR/local.py "\
mpiSenderRemote0Localsum [('localSum', 'other', 'edmtest::IntProduct')]
mpiSenderRemote0Source [('source', '', 'edmtest::IntProduct')]
mpiSenderRemote0Things [('things', '', 'std::vector<edmtest::Thing>')]"
check_senders $DIR/remote.py "\
mpiSenderRemote0Group0 [('remoteSum', 'other', 'edmtest::IntProduct'), ('remoteViaAlias', '', 'edmtest::IntProduct')]"

# 3. split the configuration offloading only thingsViaMixed, and check that
#    nothing of the Source is sent
edmMpiSplitConfig $CONFIG --remote-modules thingsViaMixed -l $DIR/local_mixed.py -r $DIR/remote_mixed.py
check_senders $DIR/local_mixed.py "\
mpiSenderRemote0Things [('things', '', 'std::vector<edmtest::Thing>')]"

# 4. split the configuration with the portable MPI modules, and offload the
#    Alpaka modules too. The host data products are sent as in 2. The Alpaka
#    products have backend-independent type names. Each Alpaka product is sent
#    once, even when both the device product and its host copy are consumed.
edmMpiSplitConfig $CONFIG --use-portable-mpi-modules --remote-modules $REMOTE_MODULES $PORTABLE_REMOTE_MODULES \
    -l $DIR/local_portable.py -r $DIR/remote_portable.py
check_senders $DIR/local_portable.py "\
mpiSenderRemote0Localportable [\
('localPortable', '', 'ALPAKA_ACCELERATOR_NAMESPACE::portabletest::TestDeviceCollection'), \
('localPortable', '', 'ALPAKA_ACCELERATOR_NAMESPACE::portabletest::TestDeviceCollection2'), \
('localPortable', '', 'ALPAKA_ACCELERATOR_NAMESPACE::portabletest::TestDeviceCollection3')]
mpiSenderRemote0Localsum [('localSum', 'other', 'edmtest::IntProduct')]
mpiSenderRemote0Source [('source', '', 'edmtest::IntProduct')]
mpiSenderRemote0Things [('things', '', 'std::vector<edmtest::Thing>')]"
check_senders $DIR/remote_portable.py "\
mpiSenderRemote0Group0 [('remoteSum', 'other', 'edmtest::IntProduct'), ('remoteViaAlias', '', 'edmtest::IntProduct')]
mpiSenderRemote0Group2 [\
('remotePortable', '', 'ALPAKA_ACCELERATOR_NAMESPACE::portabletest::TestDeviceCollection'), \
('remotePortable', '', 'ALPAKA_ACCELERATOR_NAMESPACE::portabletest::TestDeviceCollection2'), \
('remotePortable', '', 'ALPAKA_ACCELERATOR_NAMESPACE::portabletest::TestDeviceCollection3'), \
('remotePortable', '', 'ALPAKA_ACCELERATOR_NAMESPACE::portabletest::TestDeviceObject')]"

# 5. split again with the GPUs hidden, and check that the configurations are
#    the same
CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= edmMpiSplitConfig $CONFIG --use-portable-mpi-modules \
    --remote-modules $REMOTE_MODULES $PORTABLE_REMOTE_MODULES \
    -l $DIR/local_portable_cpu.py -r $DIR/remote_portable_cpu.py
for part in local remote; do
    if ! diff -q $DIR/${part}_portable.py $DIR/${part}_portable_cpu.py; then
        echo "FAIL: the $part configuration depends on the presence of a GPU"
        FAIL=1
    fi
done

# 6. run the two parts of each split over MPI, and check that every module ran
#    as many times as in the single process
run_split local remote "$REMOTE_MODULES" "$LOCAL_MODULES $PORTABLE_LOCAL_MODULES $PORTABLE_REMOTE_MODULES"
run_split local_portable remote_portable "$REMOTE_MODULES $PORTABLE_REMOTE_MODULES" \
    "$LOCAL_MODULES $PORTABLE_LOCAL_MODULES"

if [ $FAIL != 0 ]; then
    exit 1
fi
rm -rf $DIR
