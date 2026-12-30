#!/bin/bash

LOCALTOP=$1
# base port of the server (HTTP; gRPC is PORT+1): each test needs its own, so that tests can run in parallel
PORT=$2
shift 2
# any further arguments are passed to cmsRun (e.g. --threads 4 --streams 4)
INSTANCE=retry_same_${PORT}

# Sleep durations in seconds, can be overridden from the environment
SERVER_WAIT=${SERVER_WAIT:-60}  # allow the server to initialize
CLIENT_WAIT=${CLIENT_WAIT:-45}  # allow the client to run before killing the server

# Stop the server container instance(s) on exit, including early exits.
# cmsTriton runs tritonserver inside an apptainer instance: the "kill" below only stops the tritonserver
# process (which is what makes the client retry), while the instance itself keeps running until
# "cmsTriton stop" is called, even when the test works as intended.
cleanup() {
	cmsTriton -n ${INSTANCE} stop
}
trap cleanup EXIT

# Start the server
cmsTriton -v -P ${PORT} -n ${INSTANCE} -f -L -m $(edmFileInPath HeterogeneousCore/SonicTriton/data/models/gat_test/config.pbtxt) start &

# Sleep to allow the server to initialize
sleep ${SERVER_WAIT}

# Get the true PID of the server
SERVER_PID=$(ps -e -o pid,cmd | grep "tritonserver" | grep -- "--http-port=${PORT} " | grep -v "grep" | awk '{print $1}')

echo "Server started with PID $SERVER_PID"

ps aux | grep tritonserver

if [ -z "$SERVER_PID" ]; then
    echo "Server process could not be started."
    exit 1
fi


# Start the client
cmsRun ${LOCALTOP}/src/HeterogeneousCore/SonicTriton/test/tritonTest_cfg.py --maxEvents 100 --modules TritonIdentityProducer --models ragged_io --address server1 0.0.0.0 $((PORT+1)) --tries 10 --verbose "$@" &
CLIENT_PID=$!

# Allow the client some time to run
sleep ${CLIENT_WAIT}

# Kill the server
echo "Killing server with PID $SERVER_PID"
kill $SERVER_PID

# Wait for client process to complete, and pass on its exit code
wait ${CLIENT_PID}
CLIENT_STATUS=$?
echo "Client process completed with exit code ${CLIENT_STATUS}."
exit ${CLIENT_STATUS}
