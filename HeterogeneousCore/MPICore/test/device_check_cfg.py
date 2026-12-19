# The two processes of testMPIConsistencyCheckerDeviceProducts. The controller
# sends a host product, std::vector<double>, and the receiver of the follower
# puts it under the product instance "". Two Alpaka modules of the follower
# consume a device product under the same product instance: one directly from
# the receiver, and one through an EDAlias with the host type, as the
# configuration splitter writes it for a data product without an Alpaka
# serialiser. On a GPU backend they consume edm::DeviceProduct<...>, which the
# receiver does not put, so the MPIConsistencyChecker must stop the job when
# it starts, and report both modules.

import argparse
import sys

import FWCore.ParameterSet.Config as cms
from HeterogeneousCore.MPICore.modules import MPIController, MPISource

parser = argparse.ArgumentParser(prog=sys.argv[0], description="A process of testMPIConsistencyCheckerDeviceProducts")
parser.add_argument("--follower", action="store_true", help="Run the follower instead of the controller")
parser.add_argument("--accelerators", type=str, required=True, help="Set process.options.accelerators")
args = parser.parse_args()

process = cms.Process("MPIFollower" if args.follower else "MPIController")
process.options.numberOfThreads = 4
process.options.numberOfStreams = 4
process.options.accelerators = [args.accelerators]

process.load("HeterogeneousCore.MPIServices.MPIService_cfi")
process.load("HeterogeneousCore.MPIServices.MPIConsistencyChecker_cfi")
process.load("Configuration.StandardSequences.Accelerators_cff")
process.load("HeterogeneousCore.AlpakaCore.ProcessAcceleratorAlpaka_cfi")

if args.follower:
    process.source = MPISource(mode="CommWorld", controllerProcessName="MPIController")
    process.receiver = cms.EDProducer(
        "MPIReceiverPortable@alpaka",
        upstream=cms.InputTag("source"),
        instance=cms.int32(42),
        products=cms.VPSet(cms.PSet(type=cms.string("std::vector<double>"), label=cms.string(""))),
    )
    process.receiverAlias = cms.EDAlias(
        receiver=cms.VPSet(
            cms.PSet(type=cms.string("doubles"), fromProductInstance=cms.string(""), toProductInstance=cms.string(""))
        )
    )
    process.consumeDirectly = cms.EDProducer("TestAlpakaGlobalProducerNoOutput@alpaka", source=cms.InputTag("receiver"))
    process.consumeThroughAlias = process.consumeDirectly.clone(source="receiverAlias")
    process.path = cms.Path(process.receiver + process.consumeDirectly + process.consumeThroughAlias)
else:
    process.options.numberOfConcurrentLuminosityBlocks = 1
    process.options.numberOfConcurrentRuns = 1
    process.source = cms.Source("EmptySource")
    process.maxEvents.input = 10
    process.mpiController = MPIController(mode="CommWorld", followerProcessName="MPIFollower")
    process.vector = cms.EDProducer("edmtest::GlobalVectorProducer", values=cms.vdouble(1.0, 2.0, 3.0))
    process.sender = cms.EDProducer(
        "MPISenderPortable@alpaka",
        upstream=cms.InputTag("mpiController"),
        instance=cms.int32(42),
        products=cms.VPSet(cms.PSet(type=cms.string("std::vector<double>"), name=cms.InputTag("vector"))),
    )
    process.path = cms.Path(process.mpiController + process.vector + process.sender)
