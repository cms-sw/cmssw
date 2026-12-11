import FWCore.ParameterSet.Config as cms

process = cms.Process("MPIFollower")

process.options.numberOfThreads = 4
process.options.numberOfStreams = 4
process.options.wantSummary = False

process.load("HeterogeneousCore.MPIServices.MPIService_cfi")
process.load("HeterogeneousCore.MPIServices.MPIConsistencyChecker_cfi")

# needed for MPIReceiverPortable and the automatic device-to-host conversion
process.load("Configuration.StandardSequences.Accelerators_cff")
process.load("HeterogeneousCore.AlpakaCore.ProcessAcceleratorAlpaka_cfi")

from HeterogeneousCore.MPICore.modules import *

process.source = MPISource(mode = 'CommWorld',
    controllerProcessName = 'MPIController'
)

process.maxEvents.input = -1

# receive and validate a portable object, a portable collection, and some
# portable multi-block collections as device products, and the same collections
# as host products
process.receiver = cms.EDProducer("MPIReceiverPortable@alpaka",
    upstream = cms.InputTag("source"),
    instance = cms.int32(42),
    products = cms.VPSet(
        cms.PSet(
            type = cms.string("ALPAKA_ACCELERATOR_NAMESPACE::portabletest::TestDeviceObject"),
            label = cms.string(""),
        ),
        cms.PSet(
            type = cms.string("ALPAKA_ACCELERATOR_NAMESPACE::portabletest::TestDeviceCollection"),
            label = cms.string(""),
        ),
        cms.PSet(
            type = cms.string("ALPAKA_ACCELERATOR_NAMESPACE::portabletest::TestDeviceCollection2"),
            label = cms.string(""),
        ),
        cms.PSet(
            type = cms.string("ALPAKA_ACCELERATOR_NAMESPACE::portabletest::TestDeviceCollection3"),
            label = cms.string(""),
        ),
        cms.PSet(
            type = cms.string("std::vector<double>"),
            label = cms.string(""),
        ),
        # host products with a portable serialiser, allocated through the work
        # queue
        cms.PSet(
            type = cms.string("portabletest::TestHostCollection"),
            label = cms.string("hostPortable"),
        ),
        cms.PSet(
            type = cms.string("portabletest::TestHostCollection2"),
            label = cms.string("hostPortable"),
        ),
        cms.PSet(
            type = cms.string("portabletest::TestHostCollection3"),
            label = cms.string("hostPortable"),
        ),
    )
)

process.validatePortableCollections = cms.EDAnalyzer("TestAlpakaAnalyzer",
    source = cms.InputTag("receiver")
)

process.validatePortableObject = cms.EDAnalyzer("TestAlpakaObjectAnalyzer",
    source = cms.InputTag("receiver")
)

# check that the empty vector is received, and that it is still empty
process.validateEmptyVector = cms.EDAnalyzer("edmtest::GlobalVectorAnalyzer",
    source = cms.InputTag("receiver"),
    expected = cms.vdouble()
)

process.validateHostCollections = cms.EDAnalyzer("TestAlpakaAnalyzer",
    source = cms.InputTag("receiver", "hostPortable"),
    expectSize = cms.int32(42)
)

process.pathSoA = cms.Path(
    process.receiver +
    process.validatePortableCollections +
    process.validatePortableObject +
    process.validateEmptyVector +
    process.validateHostCollections
)
