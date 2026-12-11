import FWCore.ParameterSet.Config as cms

process = cms.Process("MPIController")

process.load("FWCore.MessageService.MessageLogger_cfi")
process.MessageLogger.cerr.INFO.limit = 10000000

process.options.numberOfThreads = 4
process.options.numberOfStreams = 4
# MPIController supports a single concurrent LuminosityBlock
process.options.numberOfConcurrentLuminosityBlocks = 1
process.options.numberOfConcurrentRuns = 1
process.options.wantSummary = False

process.source = cms.Source("EmptySource")
process.maxEvents.input = 10

process.load("HeterogeneousCore.MPIServices.MPIService_cfi")
process.load("HeterogeneousCore.MPIServices.MPIConsistencyChecker_cfi")

# produce and send device collections
process.load("Configuration.StandardSequences.Accelerators_cff")
process.load("HeterogeneousCore.AlpakaCore.ProcessAcceleratorAlpaka_cfi")

from HeterogeneousCore.MPICore.modules import *

process.mpiController = MPIController(
    mode = 'CommWorld',
    followerProcessName = 'MPIFollower'
)

process.producePortableObjects = cms.EDProducer("TestAlpakaProducer@alpaka",
    size = cms.int32(42),
    size2 = cms.int32(33),
    size3 = cms.int32(61),
    alpaka = cms.untracked.PSet(
        # "serial_sync", "cuda_async", or "rocm_async"
        backend = cms.untracked.string("")
    )
)

# a host object copied implicitly to the device, sent as the host object
process.produceHostObject = cms.EDProducer("TestAlpakaGlobalProducerImplicitCopyToDevice@alpaka")

# the same through an EDAlias
process.aliasHostObject = cms.EDAlias(produceHostObject = cms.VPSet(cms.PSet(type = cms.string("*"))))

# an empty std::vector, whose data may have a null address, sent as a trivially-copied product
process.emptyVector = cms.EDProducer("edmtest::GlobalVectorProducer", values = cms.vdouble())

process.sender = cms.EDProducer("MPISenderPortable@alpaka",
    upstream = cms.InputTag("mpiController"),
    instance = cms.int32(42),
    products = cms.VPSet(
        cms.PSet(
            type = cms.string("ALPAKA_ACCELERATOR_NAMESPACE::portabletest::TestDeviceObject"),
            name = cms.InputTag("producePortableObjects", ""),
        ),
        cms.PSet(
            type = cms.string("ALPAKA_ACCELERATOR_NAMESPACE::portabletest::TestDeviceCollection"),
            name = cms.InputTag("producePortableObjects", ""),
        ),
        cms.PSet(
            type = cms.string("ALPAKA_ACCELERATOR_NAMESPACE::portabletest::TestDeviceCollection2"),
            name = cms.InputTag("producePortableObjects", ""),
        ),
        cms.PSet(
            type = cms.string("ALPAKA_ACCELERATOR_NAMESPACE::portabletest::TestDeviceCollection3"),
            name = cms.InputTag("producePortableObjects", ""),
        ),
        cms.PSet(
            type = cms.string("std::vector<double>"),
            name = cms.InputTag("emptyVector"),
        ),
        # host products with a portable serialiser, which the receiver allocates
        # through its work queue
        cms.PSet(
            type = cms.string("portabletest::TestHostCollection"),
            name = cms.InputTag("producePortableObjects", ""),
        ),
        cms.PSet(
            type = cms.string("portabletest::TestHostCollection2"),
            name = cms.InputTag("producePortableObjects", ""),
        ),
        cms.PSet(
            type = cms.string("portabletest::TestHostCollection3"),
            name = cms.InputTag("producePortableObjects", ""),
        ),
        cms.PSet(
            type = cms.string("ALPAKA_ACCELERATOR_NAMESPACE::portabletest::TestDeviceObject"),
            name = cms.InputTag("produceHostObject"),
        ),
        cms.PSet(
            type = cms.string("ALPAKA_ACCELERATOR_NAMESPACE::portabletest::TestDeviceObject"),
            name = cms.InputTag("produceHostObject", "instance", "@currentProcess"),
        ),
        cms.PSet(
            type = cms.string("ALPAKA_ACCELERATOR_NAMESPACE::portabletest::TestDeviceObject"),
            name = cms.InputTag("aliasHostObject"),
        ),
    )
)

process.pathSoA = cms.Path(
    process.mpiController +
    process.producePortableObjects +
    process.produceHostObject +
    process.emptyVector +
    process.sender
)
