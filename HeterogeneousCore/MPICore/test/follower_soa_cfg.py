import FWCore.ParameterSet.Config as cms

process = cms.Process("MPIFollower")

process.options.numberOfThreads = 4
process.options.numberOfStreams = 4
process.options.wantSummary = False

process.load("FWCore.ParameterSet.MessageLogger")
process.MessageLogger.cerr.MPI = cms.untracked.PSet(
    reportEvery = cms.untracked.int32( 1 ),
    limit = cms.untracked.int32( 10000000 )
)

process.load("HeterogeneousCore.MPIServices.MPIService_cfi")
process.load("HeterogeneousCore.MPIServices.MPIConsistencyChecker_cfi")

process.load("Configuration.StandardSequences.Accelerators_cff")

from HeterogeneousCore.MPICore.modules import *

process.source = MPISource(mode = 'CommWorld',
    controllerProcessName = 'MPIController'
)

process.maxEvents.input = -1

# receive and validate a portable object, a portable collection, and some
# portable multi-block collections
process.receiver = MPIReceiver(
    upstream = "source",
    instance = 42,
    products = [
        dict(
            type = "PortableHostObject<portabletest::TestStruct>",
            label = ""
        ),
        dict(
            type = "PortableHostCollection<portabletest::TestSoALayout<128,false> >",
            label = ""
        ),
        dict(
            type = "PortableHostCollection<portabletest::SoABlocks2<128,false> >",
            label = ""
        ),
        dict(
            type = "PortableHostCollection<portabletest::SoABlocks3<128,false> >",
            label = ""
        ),
        dict(
            type = "ushort",
            label = "backend"
        ),
        dict(
            type = "std::vector<double>",
            label = ""
        )
    ]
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


# Same thing, but this time disabling TrivialSerialisation so all products are
# serialized through ROOT
process.receiverNoTrivialSerialisation = MPIReceiver(
    upstream = "receiver",
    instance = 43,
    enableTrivialSerialisation = False,
    products = [
        dict(
            type = "PortableHostObject<portabletest::TestStruct>",
            label = ""
        ),
        dict(
            type = "PortableHostCollection<portabletest::TestSoALayout<128,false> >",
            label = ""
        ),
        dict(
            type = "PortableHostCollection<portabletest::SoABlocks2<128,false> >",
            label = ""
        ),
        dict(
            type = "PortableHostCollection<portabletest::SoABlocks3<128,false> >",
            label = ""
        ),
        dict(
            type = "ushort",
            label = "backend"
        )
    ]
)

process.validatePortableCollectionsNoTrivialSerialisation = cms.EDAnalyzer("TestAlpakaAnalyzer",
    source = cms.InputTag("receiverNoTrivialSerialisation")
)

process.validatePortableObjectNoTrivialSerialisation = cms.EDAnalyzer("TestAlpakaObjectAnalyzer",
    source = cms.InputTag("receiverNoTrivialSerialisation")
)

process.pathSoA = cms.Path(
    process.receiver +
    process.validatePortableCollections +
    process.validatePortableObject +
    process.validateEmptyVector +
    process.receiverNoTrivialSerialisation +
    process.validatePortableCollectionsNoTrivialSerialisation +
    process.validatePortableObjectNoTrivialSerialisation
)
