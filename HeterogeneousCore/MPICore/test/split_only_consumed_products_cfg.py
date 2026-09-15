import FWCore.ParameterSet.Config as cms

# Used by testSplitterSendsOnlyConsumedProducts.sh. Offloads fromSource,
# viaSourceAlias, fromLocalOther, viaLocalAlias, thingsViaMixed, remoteSum,
# remoteViaAlias and checkESPrefer to a remote process.
#
# The splitter should send, in each direction, only the data products that are
# consumed on the other side, matched by type and product instance name.
# EDAliases are not sent themselves: the data products they point to are sent
# under their original labels, and the EDAliases are recreated on the other side.
#
# The data products:
#    - the Source produces an edmtest::IntProduct with value 4.
#    - localSum produces two edmtest::IntProduct, with instances "" and "other",
#      both with value 3.
#    - remoteSum adds 4 + 4 + 3 + 3 = 14.
#
# The local process should send to the remote one:
#    - ("source", ""): read directly by fromSource, and through aliasOfSource by
#      viaSourceAlias.
#    - ("localSum", "other"): read directly by fromLocalOther, and through
#      aliasOfLocalSum by viaLocalAlias.
#    - ("things", ""): read through the mixed EDAlias by thingsViaMixed.
#
# The local process should not send:
#    - localProducer: read only by localSum, which stays local.
#    - ("localSum", ""): no offloaded module reads it.
#
# The remote process should send back to the local one:
#    - ("remoteSum", "other"): read directly by checkRemoteSum, and through
#      aliasOfRemoteSum by checkAliasOfRemoteSum.
#    - ("remoteViaAlias", ""): read by checkRemoteViaAlias.
#
# The remote process should not send back:
#    - ("remoteSum", "") and ("remoteViaAlias", "other"): no local module reads
#      them.
#    - the results of fromSource, viaSourceAlias, fromLocalOther, viaLocalAlias
#      and thingsViaMixed: they are read only in the remote process, or not at all.
#
# The mixed EDAlias points to data products of both the Source and things, but
# thingsViaMixed reads only the one of things. When thingsViaMixed is the only
# offloaded module, only things should be sent, and nothing of the Source.
#
# The local IntTestAnalyzers check that they read 14. A data product that is not
# sent, or is sent under the wrong label, makes them fail or throw
# ProductNotFound.
#
# With --use-portable-mpi-modules, the Alpaka modules are offloaded too.
#
# The local process should send to the remote one:
#    - the three collections of localPortable, read by useLocalPortable and
#      checkLocalPortable. useLocalPortable reads the first collection on the
#      device, and checkLocalPortable reads the host copies of all three. The
#      splitter writes each collection once, with its backend-independent device
#      type. Therefore, on a GPU the three collections move as device products,
#      and the receiver creates their host copies again.
#
#    - the collection of localCollection and the object of localObject, read
#      through the EDAlias portableAlias by useAliasCollection and
#      verifyAliasObject. The EDAlias takes all the products of both producers
#      under the product instance "", so the splitter recreates it with the type
#      "*". The receivers of the portable MPI modules take labels of their
#      own, so the entries do not cover the tokens that the receivers put under
#      that product instance. verifyAliasObject checks the values of the
#      object. useLocalCollection reads the collection of localCollection
#      directly, through an EDAlias with the label of the producer.
#
# The remote process should send back to the local one:
#    - the three collections and the object of remotePortable, read by
#      useRemotePortable, checkRemotePortable and
#      checkRemotePortableCollections.
#
# Offloading only checkLocalPortable without --use-portable-mpi-modules should
# send the host copies of the three collections of localPortable, also on a GPU.
#
# The generated configurations should be the same with and without a GPU.
#
# The TestAlpakaAnalyzers check the size of the first of the collections they
# read, so they fail if that collection is not sent whole.
#
# Two EventSetup modules provide the same record, and an ESPrefer chooses the
# one with the value 5. checkESPrefer is offloaded, and checks that it reads 5,
# so the remote process must have the same ESPrefer.

process = cms.Process("SPLITPRODUCTS")

process.options.numberOfThreads = 1
process.options.numberOfStreams = 1
process.options.numberOfConcurrentLuminosityBlocks = 1
process.options.wantSummary = True

process.source = cms.Source("IntSource")
process.maxEvents.input = 10

process.load("Configuration.StandardSequences.Accelerators_cff")

# EventSetup modules, and an ESPrefer
process.preferredProvider = cms.ESProducer("LoadableDummyProvider", value=cms.untracked.int32(5))
process.otherProvider = cms.ESProducer("LoadableDummyProvider", value=cms.untracked.int32(0))
process.prefer("preferredProvider")
process.LoadableDummyESSource = cms.ESSource("LoadableDummyESSource")
process.checkESPrefer = cms.EDAnalyzer("TestESDummyDataAnalyzer", expected=cms.int32(5))

# local producers
process.localProducer = cms.EDProducer("IntProducer", ivalue=cms.int32(3))
process.localSum = cms.EDProducer("AddIntsProducer", labels=cms.VInputTag(cms.InputTag("localProducer")))
process.things = cms.EDProducer("ThingProducer")

# EDAliases of local data products
process.aliasOfSource = cms.EDAlias(source=cms.VPSet(cms.PSet(type=cms.string("edmtestIntProduct"))))
process.aliasOfLocalSum = cms.EDAlias(
    localSum=cms.VPSet(
        cms.PSet(
            type=cms.string("edmtestIntProduct"),
            fromProductInstance=cms.string("other"),
            toProductInstance=cms.string("fromOther"),
        )
    )
)
process.mixed = cms.EDAlias(
    source=cms.VPSet(cms.PSet(type=cms.string("edmtestIntProduct"))),
    things=cms.VPSet(cms.PSet(type=cms.string("edmtestThings"), fromProductInstance=cms.string(""))),
)

# offloaded modules
process.fromSource = cms.EDProducer("AddIntsProducer", labels=cms.VInputTag(cms.InputTag("source")))
process.viaSourceAlias = cms.EDProducer("AddIntsProducer", labels=cms.VInputTag(cms.InputTag("aliasOfSource")))
process.fromLocalOther = cms.EDProducer("AddIntsProducer", labels=cms.VInputTag(cms.InputTag("localSum", "other")))
process.viaLocalAlias = cms.EDProducer(
    "AddIntsProducer", labels=cms.VInputTag(cms.InputTag("aliasOfLocalSum", "fromOther"))
)
process.thingsViaMixed = cms.EDProducer("OtherThingProducer", thingTag=cms.InputTag("mixed"))
process.remoteSum = cms.EDProducer(
    "AddIntsProducer",
    labels=cms.VInputTag("fromSource", "viaSourceAlias", "fromLocalOther", "viaLocalAlias"),
)
process.aliasOfRemoteSum = cms.EDAlias(
    remoteSum=cms.VPSet(
        cms.PSet(
            type=cms.string("edmtestIntProduct"),
            fromProductInstance=cms.string("other"),
            toProductInstance=cms.string(""),
        )
    )
)
process.remoteViaAlias = cms.EDProducer("AddIntsProducer", labels=cms.VInputTag(cms.InputTag("aliasOfRemoteSum")))

# Alpaka producers, and their consumers in the other process
process.localPortable = cms.EDProducer(
    "TestAlpakaProducer@alpaka", size=cms.int32(42), size2=cms.int32(33), size3=cms.int32(61)
)
process.remotePortable = process.localPortable.clone()
process.useLocalPortable = cms.EDProducer(
    "TestAlpakaGlobalProducerNoOutput@alpaka", source=cms.InputTag("localPortable")
)
process.checkLocalPortable = cms.EDAnalyzer(
    "TestAlpakaAnalyzer", source=cms.InputTag("localPortable"), expectSize=cms.int32(42)
)
process.useRemotePortable = cms.EDProducer(
    "TestAlpakaGlobalProducerNoOutput@alpaka", source=cms.InputTag("remotePortable")
)
process.checkRemotePortable = cms.EDAnalyzer("TestAlpakaObjectAnalyzer", source=cms.InputTag("remotePortable"))
process.checkRemotePortableCollections = cms.EDAnalyzer(
    "TestAlpakaAnalyzer", source=cms.InputTag("remotePortable"), expectSize=cms.int32(42)
)
# two Alpaka producers with different types, an EDAlias of both, and its consumers in the other process
process.alpakaESRecordASource = cms.ESSource(
    "EmptyESSource", recordName=cms.string("AlpakaESTestRecordA"), iovIsRunNotTime=cms.bool(True),
    firstValid=cms.vuint32(1)
)
process.esProducerA = cms.ESProducer("cms::alpakatest::TestESProducerA", value=cms.int32(42))
process.alpakaESProducerA = cms.ESProducer("TestAlpakaESProducerA@alpaka")
process.localCollection = cms.EDProducer("TestAlpakaGlobalProducerOffset@alpaka")
process.localObject = cms.EDProducer("TestAlpakaGlobalProducerImplicitCopyToDevice@alpaka")
process.portableAlias = cms.EDAlias(
    localCollection=cms.VPSet(cms.PSet(type=cms.string("*"), fromProductInstance=cms.string(""))),
    localObject=cms.VPSet(cms.PSet(type=cms.string("*"), fromProductInstance=cms.string(""))),
)
process.useAliasCollection = cms.EDProducer(
    "TestAlpakaGlobalProducerNoOutput@alpaka", source=cms.InputTag("portableAlias")
)
process.verifyAliasObject = cms.EDProducer(
    "TestAlpakaVerifyObjectOnDevice@alpaka", source=cms.InputTag("portableAlias")
)
process.useLocalCollection = cms.EDProducer(
    "TestAlpakaGlobalProducerNoOutput@alpaka", source=cms.InputTag("localCollection")
)

# local checks
process.checkRemoteSum = cms.EDAnalyzer(
    "IntTestAnalyzer", moduleLabel=cms.untracked.InputTag("remoteSum", "other"), valueMustMatch=cms.untracked.int32(14)
)
process.checkAliasOfRemoteSum = cms.EDAnalyzer(
    "IntTestAnalyzer", moduleLabel=cms.untracked.InputTag("aliasOfRemoteSum"), valueMustMatch=cms.untracked.int32(14)
)
process.checkRemoteViaAlias = cms.EDAnalyzer(
    "IntTestAnalyzer", moduleLabel=cms.untracked.InputTag("remoteViaAlias"), valueMustMatch=cms.untracked.int32(14)
)

process.path = cms.Path(
    process.localProducer
    + process.localSum
    + process.things
    + process.fromSource
    + process.viaSourceAlias
    + process.fromLocalOther
    + process.viaLocalAlias
    + process.thingsViaMixed
    + process.remoteSum
    + process.remoteViaAlias
)
process.checks = cms.EndPath(
    process.checkRemoteSum + process.checkAliasOfRemoteSum + process.checkRemoteViaAlias + process.checkESPrefer
)
process.portable = cms.Path(
    process.localPortable
    + process.remotePortable
    + process.useLocalPortable
    + process.useRemotePortable
    + process.localCollection
    + process.localObject
    + process.useAliasCollection
    + process.verifyAliasObject
    + process.useLocalCollection
)
process.portableChecks = cms.EndPath(
    process.checkLocalPortable + process.checkRemotePortable + process.checkRemotePortableCollections
)
