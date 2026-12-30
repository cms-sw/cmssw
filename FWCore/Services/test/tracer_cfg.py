# Configuration file for Tracer service

import FWCore.ParameterSet.Config as cms

process = cms.Process("TEST")

process.load("FWCore.Framework.test.cmsExceptionsFatal_cff")

process.Tracer = cms.Service("Tracer",
                         useMessageLogger=cms.untracked.bool(False),
                         fileName=cms.untracked.string("tracer.log"))

process.maxEvents = cms.untracked.PSet(
    input = cms.untracked.int32(20)
)

process.source = cms.Source("EmptySource",
    numberEventsInRun = cms.untracked.uint32(20),
    numberEventsInLuminosityBlock = cms.untracked.uint32(20)
)

process.WhatsItESProducer = cms.ESProducer("WhatsItESProducer",
    doodadLabel = cms.string('Two')
)

process.DoodadESSource = cms.ESSource("DoodadESSource",
    appendToDataLabel = cms.string('Two')
)

process.get = cms.EDAnalyzer("EventSetupRecordDataGetter",
    toGet = cms.VPSet(cms.PSet(
        record = cms.string('GadgetRcd'),
        data = cms.vstring('edmtest::WhatsIt', 
                           'edmtest::Doodad/Two')
    ))
)

process.callIDRun = cms.EDProducer("edmtest::global::RunIntProducer",
    transitions = cms.int32(2),
    cachevalue = cms.int32(20)
)
process.callIDLumi = cms.EDProducer("edmtest::global::LumiIntProducer",
    transitions = cms.int32(2),
    cachevalue = cms.int32(20)
)
process.callIDBeginProcess = cms.EDProducer("edmtest::global::TestBeginProcessBlockProducer",
    transitions = cms.int32(21),
    consumesBeginProcessBlock = cms.InputTag("")
)
process.callIDEndProcess = cms.EDProducer("edmtest::global::TestEndProcessBlockProducer",
    transitions = cms.int32(21),
    consumesEndProcessBlock = cms.InputTag("")
)
process.callIDProcess = cms.EDProducer("edmtest::global::ProcessBlockIntProducer",
    transitions = cms.int32(22),
    consumesBeginProcessBlock = cms.InputTag("callIDBeginProcess", "begin"),
    consumesEndProcessBlock = cms.InputTag("callIDEndProcess", "end")
)

process.print1 = cms.OutputModule("AsciiOutputModule")

process.print2 = cms.OutputModule("AsciiOutputModule")

process.callIDPath = cms.Path(process.callIDRun + process.callIDLumi + process.callIDBeginProcess +
                              process.callIDEndProcess + process.callIDProcess)
process.p = cms.EndPath(process.print1*process.print2 + process.get)
