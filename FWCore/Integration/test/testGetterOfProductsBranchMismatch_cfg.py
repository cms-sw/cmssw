import FWCore.ParameterSet.Config as cms

process = cms.Process("TEST")
process.source = cms.Source("EmptySource")
process.maxEvents.input = 1

process.thing = cms.EDProducer("ThingProducer", nThings=cms.int32(4))
process.test = cms.EDAnalyzer("TestGetterOfProductsBranchMismatch")
process.path = cms.Path(process.thing * process.test)
