# Runs TICLCandidateExtraTableProducer on candidates whose trackster is in the configured tracksters or in a second
# product. With readFile=True the job reads the output of the first job, which drops the second product.
import FWCore.ParameterSet.Config as cms
from FWCore.ParameterSet.VarParsing import VarParsing
from Configuration.Eras.Era_Phase2C26I13M9_cff import Phase2C26I13M9

options = VarParsing()
options.register("readFile", False, VarParsing.multiplicity.singleton, VarParsing.varType.bool,
                 "Read the candidates from the output of the first job")
options.parseArguments()

process = cms.Process("READ" if options.readFile else "WRITE", Phase2C26I13M9)
process.load("Configuration.Geometry.GeometryExtendedRun4D128Reco_cff")
process.load("Configuration.StandardSequences.MagneticField_cff")
process.load("TrackingTools.MaterialEffects.MaterialPropagator_cfi")
process.load("Configuration.StandardSequences.FrontierConditions_GlobalTag_cff")
from Configuration.AlCa.GlobalTag import GlobalTag
process.GlobalTag = GlobalTag(process.GlobalTag, "auto:phase2_realistic_T35", "")

from DPGAnalysis.HGCalNanoAOD.hgcalTICLCandidates_cfi import ticlCandidateExtraTable
process.extraTable = ticlCandidateExtraTable.clone(src="testEvent", tracksters="testEvent", tracks="testEvent",
                                                   produceGeneralTrackBoundary=False)
del process.extraTable.linkedTracksters

if options.readFile:
    process.source = cms.Source("PoolSource", fileNames=cms.untracked.vstring("file:candidates.root"))
    process.p = cms.Path(process.extraTable)
else:
    process.source = cms.Source("EmptySource")
    process.maxEvents.input = 2
    process.testEvent = cms.EDProducer("TICLCandidateNanoTestProducer")
    process.p = cms.Path(process.testEvent + process.extraTable)
    process.edmOut = cms.OutputModule("PoolOutputModule", fileName=cms.untracked.string("file:candidates.root"),
                                      outputCommands=cms.untracked.vstring("keep *_testEvent_*_*",
                                                                           "drop *_testEvent_own_*"))

process.nanoOut = cms.OutputModule("NanoAODOutputModule",
                                   fileName=cms.untracked.string("nano_%s.root" % process.name_()),
                                   outputCommands=cms.untracked.vstring(
                                       "drop *", "keep nanoaodFlatTable_extraTable_TICLCandidatesExtraTable_*"))
process.e = cms.EndPath(process.nanoOut)
if not options.readFile:
    process.e += process.edmOut
