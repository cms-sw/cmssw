# Converts a file of the EDM scouting format (hltScouting.root) back to the flat tables of
# HLT-NANO, with the same table and column names:
#   cmsRun hltScoutingToNano_cfg.py inputFiles=file:hltScouting.root outputFile=hltScoutingNano.root
import FWCore.ParameterSet.Config as cms
from FWCore.ParameterSet.VarParsing import VarParsing

options = VarParsing("analysis")
options.parseArguments()

process = cms.Process("SCOUTINGNANO")
process.load("FWCore.MessageService.MessageLogger_cfi")
process.MessageLogger.cerr.FwkReport.reportEvery = 500
process.maxEvents = cms.untracked.PSet(input = cms.untracked.int32(options.maxEvents))
process.source = cms.Source("PoolSource", fileNames = cms.untracked.vstring(options.inputFiles))

process.load("HLTrigger.HLTScouting.hltScoutingToNano_cff")
process.nano = cms.Path(process.hltScoutingToNanoSequence)

process.out = cms.OutputModule("NanoAODOutputModule",
    fileName = cms.untracked.string(options.outputFile or "hltScoutingNano.root"),
    outputCommands = cms.untracked.vstring(
        "drop *", "keep nanoaodFlatTable_*_*_SCOUTINGNANO", "keep edmTriggerResults_TriggerResults__*"),
    compressionAlgorithm = cms.untracked.string("LZMA"),
    compressionLevel = cms.untracked.int32(9))
process.end = cms.EndPath(process.out)
