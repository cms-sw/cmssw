# Runs TICLCandidateValidator on a test event with a candidate whose trackster is in a second product.
import FWCore.ParameterSet.Config as cms
from FWCore.ParameterSet.VarParsing import VarParsing
from DQMServices.Core.DQMEDAnalyzer import DQMEDAnalyzer

options = VarParsing()
options.register("recoTracks", "testEvent", VarParsing.multiplicity.singleton, VarParsing.varType.string,
                 "Track collection of the validator")
options.register("mapsOnOwnTracksters", False, VarParsing.multiplicity.singleton, VarParsing.varType.bool,
                 "The associator maps index the second trackster product")
options.parseArguments()

process = cms.Process("TEST")
process.load("DQMServices.Core.DQMStore_cfi")
process.source = cms.Source("EmptySource")
process.maxEvents.input = 1

process.testEvent = cms.EDProducer("TICLCandidateValidatorTestProducer",
                                   mapsOnOwnTracksters=cms.bool(options.mapsOnOwnTracksters))
process.candidateValidator = DQMEDAnalyzer("TICLCandidateValidatorTestAnalyzer",
                                           recoTracks=cms.InputTag(options.recoTracks))
process.p = cms.Path(process.testEvent + process.candidateValidator)
