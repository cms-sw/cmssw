import FWCore.ParameterSet.Config as cms

hltL3fL1Mu723and720fFiltered23 = cms.EDFilter("HLTMuonTrkL1TkMuFilter",
    inputCandCollection = cms.InputTag("hltPhase2L3MuonCandidates"),
    inputMuonCollection = cms.InputTag("hltPhase2L3Muons"),
    maxAbsEta = cms.double(1e+99),
    maxNormalizedChi2 = cms.double(1e+99),
    minMuonHits = cms.int32(-1),
    minMuonStations = cms.int32(1),
    minN = cms.uint32(1),
    minPt = cms.double(23.0),
    minTrkHits = cms.int32(2),
    l1GTAlgoBlockTag = cms.InputTag("l1tGTAlgoBlockProducer"),
    l1GTAlgoNames = cms.vstring(
        "L1T_TkMuonTkEle7_23",
        "L1T_TkMuonTkIsoEle7_20"
    ),
    saveTags = cms.bool(True)
)
