import FWCore.ParameterSet.Config as cms

hltMu9TrkIsoVVLEle23CaloIdLTrackIdLIsoVLDZFilter = cms.EDFilter("HLT2PhotonMuonDZ",
    saveTags = cms.bool(True),
    originTag1 = cms.VInputTag("hltEgammaCandidatesL1Seeded"),
    originTag2 = cms.VInputTag("hltPhase2L3MuonCandidates"),
    inputTag1 = cms.InputTag("hltEle23WPTightGsfTrackIsoL1SeededFilter"),
    inputTag2 = cms.InputTag("hltSingleMu9RelTrkIsoFiltered0p4"),
    electronTag = cms.InputTag("hltEgammaGsfElectronsL1Seeded"),
    triggerType1 = cms.int32(81),
    triggerType2 = cms.int32(83),
    MinDR = cms.double(-1.0),
    MaxDZ = cms.double(0.2),
    MinN = cms.int32(1),
    MinPixHitsForDZ = cms.int32(1),
    checkSC = cms.bool(False)
)
