import FWCore.ParameterSet.Config as cms

#AOD content
RecoLocalFastTimeAOD = cms.PSet(
    outputCommands = cms.untracked.vstring()
)

#RECO content
RecoLocalFastTimeRECO = cms.PSet(
    outputCommands = cms.untracked.vstring(
        'keep *_mtdRecHits_*_*',
        'keep *_btlBaseRecHitsAoS_*_*',
        'keep *_etlBaseRecHitsAoS_*_*',
        'keep *_btlRecHitsAoS_*_*',
        'keep *_etlRecHitsAoS_*_*',
        'keep *_mtdClusters_*_*',
        'keep *_mtdMergedClusters_*_*',

    )
)
RecoLocalFastTimeRECO.outputCommands.extend(RecoLocalFastTimeAOD.outputCommands)

#FEVT
RecoLocalFastTimeFEVT = cms.PSet(
    outputCommands = cms.untracked.vstring(
        'keep *_mtdUncalibratedRecHits_*_*',
        'keep *_mtdTrackingRecHits_*_*',
    )
)
RecoLocalFastTimeFEVT.outputCommands.extend(RecoLocalFastTimeRECO.outputCommands)

#FEVTHLT content
RecoLocalFastTimeFEVTHLT = cms.PSet(
    outputCommands = cms.untracked.vstring(
        'keep *_hltMtdRecHits_*_*',
        'keep *_hltMtdClusters_*_*',
        'keep *_hltMtdUncalibratedRecHits_*_*',
        'keep *_hltMtdTrackingRecHits_*_*',
    )
)
