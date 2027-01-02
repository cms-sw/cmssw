import FWCore.ParameterSet.Config as cms

OutALCARECOHcalCalPedestalRaw_noDrop = cms.PSet(
    SelectEvents = cms.untracked.PSet(
        SelectEvents = cms.vstring('pathALCARECOHcalCalPedestalRaw')
    ),
    outputCommands = cms.untracked.vstring(
        'keep FEDRawDataCollection_hltHcalCalibrationRaw_*_HLT',
        'keep edmTriggerResults_*_*_HLT')
)

OutALCARECOHcalCalPedestalRaw = OutALCARECOHcalCalPedestalRaw_noDrop.clone()
OutALCARECOHcalCalPedestalRaw.outputCommands.insert(0, "drop *")
