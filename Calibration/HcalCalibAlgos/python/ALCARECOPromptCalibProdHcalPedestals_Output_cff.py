import FWCore.ParameterSet.Config as cms

OutALCARECOPromptCalibProdHcalPedestals_noDrop = cms.PSet(
    SelectEvents = cms.untracked.PSet(
        SelectEvents = cms.vstring('pathALCARECOPromptCalibProdHcalPedestals')
    ),
    outputCommands = cms.untracked.vstring(
        'keep *_MEtoEDMConvertHcalPedestals_*_*')
)

OutALCARECOPromptCalibProdHcalPedestals = OutALCARECOPromptCalibProdHcalPedestals_noDrop.clone()
OutALCARECOPromptCalibProdHcalPedestals.outputCommands.insert(0, "drop *")
