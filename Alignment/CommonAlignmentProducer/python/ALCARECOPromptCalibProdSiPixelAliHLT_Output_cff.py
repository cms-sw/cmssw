import FWCore.ParameterSet.Config as cms

OutALCARECOPromptCalibProdSiPixelAliHLT_noDrop = cms.PSet(
    SelectEvents = cms.untracked.PSet(
        SelectEvents = cms.vstring('pathALCARECOPromptCalibProdSiPixelAliHLT')
    ),
    outputCommands = cms.untracked.vstring(
        'keep *_SiPixelAliMillePedeFileConverterHLT_*_*')
)

OutALCARECOPromptCalibProdSiPixelAliHLT=OutALCARECOPromptCalibProdSiPixelAliHLT_noDrop.clone()
OutALCARECOPromptCalibProdSiPixelAliHLT.outputCommands.insert(0, "drop *")
