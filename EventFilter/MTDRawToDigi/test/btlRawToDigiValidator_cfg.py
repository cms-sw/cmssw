import FWCore.ParameterSet.Config as cms
from FWCore.ParameterSet.VarParsing import VarParsing

options = VarParsing('analysis')
options.setDefault('inputFiles', 'file:step2.root')
options.register('accelerators', '*', VarParsing.multiplicity.singleton, VarParsing.varType.string,
                 'accelerators to use (e.g. cpu, gpu-nvidia, gpu-amd; * = all available)')
options.register('failOnMismatch', False, VarParsing.multiplicity.singleton, VarParsing.varType.bool,
                 'throw an exception for any event where the unpacked digis do not match the reference')
options.register('debug', True, VarParsing.multiplicity.singleton, VarParsing.varType.bool,
                 'verbose (DEBUG) printout of the validator and of the unpacker')
options.register('writeOutput', True, VarParsing.multiplicity.singleton, VarParsing.varType.bool,
                 'write the output file')
options.parseArguments()

import Configuration.Geometry.defaultPhase2ConditionsEra_cff as _settings
import Geometry.MTDCommonData.defaultMTDConditionsEra_cff as _mtdgeo
_mtdgeo.check_mtdgeo()
_PH2_GLOBAL_TAG, _PH2_ERA = _settings.get_era_and_conditions(_mtdgeo.MTD_DEFAULT_VERSION)
from Configuration.ProcessModifiers.dd4hep_cff import dd4hep

process = cms.Process("BTLUNPACKERVALID",_PH2_ERA, dd4hep)

process.load('Configuration.StandardSequences.Services_cff')
process.load('Configuration.EventContent.EventContent_cff')
process.load('Configuration.StandardSequences.MagneticField_cff')
process.load('Geometry.MTDCommonData.GeometryDD4hepExtendedRun4MTDDefaultReco_cff')

process.maxEvents = cms.untracked.PSet(input = cms.untracked.int32(options.maxEvents))

process.source = cms.Source("PoolSource",
                            fileNames = cms.untracked.vstring(options.inputFiles)
                            )

process.load("Configuration.StandardSequences.Accelerators_cff")

# Step 1: packer (btlDigiToRaw), with the readout map
process.load('EventFilter.MTDRawToDigi.btlDigiToRaw_cff')

# Step 2: unpacker (btlRawToDigi), with the readout map and the electronics -> DetId mapping
process.load('EventFilter.MTDRawToDigi.btlRawToDigi_cff')

# Step 3: validator
process.btlValidator = cms.EDAnalyzer('BTLRawToDigiValidator',
    refDigis  = cms.InputTag("mix", "MTDBarrel"),   # original SortedCollection
    testDigis = cms.InputTag("btlRawToDigi"),       # BTLDigiSoA from the unpacker (digi -> raw -> digi)
    failOnMismatch = cms.bool(options.failOnMismatch),
)

process.path = cms.Path(
    process.btlDigiToRaw
    + process.btlRawToDigi
    + process.btlValidator
)

process.load("FWCore.MessageLogger.MessageLogger_cfi")
process.MessageLogger.cerr.threshold = cms.untracked.string('INFO')
process.MessageLogger.cerr.INFO = cms.untracked.PSet(
    limit = cms.untracked.int32(0)
)
process.MessageLogger.cerr.BTLRawToDigiValidator = cms.untracked.PSet(
    #limit    = cms.untracked.int32(0),
    limit    = cms.untracked.int32(-1),
)

if options.debug:
    process.MessageLogger.cerr.threshold = "DEBUG"
    process.MessageLogger.cerr.DEBUG = cms.untracked.PSet(
        limit = cms.untracked.int32(-1)
    )

    process.MessageLogger.debugModules = cms.untracked.vstring("btlRawToDigi")

process.options = cms.untracked.PSet(
    wantSummary = cms.untracked.bool(True),
    accelerators = cms.untracked.vstring(options.accelerators)
)

if options.writeOutput:
    process.out = cms.OutputModule("PoolOutputModule",
        outputCommands = cms.untracked.vstring('keep *'),
        fileName = cms.untracked.string("OutputBTLRawToDigiValidator.root")
    )

    process.output = cms.EndPath(process.out)

