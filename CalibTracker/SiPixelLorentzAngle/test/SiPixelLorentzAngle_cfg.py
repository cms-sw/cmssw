"""
Writes the pixel Lorentz angle trees from RECO or ALCARECO.

cmsRun SiPixelLorentzAngle_cfg.py inputFiles=file:step3.root outputFile=LA.root
cmsRun SiPixelLorentzAngle_cfg.py inputFiles=/store/... era=Run3_2025 globalTag=auto:run3_data geometry=DB \
       trackCollection=ALCARECOSiPixelCalSingleMuonTight clusterCollection=ALCARECOSiPixelCalSingleMuonTight

The defaults are the ones of the default Phase 2 geometry.
"""
import importlib

import FWCore.ParameterSet.Config as cms
from FWCore.ParameterSet.VarParsing import VarParsing
import Configuration.Geometry.defaultPhase2ConditionsEra_cff as phase2Defaults

defaultGlobalTag, _ = phase2Defaults.get_era_and_conditions(phase2Defaults.DEFAULT_VERSION)

options = VarParsing("analysis")
options.setDefault("outputFile", "SiPixelLorentzAngleTrees.root")
options.setDefault("maxEvents", -1)
def addOption(name, default, description, varType=VarParsing.varType.string):
    options.register(name, default, VarParsing.multiplicity.singleton, varType, description)

addOption("geometry", "Extended" + phase2Defaults.DEFAULT_VERSION, "geometry scenario, or DB to read it from the global tag")
addOption("era", "", "name of the era; empty for the one of the default Phase 2 geometry")
addOption("globalTag", defaultGlobalTag, "global tag")
addOption("trackCollection", "generalTracks", "input tracks")
addOption("clusterCollection", "", "ALCARECO label of the pixel and strip clusters; empty for RECO")
addOption("ptMin", 3., "minimum track pT", VarParsing.varType.float)
addOption("simData", False, "fill the sim hits (needs the digi-sim links and sim hits in the input)", VarParsing.varType.bool)
addOption("nThreads", 1, "number of threads", VarParsing.varType.int)
options.register("secondaryFiles", [], VarParsing.multiplicity.list, VarParsing.varType.string,
                 "parent files, for the products that are not in the input files")
options.parseArguments()

if options.era:
    era = getattr(importlib.import_module("Configuration.Eras.Era_%s_cff" % options.era), options.era)
else:
    _, era = phase2Defaults.get_era_and_conditions(phase2Defaults.DEFAULT_VERSION)

process = cms.Process("LA", era)

process.load("FWCore.MessageService.MessageLogger_cfi")
process.MessageLogger.cerr.FwkReport.reportEvery = 1000
process.load("Configuration.StandardSequences.Services_cff")
if options.geometry == "DB":
    process.load("Configuration.StandardSequences.GeometryRecoDB_cff")
else:
    process.load("Configuration.Geometry.Geometry%sReco_cff" % options.geometry)
process.load("Configuration.StandardSequences.MagneticField_cff")
process.load("Configuration.StandardSequences.Reconstruction_cff")
process.load("Configuration.StandardSequences.FrontierConditions_GlobalTag_cff")
from Configuration.AlCa.GlobalTag import GlobalTag
process.GlobalTag = GlobalTag(process.GlobalTag, options.globalTag, "")

process.maxEvents.input = options.maxEvents
process.options.numberOfThreads = options.nThreads
process.source = cms.Source("PoolSource",
                            fileNames = cms.untracked.vstring(options.inputFiles),
                            secondaryFileNames = cms.untracked.vstring(options.secondaryFiles))

# refit the tracks, to have the trajectories
process.load("RecoTracker.TrackProducer.TrackRefitters_cff")
process.TrackRefitter.src = options.trackCollection
process.TrackRefitter.TrajectoryInEvent = True
process.TrackRefitter.NavigationSchool = ""

if options.clusterCollection:
    process.MeasurementTrackerEvent.pixelClusterProducer = options.clusterCollection
    process.MeasurementTrackerEvent.inactivePixelDetectorLabels = []
    process.MeasurementTrackerEvent.badPixelFEDChannelCollectionLabels = []
    if hasattr(process.MeasurementTrackerEvent, "stripClusterProducer"):
        process.MeasurementTrackerEvent.stripClusterProducer = options.clusterCollection
        process.MeasurementTrackerEvent.inactiveStripDetectorLabels = []
    if process.MeasurementTrackerEvent.Phase2TrackerCluster1DProducer.value():
        process.MeasurementTrackerEvent.Phase2TrackerCluster1DProducer = options.clusterCollection

process.load("CalibTracker.SiPixelLorentzAngle.SiPixelLorentzAngle_cfi")
process.SiPixelLorentzAngle.src = "TrackRefitter"
process.SiPixelLorentzAngle.ptMin = options.ptMin
process.SiPixelLorentzAngle.simData = options.simData

process.TFileService = cms.Service("TFileService", fileName = cms.string(options.outputFile))

process.p = cms.Path(process.offlineBeamSpot +
                     process.MeasurementTrackerEvent +
                     process.TrackRefitter +
                     process.SiPixelLorentzAngle)
