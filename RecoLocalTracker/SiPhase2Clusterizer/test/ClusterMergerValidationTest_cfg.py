# Imports
import FWCore.ParameterSet.Config as cms

# Create a new CMS process
process = cms.Process('clusterMergerValidation')

# Import all the necessary files
process.load('Configuration.StandardSequences.Services_cff')
process.load('FWCore.MessageService.MessageLogger_cfi')
process.load('Configuration.Geometry.GeometryExtendedRun4D121Reco_cff')
process.load('Configuration.StandardSequences.MagneticField_cff')
process.load('Configuration.StandardSequences.FrontierConditions_GlobalTag_cff')

from Configuration.AlCa.GlobalTag import GlobalTag
process.GlobalTag = GlobalTag(process.GlobalTag, 'auto:phase2_realistic_T35', '')


# Number of events (-1 = all)
process.maxEvents = cms.untracked.PSet(
    # input = cms.untracked.int32(-1)
    input = cms.untracked.int32(100)
)

# Input file
# dataset: /RelValTTbar_14TeV/CMSSW_15_1_0-150X_mcRun4_realistic_v1_STD_RegeneratedGS_Run4D110_noPU-v1/GEN-SIM-RECO
# new datasets: https://cmsweb.cern.ch/das/request?view=list&limit=50&instance=prod%2Fglobal&input=dataset%3D%2FRelValTTbar_14TeV%2FCMSSW_20_1_0_pre5*mcRun4*%2FGEN-SIM-RECO
# no pu: /RelValTTbar_14TeV/CMSSW_20_1_0_pre5-200X_mcRun4_realistic_v1_Run4_D121_pp_noPU_STD_Reference_20261031_202411_RV37-v1/GEN-SIM-RECO
# with pu: /RelValTTbar_14TeV/CMSSW_20_1_0_pre5-PU_200X_mcRun4_realistic_v1_STD_D121_RecoOnly_PU_20261031_202411_RV37-v1/GEN-SIM-RECO
process.source = cms.Source('PoolSource',

    fileNames = cms.untracked.vstring(
        '/store/relval/CMSSW_20_1_0_pre5/RelValTTbar_14TeV/GEN-SIM-RECO/200X_mcRun4_realistic_v1_Run4_D121_pp_noPU_STD_Reference_20261031_202411_RV37-v1/2830000/0cfd061c-bed5-4a2f-8bd0-bf193f667d6b.root', \
        '/store/relval/CMSSW_20_1_0_pre5/RelValTTbar_14TeV/GEN-SIM-RECO/200X_mcRun4_realistic_v1_Run4_D121_pp_noPU_STD_Reference_20261031_202411_RV37-v1/2830000/1c4b021d-d6c0-415b-9834-784b9614008f.root')

)

# Output
process.TFileService = cms.Service('TFileService',
    fileName = cms.string('file:clustermerger_validation.root')
)

# Fake bad strip source, loaded via the Geometry files. Masker and merger read the same
# SiPhase2OuterTrackerBadStripRcd payload in this job.
process.SiPhase2OTFakeBadStripsESSource.badComponentsFraction = 0.05

# Masked chain (under test): unmasked RelVal digis -> drop digis on bad strips (same as the
# digitizer's KillModules/DeadModules_DB) -> front end like clusterizer -> merger
process.maskedDigis = cms.EDProducer('Phase2TrackerDigiBadStripMasker',
    src = cms.InputTag('mix', 'Tracker')
)
process.load('RecoLocalTracker.SiPhase2Clusterizer.phase2TrackerClusterizer_cfi')
process.siPhase2Clusters.src = 'maskedDigis'
process.siPhase2Clusters.maxClusterSize = 8
process.siPhase2Clusters.splitAtChipBoundaries = True
process.load('RecoLocalTracker.SiPhase2Clusterizer.phase2TrackerClusterMerger_cfi')
process.siPhase2ClustersMerged.handleBadStrips = True
process.siPhase2ClustersMerged.maxBadStrips = 1

# case where the bad strips are simply rejected when reclustering
process.siPhase2ClustersMergedRejectMasked = process.siPhase2ClustersMerged.clone(
    handleBadStrips=False
)

# Reference: same unmasked digis, no size cap, no chip splitting
process.siPhase2ClustersRef = process.siPhase2Clusters.clone(
    src = 'mix:Tracker',
    maxClusterSize = 0,
    splitAtChipBoundaries = False
)

# clusters without bad strip masking, with size cap and chip splitting
process.siPhase2ClustersUnmasked = process.siPhase2Clusters.clone(
    src = "mix:Tracker"
)

# merges above clusters, should be equal to reference clusters
process.siPhase2ClustersUnmaskedMerged = process.siPhase2ClustersMerged.clone(
    src = cms.InputTag("siPhase2ClustersUnmasked"),
    handleBadStrips = False,
    maxBadStrips = 0,
)

process.MessageLogger.Phase2TrackerDigiBadStripMasker = dict()

# One analyzer per cluster collection; the module label is the folder name in the output file
process.analysisMerged = cms.EDAnalyzer('Phase2TrackerClusterizerValidation',
    src = cms.InputTag("siPhase2ClustersMerged"),
    links = cms.InputTag("simSiPixelDigis", "Tracker"),
    simhitsbarrel = cms.InputTag("g4SimHits", "TrackerHitsPixelBarrelLowTof"),
    simhitsendcap = cms.InputTag("g4SimHits", "TrackerHitsPixelEndcapLowTof"),
    simtracks = cms.InputTag("g4SimHits"),
    ECasRings = cms.bool(True),
    SimTrackMinPt = cms.double(2.)
)

process.analysisMaskedUnmerged = process.analysisMerged.clone(src = cms.InputTag("siPhase2Clusters"))
process.analysisReference = process.analysisMerged.clone(src = cms.InputTag("siPhase2ClustersRef"))
process.analysisUnmaskedMerged = process.analysisMerged.clone(src = cms.InputTag("siPhase2ClustersUnmaskedMerged"))
process.analysisMergedRejectMasked = process.analysisMerged.clone(src = cms.InputTag("siPhase2ClustersMergedRejectMasked"))

# Cluster by cluster comparison of the masked + merged clusters with the reference
process.comparison = cms.EDAnalyzer('Phase2TrackerClusterMergerComparison',
    test = cms.InputTag('siPhase2ClustersMerged'),
    reference = cms.InputTag('siPhase2ClustersRef'),
    links = cms.InputTag('simSiPixelDigis', 'Tracker'),
    simhitsbarrel = cms.InputTag('g4SimHits', 'TrackerHitsPixelBarrelLowTof'),
    simhitsendcap = cms.InputTag('g4SimHits', 'TrackerHitsPixelEndcapLowTof'),
    simtracks = cms.InputTag('g4SimHits'),
    SimTrackMinPt = cms.double(2.),
    maxBadStrips = process.siPhase2ClustersMerged.maxBadStrips
)

# Cluster by cluster comparison of the merged clusters with the reference
# All of the clusters should be either unchanged or recovered
process.truncation_validation = process.comparison.clone(
    test = cms.InputTag('siPhase2ClustersUnmaskedMerged'),
    reference = cms.InputTag('siPhase2ClustersRef'),
    maxBadStrips = process.siPhase2ClustersUnmaskedMerged.maxBadStrips
)

# Cluster by cluster comparison of merged clusters where masked strips are rejected
# with reference clusters
process.comparison_reject_masked = process.comparison.clone(
    test = cms.InputTag('siPhase2ClustersMergedRejectMasked'),
    reference = cms.InputTag('siPhase2ClustersRef'),
    maxBadStrips = process.siPhase2ClustersUnmaskedMerged.maxBadStrips
)

process.MessageLogger.Phase2TrackerClusterMergerComparison = dict()

# Processes to run
process.cluster_step = cms.Path(process.maskedDigis
                                + process.siPhase2Clusters
                                + process.siPhase2ClustersMerged
                                + process.siPhase2ClustersRef
                                + process.siPhase2ClustersUnmasked
                                + process.siPhase2ClustersUnmaskedMerged
                                + process.siPhase2ClustersMergedRejectMasked)

process.analyze_step = cms.Path(process.analysisMerged + process.analysisMaskedUnmerged + process.analysisReference
                                + process.analysisUnmaskedMerged + process.analysisMergedRejectMasked
                                + process.comparison + process.truncation_validation + process.comparison_reject_masked)

process.schedule = cms.Schedule(process.cluster_step, process.analyze_step) 
