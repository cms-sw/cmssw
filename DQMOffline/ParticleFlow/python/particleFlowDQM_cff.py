import FWCore.ParameterSet.Config as cms

# Particle Flow Candidates
from DQMOffline.ParticleFlow.pfAnalyzer_cfi import pfAnalyzer

pfAnalyzerDQM = pfAnalyzer.clone(
    folder = "ParticleFlow",
    pfCandidates = "particleFlow",
    TriggerResultsLabel = cms.InputTag("TriggerResults::HLT"),
    # TriggerNames = ["HLT_PFJet450"],  # only analyse events that fire this path (data or jet-triggered samples)
    TriggerNames = [""],  # passthrough: no trigger requirement
    pfAnalysis = cms.PSet(
        NPVBins = cms.vdouble(0, 100, 250),
        observables = cms.vstring(
            'pt;p_{T,PFC};50.;0.;350.',
            'eta;#eta;25;-5;5',
            'phi;#phi;25;-3.14;3.14',
            'energy;E;25;0;300',
        ),
        eventObservables = cms.vstring(),
        pfInJetObservables = cms.vstring(),
        binList2D = cms.vstring(
            '[eta;25;-5;5][phi;25;-3.14;3.14]',
            '[eta;25;-5;5][logPt;50;-1.5;4.]',
            '[eta;25;-5;5][pt;50;0;10.]',
            '[eta;25;-5;5][energy;25;0;50.]',
        ),
        cutList = cms.vstring(
            '[pt;1;0;10000]',
            '[pt;1;0;10000][abseta;0;1.47;4.;6.]',
            '[pt;0;1;2;4;10;20;50;100][abseta;0;1.47;4.;6.]',
        ),
        jetCutList = cms.vstring('[pt;20;10000]'),
    ),
)

pfAnalyzerMiniAODDQM = pfAnalyzer.clone(
    folder = "ParticleFlow/MiniAOD",
    pfCandidates = "packedPFCandidates",
    pfJetCollection = cms.InputTag("slimmedJets"),
    PVCollection = "offlineSlimmedPrimaryVertices",
    puppiWeight = cms.InputTag(""), # no external value map in miniAOD: the weights are stored in the packed candidates
    TriggerResultsLabel = cms.InputTag("TriggerResults::HLT"),
    TriggerNames = [""],
    pfAnalysis = cms.PSet(
        NPVBins = cms.vdouble(0, 100, 250),
        observables = cms.vstring(
            'pt;p_{T,PFC};50.;0.;350.',
            'eta;#eta;25;-5;5',
            'phi;#phi;25;-3.14;3.14',
            'energy;E;25;0;300',
        ),
        eventObservables = cms.vstring('NPFC;N_{PFC};500;0;10000;100;0;100',),
        pfInJetObservables = cms.vstring('PFSpectrum;E_{PF}/E_{jet};50;0;1',),
        binList2D = cms.vstring(
            '[eta;25;-5;5][phi;25;-3.14;3.14]',
            '[eta;25;-5;5][logPt;50;-1.5;4.]',
            '[eta;25;-5;5][pt;50;0;10.]',
            '[eta;25;-5;5][energy;25;0;50.]',
        ),
        cutList = cms.vstring(
            '[pt;1;0;10000]',
            '[pt;1;0;10000][abseta;0;1.47;4.;6.]',
            '[pt;0;1;2;4;10;20;50;100][abseta;0;1.47;4.;6.]',
        ),
        jetCutList = cms.vstring('[pt;20;10000]'),
    ),
)
