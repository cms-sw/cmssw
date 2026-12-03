import FWCore.ParameterSet.Config as cms

# HLT flavour of the ParticleFlow DQM.
#
# The offline miniAOD sequence (DQMOfflinePFMiniAOD in DQMForPF_cff) reads MiniAOD: pat::Jet and
# pat::PackedCandidate.  HLT produces neither, so only the two candidate-level
# analyzers are provided here, pointed at the HLT collections:
#
#   hltParticleFlowTmp        the full HLT PF candidate collection; it is what
#                             hltAK4PFPuppiJets is clustered from, so it is the
#                             analogue of offline particleFlow/packedPFCandidates
#   hltOfflinePrimaryVertices the vertices used by the HLT PF chain
#
# The jet-level part of the offline sequence is deliberately not reproduced:
# Validation/RecoJets already provides hltJetValidation for
# hltAK4PFPuppiJets / hltAK4PFJets / hltAK4PFCHSJets.
#
# The offset plots are booked per (candidate type, mu) and (type, npv); events whose mu or npv
# has no plot are not filled. The defaults stop at 100, so Phase-2 PU200 needs its own ranges.
from DQMOffline.ParticleFlow.offsetAnalyzerDQM_cff import offsetAnalyzerDQM, offsetDQMPostProcessor, plotPSet, createTH1DVPSet
import Validation.RecoParticleFlow.defaults_cfi as default

# Only the post-processor's (mean mu, mean npv) profile is used, so book just the values of
# Run 3 (mu < 80), Phase-2 PU140/150 (130-159) and PU200 (mu = 200, npv 44-83 measured).
MU_RANGES_PHASE2 = [range(0, 80), range(130, 160), range(190, 220)]
MU_HIGH_PHASE2 = 220
NPV_HIGH_PHASE2 = 100

def createOffsetVPSetPhase2():
    plots = []
    for pftype in default.candidateType:
        for murange in MU_RANGES_PHASE2:
            for mu in murange:
                name = default.offset_name("mu", mu, pftype)
                plots += [plotPSet(name, name + ";#eta;<Offset Energy_{T}> [GeV]",
                                   "muPlots/mu{0}".format(mu),
                                   0, 0, 0, default.eBinsOffset, default.eLowOffset,
                                   default.eHighOffset, default.etaBinsOffset)]
        for npv in range(default.npvLowOffset, NPV_HIGH_PHASE2):
            name = default.offset_name("npv", npv, pftype)
            plots += [plotPSet(name, name + ";#eta;<Offset Energy_{T}> [GeV]",
                               "npvPlots/npv{0}".format(npv),
                               0, 0, 0, default.eBinsOffset, default.eLowOffset,
                               default.eHighOffset, default.etaBinsOffset)]
    return plots

offsetAnalyzerDQMHLT = offsetAnalyzerDQM.clone(
    dqmDir = "HLT/ParticleFlow/Offset/",
    pfTag  = "hltParticleFlowTmp",
    pvTag  = "hltOfflinePrimaryVertices",
    muTag  = "addPileupInfo",
    muHigh = MU_HIGH_PHASE2,
    npvHigh = NPV_HIGH_PHASE2,
    offsetPlots = createOffsetVPSetPhase2(),
    th1dPlots = createTH1DVPSet(MU_HIGH_PHASE2, NPV_HIGH_PHASE2),
)

# ---------------------------------------------------------------------------
# DQMOffline/ParticleFlow PFAnalyzer, HLT instance.
#
# The plugin reads its inputs through edm::View, so it needs no change for the HLT types.
#
# The cut list uses the fine |eta| binning around the HGCAL edge (2.6, 2.7, 2.8,
# 2.9, 3.0) that the package's own config carries commented out -- that is the
# region where JME reported the TICLv5 jet structure, so the PF candidate
# spectra are binned to resolve it.
from DQMOffline.ParticleFlow.particleFlowDQM_cff import pfAnalyzerDQM

pfAnalyzerDQMHLT = pfAnalyzerDQM.clone(
    folder = "HLT/ParticleFlow",
    pfCandidates        = "hltParticleFlowTmp",
    pfJetCollection     = "hltAK4PFPuppiJets",
    PVCollection        = "hltOfflinePrimaryVertices",
    puppiWeight         = "hltPFPuppi",
    TriggerResultsLabel = cms.InputTag("TriggerResults::HLT"),
    TriggerNames        = [""],
    eventSelection      = "nocut",     # W' is not a dijet sample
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
            '[eta;25;-5;5][pt;100;0;10.]',
            '[eta;25;-5;5][energy;50;0;50.]',
        ),
        # inclusive, then resolved in |eta| across the HGCAL edge
        cutList = cms.vstring(
            '[pt;1;0;10000]',
            '[pt;1;0;10000][abseta;0;1.47;4.;6.]',
            '[pt;0;1;2;4;10;20;50;100][abseta;0;1.47;4.;6.]',
        ),
        jetCutList = cms.vstring('[pt;20;10000]'),
    ),
)

offsetDQMPostProcessorHLT = offsetDQMPostProcessor.clone(
    offsetDir = "HLT/ParticleFlow/Offset/",
    muHigh = MU_HIGH_PHASE2,
    npvHigh = NPV_HIGH_PHASE2,
)

hltPFDQM = cms.Sequence(
    pfAnalyzerDQMHLT +
    offsetAnalyzerDQMHLT
)

hltPFDQMHarvest = cms.Sequence(
    offsetDQMPostProcessorHLT
)
