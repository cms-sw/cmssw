import FWCore.ParameterSet.Config as cms

# primary vertex filter
primaryVertexFilterForPbPbJetSkim = cms.EDFilter("VertexSelector",
    src = cms.InputTag("offlineSlimmedPrimaryVertices"),
    cut = cms.string("!isFake && abs(z) <= 25 && position.Rho <= 2"), 
    filter = cms.bool(True),
)

# jet filter
goodJetsForPbPbJetSkim = cms.EDFilter("PATJetSelector",
    src = cms.InputTag("slimmedJets"),
    cut = cms.string("pt >= 80.0")
)
oneJetForPbPbJetSkim = cms.EDFilter("PATCandViewCountFilter",
    src = cms.InputTag("goodJetsForPbPbJetSkim"),
    minNumber = cms.uint32(1),
    maxNumber = cms.uint32(1000000),
)

# skim sequence
PbPbJetSkimSequence = cms.Sequence(
    primaryVertexFilterForPbPbJetSkim *
    goodJetsForPbPbJetSkim *
    oneJetForPbPbJetSkim
)

# skim content
from Configuration.EventContent.EventContent_cff import MINIAODEventContent
PbPbJetSkimContent = MINIAODEventContent.clone()
PbPbJetSkimContent.outputCommands += ["drop *_*_*_SKIM", "drop *_dedxEstimator_*_*"]
