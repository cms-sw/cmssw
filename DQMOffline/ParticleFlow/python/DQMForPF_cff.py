import FWCore.ParameterSet.Config as cms

from Validation.RecoParticleFlow.pfJetAnalyzer_cff import pfJetAnalyzer, pfJetAnalyzerMiniAOD
from Validation.RecoParticleFlow.pfJetAnalyzer_cff import pfPuppiJetAnalyzer, pfPuppiJetAnalyzerMiniAOD
from Validation.RecoParticleFlow.pfJetAnalyzer_cff import pfJetPostProcessor, pfJetPostProcessorMiniAOD
from DQMOffline.ParticleFlow.particleFlowDQM_cff import pfAnalyzerDQM, pfAnalyzerMiniAODDQM
from DQMOffline.ParticleFlow.offsetAnalyzerDQM_cff import offsetAnalyzerDQM, offsetAnalyzerMiniAODDQM
from DQMOffline.ParticleFlow.offsetAnalyzerDQM_cff import offsetDQMPostProcessor, offsetDQMPostProcessorMiniAOD
# Use also other POGs' analyzers for extended checks
from Validation.RecoMET.METRelValForDQM_cff import *
from Validation.RecoJets.JetValidation_cff import *

DQMOfflinePFAnalyzer = cms.Sequence(
  pfAnalyzerDQM
)

DQMOfflinePFMiniAOD = cms.Sequence(
  pfAnalyzerMiniAODDQM +
  pfJetAnalyzerMiniAOD +
  pfPuppiJetAnalyzerMiniAOD +
  offsetAnalyzerMiniAODDQM
)

DQMOfflinePF = cms.Sequence(
  pfAnalyzerDQM +
  pfJetAnalyzer +
  pfPuppiJetAnalyzer +
  offsetAnalyzerDQM
)

DQMHarvestPF = cms.Sequence(
  pfJetPostProcessor +
  offsetDQMPostProcessor
)

DQMHarvestPFMiniAOD = cms.Sequence(
  pfJetPostProcessorMiniAOD +
  offsetDQMPostProcessorMiniAOD
)

# MET & Jets sequence
DQMOfflinePFExtended = cms.Sequence(
    METValidationMiniAOD +
    JetValidationMiniAOD
)
