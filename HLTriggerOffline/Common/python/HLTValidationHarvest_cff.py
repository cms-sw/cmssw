from DQMOffline.ParticleFlow.DQMForPF_HLT_cff import *
from HLTriggerOffline.B2G.b2gHLTValidationHarvest_cff import *
from HLTriggerOffline.Btag.HltBtagPostValidation_cff import *
from HLTriggerOffline.Common.HLTValidationQT_cff import *
from HLTriggerOffline.Egamma.EgammaPostProcessor_cfi import *
from HLTriggerOffline.Egamma.HLTpostProcessorGsfTracker_cfi import *
from HLTriggerOffline.Exotica.hltExoticaPostProcessors_cff import *
from HLTriggerOffline.HeavyFlavor.heavyFlavorValidationHarvestingSequence_cff import *
from HLTriggerOffline.Higgs.HLTHiggsPostVal_cff import *
from HLTriggerOffline.JetMET.Validation.HLTJetMETPostVal_cff import *
from HLTriggerOffline.Muon.HLTMuonPostVal_cff import *
from HLTriggerOffline.SMP.HLTSMPPostVal_cff import *
from HLTriggerOffline.SUSYBSM.SUSYBSM_postProcessor_cff import *
from HLTriggerOffline.Tau.Validation.HLTTauPostValidation_cfi import *
from Validation.HGCalValidation.BarrelPostProcessor_cff import *
from Validation.HGCalValidation.HLTHGCalPostProcessor_cff import *
from Validation.HLTrigger.HLTGenValidationHarvesting_cff import *
from Validation.MtdValidation.hltMtdPostProcessor_cff import *
from Validation.RecoParticleFlow.hltPFPostProcessor_cfi import hltPFClusterPostProcessor, hltPFClusterTruthGraphPostProcessor
from Validation.RecoTrack.HLTpostProcessorTracker_cfi import *
from Validation.RecoVertex.HLTSecondaryVertexPostProcessor_cff import *
from Validation.RecoVertex.HLTpostProcessorVertex_cfi import *

# truth-graph cluster harvesting runs in addition to the legacy one in Phase-2 truth jobs
hltPFPostValSeq = cms.Sequence(hltPFClusterPostProcessor)
from Configuration.ProcessModifiers.enableTruth_cff import enableTruth as _enableTruth
from Configuration.Eras.Modifier_phase2_hgcal_cff import phase2_hgcal as _phase2_hgcal
(_enableTruth & _phase2_hgcal).toReplaceWith(hltPFPostValSeq, cms.Sequence(hltPFClusterPostProcessor + hltPFClusterTruthGraphPostProcessor))

hltpostvalidation = cms.Sequence( 
    postProcessorHLTtrackingSequence
    +postProcessorHLTvertexing
    +postProcessorHLTvertexingReconstructableSim
    +hltPFPostValSeq
    +HLTSecondaryVertexPostProcessorSequence
    +HLTMuonPostVal
    +HLTTauPostVal
    +EgammaPostVal
    + postProcessorHLTgsfTrackingSequence
    +heavyFlavorValidationHarvestingSequence
    +HLTJetMETPostVal
    #+HLTAlCaPostVal
    +SusyExoPostVal
    +hltvalidationqt
    +HLTHiggsPostVal
    +hltExoticaPostProcessors
    +b2gHLTriggerValidationHarvest
    +HLTSMPPostVal
    +HltBTagPostVal
    +hltPFDQMHarvest
    )
from Configuration.Eras.Modifier_phase1Pixel_cff import phase1Pixel

# Temporary Phase-2 configuration
# Exclude everything except JetMET for now
_phase2_hltpostvalidation = hltpostvalidation.copyAndExclude([#HLTTauPostVal,
                                                              EgammaPostVal,
                                                              heavyFlavorValidationHarvestingSequence,
                                                              #HLTJetMETPostVal,
                                                              #HLTAlCaPostVal,
                                                              SusyExoPostVal,
                                                              hltvalidationqt,
                                                              HLTHiggsPostVal,
                                                              hltExoticaPostProcessors,
                                                              b2gHLTriggerValidationHarvest,
                                                              HLTSMPPostVal,
                                                              HltBTagPostVal,
                                                              #hltPFDQMHarvest,
                                                              ])
# Add HGCal validation
_phase2_hltpostvalidation += hltHcalValidatorPostProcessor

# Add HLT gen validation
_phase2_hltpostvalidation += hltGenValidationClient

from Configuration.ProcessModifiers.mtd_at_hlt_cff import mtd_at_hlt
# Add MTD validation only when mtd_at_hlt is active
mtd_at_hlt.toModify(
    _phase2_hltpostvalidation,
    func=lambda seq: seq.insert(-1, hltMtdValidationPostProcessor)
)

from Configuration.Eras.Modifier_phase2_common_cff import phase2_common
phase2_common.toReplaceWith(hltpostvalidation, _phase2_hltpostvalidation)

# Add  vector hit harvesting when phase2CAVectorHits modifier is active
from Configuration.ProcessModifiers.phase2CAVectorHits_cff import phase2CAVectorHits
from Validation.SiTrackerPhase2V.Phase2OTHarvestVectorHitsSoA_cfi import *
_phase2_hltpostvalidation_vector_hits = _phase2_hltpostvalidation.copy()
_phase2_hltpostvalidation_vector_hits += postProcessorHLTVectorHitsSoASequence
(phase2_common & phase2CAVectorHits).toReplaceWith(hltpostvalidation, _phase2_hltpostvalidation_vector_hits)

_phase2_hltpostvalidation_WithBarrel = _phase2_hltpostvalidation.copy()
_phase2_hltpostvalidation_WithBarrel += barrelValidatorPostProcessor
from Configuration.ProcessModifiers.ticl_barrel_cff import ticl_barrel
ticl_barrel.toReplaceWith(hltpostvalidation, _phase2_hltpostvalidation_WithBarrel)

# ticl_barrel replaces the sequence built above, so the two-modifier case needs its own arm
_phase2_hltpostvalidation_vectorHits_WithBarrel = _phase2_hltpostvalidation_vector_hits.copy()
_phase2_hltpostvalidation_vectorHits_WithBarrel += barrelValidatorPostProcessor
(phase2_common & phase2CAVectorHits & ticl_barrel).toReplaceWith(hltpostvalidation,
                                                            _phase2_hltpostvalidation_vectorHits_WithBarrel)

# fastsim customs
from Configuration.Eras.Modifier_fastSim_cff import fastSim
fastSim.toReplaceWith(hltpostvalidation, hltpostvalidation.copyAndExclude([
    postProcessorHLTtrackingSequence,
    postProcessorHLTvertexing,
    postProcessorHLTgsfTrackingSequence,
    # remove this:    hltvalidationqt ?
    # remove this:    hltExoticaPostProcessors ?
]))
    
hltpostvalidation_preprod = cms.Sequence( 
    postProcessorHLTtrackingSequence
    +postProcessorHLTvertexing
    +HLTTauPostVal
    +heavyFlavorValidationHarvestingSequence
    +SusyExoPostVal
    + postProcessorHLTgsfTrackingSequence
    #+HLTHiggsPostVal
    )

hltpostvalidation_prod = cms.Sequence( 
    postProcessorHLTtrackingSequence
    +postProcessorHLTvertexing
    + postProcessorHLTgsfTrackingSequence
    )
