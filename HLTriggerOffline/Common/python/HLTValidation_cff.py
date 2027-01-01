from Validation.RecoTrack.HLTmultiTrackValidator_cff import *
from Validation.RecoVertex.HLTmultiPVvalidator_cff import *
from Validation.RecoVertex.HLTSecondaryVertexValidation_cff import *
from HLTriggerOffline.Muon.HLTMuonVal_cff import *
from HLTriggerOffline.Tau.Validation.HLTTauValidation_cff import *
from HLTriggerOffline.Egamma.EgammaValidationAutoConf_cff import *
from HLTriggerOffline.HeavyFlavor.heavyFlavorValidationSequence_cff import *
from HLTriggerOffline.JetMET.Validation.HLTJetMETValidation_cff import *
#from HLTriggerOffline.special.hltAlCaVal_cff import *
from HLTriggerOffline.SUSYBSM.SusyExoValidation_cff import *
from HLTriggerOffline.Higgs.HiggsValidation_cff import *
from HLTriggerOffline.B2G.b2gHLTValidation_cff import *
from HLTriggerOffline.Exotica.ExoticaValidation_cff import *
from HLTriggerOffline.SMP.SMPValidation_cff import *
from HLTriggerOffline.Btag.HltBtagValidation_cff import *
from HLTriggerOffline.Egamma.HLTmultiTrackValidatorGsfTracks_cff import *
# HCAL
from Validation.HcalDigis.HLTHcalDigisParam_cfi import *
from Validation.HcalRecHits.HLTHcalRecHitParam_cfi import *
## SiTracker Phase2
from Validation.SiTrackerPhase2V.HLTPhase2TrackerValidationFirstStep_cff import *
# Gen-level Validation
from Validation.HLTrigger.HLTGenValidation_cff import *
from Validation.Configuration.globalValidation_cff import *
# PF
from Validation.RecoParticleFlow.hltPFValidation_cfi import *
#MTD
from Validation.MtdValidation.hltMtdValidation_cff import *

# HGCAL Rechit Calibration
from Validation.HGCalValidation.hgcalHitCalibrationDefault_cfi import hgcalHitCalibrationDefault as _hgcalHitCalibrationDefault
hgcalHitCalibrationHLT = _hgcalHitCalibrationDefault.clone(
    ticlGeom = cms.ESInputTag('', 'hlt'),
    folder = "HLT/HGCalHitCalibration",
    recHitsEE = ("hltHGCalRecHit", "HGCEERecHits", "HLT"),
    recHitsFH = ("hltHGCalRecHit", "HGCHEFRecHits", "HLT"),
    recHitsBH = ("hltHGCalRecHit", "HGCHEBRecHits", "HLT"),
    hgcalMultiClusters = "None",
    electrons = "None",
    photons = "None",
    caloParticles = cms.InputTag("mix", "MergedCaloTruth")
)
from Configuration.ProcessModifiers.premix_stage2_cff import premix_stage2
premix_stage2.toModify(hgcalHitCalibrationHLT,
    caloParticles = cms.InputTag("mixData", "MergedCaloTruth")
)

# HGCAL validation
from Validation.HGCalValidation.HLTHGCalValidator_cff import *
from SimCalorimetry.TICLSimProducers.HLTSimTracksters_cff import *

# offline dqm:
# from DQMOffline.Trigger.DQMOffline_Trigger_cff.py import *
from DQMOffline.Trigger.HLTTauDQMOffline_cff import *
from DQMOffline.Trigger.EgHLTOfflineSource_cfi import *
#from DQMOffline.Trigger.MuonTrigRateAnalyzer_cfi import *

# online dqm:
from DQMOffline.Trigger.HLTMonTau_cfi import *
from DQMOffline.ParticleFlow.DQMForPF_HLT_cff import *

# additional producer sequence prior to hltvalidation
# to evacuate producers/filters from the EndPath
hltassociation = cms.Sequence(
    hltMultiTrackValidation
    +hltMultiPVValidation
    +HLTSecondaryVertexValidation
    +egammaSelectors
    +ExoticaValidationProdSeq
    +hltMultiTrackValidationGsfTracks
    +hltJetPreValidSeq
    )
from Configuration.Eras.Modifier_phase1Pixel_cff import phase1Pixel

# Temporary Phase-2 config
from Configuration.Eras.Modifier_phase2_common_cff import phase2_common
from Configuration.ProcessModifiers.ticl_barrel_cff import ticl_barrel

# Create the modified sequence for phase 2
_phase2_hltassociation = hltassociation.copyAndExclude([
    egammaSelectors,
    ExoticaValidationProdSeq,
])

# Add hltTrackerphase2ValidationSource to the sequence
_phase2_hltassociation += hltTrackerphase2ValidationSource

# Add HGCal SimTracksters
_phase2_hltassociation += hltTiclSimTrackstersSeq

# Add gentau reference for validation
_phase2_hltassociation += tauPreValidSeq

# Apply the modification
phase2_common.toReplaceWith(hltassociation, _phase2_hltassociation)

from Configuration.ProcessModifiers.phase2CAVectorHits_cff import phase2CAVectorHits
from Validation.SiTrackerPhase2V.phase2OTValidateVectorHitsSoA_cfi import phase2OTValidateVectorHitsSoA as _phase2OTValidateVectorHitsSoA
hltVectorHitsSoAValidator = _phase2OTValidateVectorHitsSoA.clone(
    vectorHitsSrc = "hltPhase2OTVectorHitsSoA",
    otRecHitsSrc = "hltCAOTRecHitsSoA",
    recHitSrc = "hltSiPhase2RecHits",
    clusterTPAssociationSrc = "hltTPClusterProducer",
    beamSpot = "hltOnlineBeamSpot"
)
_phase2_hltassociation_vector_hits = _phase2_hltassociation.copy()
_phase2_hltassociation_vector_hits += hltVectorHitsSoAValidator
(phase2_common & phase2CAVectorHits).toReplaceWith(hltassociation, _phase2_hltassociation_vector_hits)

# hcal
from DQMOffline.Trigger.HCALMonitoring_cff import *

hltvalidationCommon = cms.Sequence(
    hcalMonitoringSequence
)

hltvalidationWithMC = cms.Sequence(
    HLTMuonVal
    +HLTTauVal
    +egammaValidationSequence
    +heavyFlavorValidationSequence
    +HLTJetMETValSeq
    +HLTSusyExoValSeq
    +HiggsValidationSequence
    +ExoticaValidationSequence
    +b2gHLTriggerValidation
    +SMPValidationSequence
    +hltbtagValidationSequence #too noisy for now
    +hltHCALdigisAnalyzer+hltHCALRecoAnalyzer+hltHCALNoiseRates # HCAL
)

# Exclude everything except Muon and JetMET for now. Add HGCAL Hit Calibration
_hltvalidationWithMC_Phase2 = hltvalidationWithMC.copyAndExclude([#HLTMuonVal,
  #HLTTauVal,
  egammaValidationSequence,
  heavyFlavorValidationSequence,
  #HLTJetMETValSeq,
  HLTSusyExoValSeq,
  HiggsValidationSequence,
  ExoticaValidationSequence,
  b2gHLTriggerValidation,
  SMPValidationSequence,
  hltHCALdigisAnalyzer,
  hltHCALRecoAnalyzer,
  hltHCALNoiseRates])
_hltvalidationWithMC_Phase2.insert(-1, hgcalHitCalibrationHLT)
_hltvalidationWithMC_Phase2.insert(-1, hltHgcalValSeq)
_hltvalidationWithMC_Phase2.insert(-1, hltTICLPFValidation)
_hltvalidationWithMC_Phase2.insert(-1, hltPFDQM)
_hltvalidationWithMC_Phase2.insert(0, hltGENValidation)
_hltvalidationWithMC_Phase2.insert(-1, PFValSeq)

# Add at the end only when mtd_at_hlt is active
from Configuration.ProcessModifiers.mtd_at_hlt_cff import mtd_at_hlt
mtd_at_hlt.toModify(
    _hltvalidationWithMC_Phase2,
    func=lambda seq: seq.insert(-1, hltMtdRecoValid)
)

phase2_common.toReplaceWith(hltvalidationWithMC, _hltvalidationWithMC_Phase2)

# PF validation runs for Run-3 and Phase-2 only (not Run-2)
from Configuration.Eras.Modifier_run3_common_cff import run3_common
_hltvalidationWithMC_Run3 = hltvalidationWithMC.copy()
_hltvalidationWithMC_Run3 += PFValSeq
run3_common.toReplaceWith(hltvalidationWithMC, _hltvalidationWithMC_Run3)

hltvalidationWithData = cms.Sequence(
)

hltvalidation = cms.Sequence(
    hltvalidationCommon *
    hltvalidationWithMC *
    hltvalidationWithData
)

# from Configuration.StandardSequences.Validation_cff import prevalidation
# ImportError: cannot import name 'prevalidation' from partially initialized module 'Configuration.StandardSequences.Validation_cff' (most likely due to a circular import)
hltprevalidation = cms.Sequence( cms.SequencePlaceholder("mix") * globalPrevalidation * hltassociation * metPreValidSeq * jetPreValidSeq )
phase2_common.toReplaceWith(hltprevalidation, hltprevalidation.copyAndExclude([cms.SequencePlaceholder("mix"),globalPrevalidation,metPreValidSeq,jetPreValidSeq]))

from Validation.Configuration.hltHGCalSimValid_cff import hltRecHitMapProducer as _hltRecHitMapProducer
hltprevalidation.insert(-1, _hltRecHitMapProducer)

from Validation.Configuration import hltHGCalSimValid_cff as _hltHGCalSimValid
_hltprevalidation_Phase2 = hltprevalidation.copy()
_hltprevalidation_Phase2.insert(-1, _hltHGCalSimValid.hltHgcalPrevalidation)
phase2_common.toReplaceWith(hltprevalidation, _hltprevalidation_Phase2)

from Validation.Configuration.hltBarrelSimValid_cff import *
_hltprevalidation_Phase2_WithBarrel = _hltprevalidation_Phase2.copy()
_hltprevalidation_Phase2_WithBarrel.insert(-1, hltBarrelPrevalidation)
ticl_barrel.toReplaceWith(hltprevalidation, _hltprevalidation_Phase2_WithBarrel)

hltvalidationCommon = hltvalidationCommon.copy()
hltvalidationWithMC = hltvalidationWithMC.copy()
hltvalidationWithData = hltvalidationWithData.copy()
_hltvalidationWithMC_Phase2 = _hltvalidationWithMC_Phase2.copy()
phase2_common.toReplaceWith(hltvalidationWithMC, _hltvalidationWithMC_Phase2)

from Validation.HGCalValidation.HLTBarrelValidator_cff import hltBarrelValidator
_hltvalidationWithMC_Phase2_WithBarrel = _hltvalidationWithMC_Phase2.copy()
_hltvalidationWithMC_Phase2_WithBarrel.insert(-1, hltBarrelValidator)
ticl_barrel.toReplaceWith(hltvalidationWithMC, _hltvalidationWithMC_Phase2_WithBarrel)

hltvalidation = cms.Sequence(
    hltvalidationCommon * # HCAL RecHit analyzer
    hltvalidationWithMC *
    hltvalidationWithData
)

# some hlt collections have no direct fastsim equivalent
# remove the dependent modules for now
# probably it would be rather easy to add or fake these collections
from Configuration.Eras.Modifier_fastSim_cff import fastSim
fastSim.toReplaceWith(hltassociation, hltassociation.copyAndExclude([
    hltMultiTrackValidation,
    hltMultiPVValidation,
    hltMultiTrackValidationGsfTracks
]))

from Configuration.Eras.Modifier_pp_on_XeXe_2017_cff import pp_on_XeXe_2017
from Configuration.ProcessModifiers.pp_on_AA_cff import pp_on_AA
for e in [pp_on_XeXe_2017, pp_on_AA]:
    e.toReplaceWith(hltvalidation, hltvalidation.copyAndExclude([HiggsValidationSequence]))

hltvalidation_preprod = cms.Sequence(
  HLTTauVal
  +heavyFlavorValidationSequence
  +HLTSusyExoValSeq
# +HiggsValidationSequence
)

hltvalidation_prod = cms.Sequence(
)

trigdqm_forValidation = cms.Sequence(
    hltMonTauReco+HLTTauDQMOffline
    +egHLTOffDQMSource
)

hltvalidation_withDQM = cms.Sequence(
    hltvalidation
    +trigdqm_forValidation
)
