import FWCore.ParameterSet.Config as cms

from ..modules.hltAK4PFJetsForTaus_cfi import *
from ..modules.hltL1GTAcceptFilter_cfi import *
from ..modules.hltFixedGridRhoFastjetAllCaloForEGamma_cfi import *
from ..modules.hltPFPuppiHT_cfi import *
from ..modules.hltPFPuppiMETTypeOneCorrector_cfi import *
from ..modules.hltPFPuppiMETTypeOne_cfi import *
from ..modules.hltPFPuppiMHT_cfi import *
from ..modules.hltParticleFlowClusterECALUncorrectedUnseeded_cfi import *
from ..modules.hltParticleFlowClusterECALUnseeded_cfi import *
from ..modules.hltParticleFlowRecHitECALUnseeded_cfi import *
from ..modules.hltPhase2L3MuonCandidates_cfi import *
from ..modules.hltPhase2L3MuonsEcalIsodR0p3dRVeto0p000MuonSeeded_cfi import *
from ..modules.hltPhase2L3MuonsHcalIsodR0p3dRVeto0p000_cfi import *
from ..modules.hltPhase2L3MuonsHgcalLCIsodR0p2dRVetoEM0p00dRVetoHad0p02minEEM0p00minEHad0p00MuonSeeded_cfi import *
from ..modules.hltPhase2L3MuonsTrkIsoRegionalNewdR0p3dRVeto0p005dz0p25dr0p20ChisqInfPtMin0p0Cut0p07_cfi import *
from ..modules.hltEgammaEleL1TrkIsoUnseeded_cfi import *
from ..modules.hltEgammaClusterShapeUnseeded_cfi import *
from ..modules.hltEgammaR9Unseeded_cfi import *
from ..modules.hltEgammaEcalPFClusterIsoUnseeded_cfi import *
from ..modules.hltEgammaEleGsfTrackIsoUnseeded_cfi import *
from ..modules.hltEgammaHcalPFClusterIsoUnseeded_cfi import *
from ..sequences.HLTAK4PFJetsReconstruction_cfi import *
from ..sequences.HLTAK4PFPuppiJetsReconstruction_cfi import *
from ..sequences.HLTBeginSequence_cfi import *
from ..sequences.HLTBtagDeepFlavourSequencePFPuppi_cfi import *
from ..sequences.HLTEndSequence_cfi import *
from ..sequences.HLTHPSDeepTauPFTauSequence_cfi import *
from ..sequences.HLTTICLLocalRecoSequence_cfi import *
from ..sequences.HLTHgcalTiclPFClusteringForEgammaUnseededSequence_cfi import *
from ..sequences.HLTLocalrecoSequence_cfi import *
from ..sequences.HLTMuonsSequence_cfi import *
from ..sequences.HLTPFPuppiMETReconstruction_cfi import *
from ..sequences.HLTPFTauHPS_cfi import *
from ..sequences.HLTParticleFlowSequence_cfi import *
from ..sequences.HLTElePixelMatchUnseededSequence_cfi import *
from ..sequences.HLTGsfElectronUnseededSequence_cfi import *
from ..sequences.HLTPhase2L3MuonGeneralTracksSequence_cfi import *
from ..sequences.HLTEcalPFClusteringMuonSeededSequence_cfi import *
from ..sequences.HLTTICLLocalRecoMuonSeededSequence_cfi import *
from ..sequences.HLTPFClusteringForEgammaUnseededSequence_cfi import *
from ..sequences.HLTRawToDigiSequence_cfi import *
from ..sequences.HLTTrackingSequence_cfi import *
from ..sequences.HLTEndSequence_cfi import *

DST_PFScouting = cms.Path(
    HLTBeginSequence
    + hltL1GTAcceptFilter
    + HLTRawToDigiSequence
    + HLTLocalrecoSequence
    + HLTTICLLocalRecoSequence
    + HLTTrackingSequence
    + HLTMuonsSequence
    + HLTParticleFlowSequence
    + hltParticleFlowRecHitECALUnseeded
    + hltParticleFlowClusterECALUncorrectedUnseeded
    + hltParticleFlowClusterECALUnseeded
    + HLTHgcalTiclPFClusteringForEgammaUnseededSequence
    + HLTPFClusteringForEgammaUnseededSequence
    + hltFixedGridRhoFastjetAllCaloForEGamma
    + HLTElePixelMatchUnseededSequence
    + HLTGsfElectronUnseededSequence
    + hltEgammaEleL1TrkIsoUnseeded
    + hltEgammaClusterShapeUnseeded
    + hltEgammaR9Unseeded
    + hltEgammaEcalPFClusterIsoUnseeded
    + hltEgammaEleGsfTrackIsoUnseeded
    + hltEgammaHcalPFClusterIsoUnseeded
    + hltPhase2L3MuonCandidates
    + HLTPhase2L3MuonGeneralTracksSequence
    + HLTEcalPFClusteringMuonSeededSequence
    + HLTTICLLocalRecoMuonSeededSequence
    + hltPhase2L3MuonsEcalIsodR0p3dRVeto0p000MuonSeeded
    + hltPhase2L3MuonsHcalIsodR0p3dRVeto0p000
    + hltPhase2L3MuonsHgcalLCIsodR0p2dRVetoEM0p00dRVetoHad0p02minEEM0p00minEHad0p00MuonSeeded
    + hltPhase2L3MuonsTrkIsoRegionalNewdR0p3dRVeto0p005dz0p25dr0p20ChisqInfPtMin0p0Cut0p07
    + HLTAK4PFJetsReconstruction
    + hltAK4PFJetsForTaus
    + HLTPFTauHPS
    + HLTHPSDeepTauPFTauSequence
    + HLTAK4PFPuppiJetsReconstruction
    + hltPFPuppiHT
    + hltPFPuppiMHT
    + HLTBtagDeepFlavourSequencePFPuppi
    + HLTPFPuppiMETReconstruction
    + hltPFPuppiMETTypeOneCorrector
    + hltPFPuppiMETTypeOne
    + HLTEndSequence
)
