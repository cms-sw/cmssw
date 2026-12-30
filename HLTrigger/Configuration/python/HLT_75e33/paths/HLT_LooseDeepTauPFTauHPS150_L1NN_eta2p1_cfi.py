import FWCore.ParameterSet.Config as cms

from ..sequences.HLTBeginSequence_cfi import *
from ..sequences.HLTRawToDigiSequence_cfi import *
from ..sequences.HLTTICLLocalRecoSequence_cfi import *
from ..sequences.HLTLocalrecoSequence_cfi import *
from ..sequences.HLTTrackingSequence_cfi import *
from ..sequences.HLTMuonsSequence_cfi import *
from ..sequences.HLTParticleFlowSequence_cfi import *
from ..sequences.HLTPFTauHPS_cfi import *
from ..sequences.HLTHPSDeepTauPFTauSequence_cfi import *
from ..sequences.HLTEndSequence_cfi import *
from ..modules.hltHpsPFTau150PreDeepTau_cfi import *
from ..modules.hltL1SingleNNTau150_cfi import *
from ..modules.hltAK4PFJets_cfi import *
from ..modules.hltHpsSelectedPFTauLooseTauWPDeepTau_cfi import *
from ..modules.hltHpsPFTau150LooseTauWPDeepTau_cfi import *

HLT_LooseDeepTauPFTauHPS150_L1NN_eta2p1 = cms.Path(
    HLTBeginSequence 
    + hltL1SingleNNTau150                              
    + HLTRawToDigiSequence 
    + HLTLocalrecoSequence 
    + HLTTICLLocalRecoSequence 
    + HLTTrackingSequence 
    + HLTMuonsSequence 
    + HLTParticleFlowSequence 
    + hltAK4PFJets 
    + HLTPFTauHPS 
    + hltHpsPFTau150PreDeepTau 
    + HLTHPSDeepTauPFTauSequence 
    + hltHpsSelectedPFTauLooseTauWPDeepTau 
    + hltHpsPFTau150LooseTauWPDeepTau 
    + HLTEndSequence 
)
