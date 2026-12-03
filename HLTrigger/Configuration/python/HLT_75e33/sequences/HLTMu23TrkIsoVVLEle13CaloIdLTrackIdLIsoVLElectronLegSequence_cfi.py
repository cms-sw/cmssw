import FWCore.ParameterSet.Config as cms

from ..modules.hltEgammaCandidatesWrapperL1Seeded_cfi import *
from ..modules.hltEgammaCandidatesL1Seeded_cfi import *
from ..modules.hltEgammaClusterShapeL1Seeded_cfi import *
from ..modules.hltEgammaHGCALIDVarsL1Seeded_cfi import *
from ..modules.hltEgammaHoverEL1Seeded_cfi import *

from ..modules.hltSingleEG13EtL1SeededFilter_cfi import *
from ..modules.hltEle13CaloIdLTrackIdLGsfOneOEMinusOneOPL1SeededFilter_cfi import *
from ..modules.hltEle13CaloIdLTrackIdLGsfDetaL1SeededFilter_cfi import *
from ..modules.hltEle13CaloIdLTrackIdLGsfDphiL1SeededFilter_cfi import *
from ..modules.hltSingleEG13CaloIdLClusterShapeL1SeededFilter_cfi import *
from ..modules.hltSingleEG13CaloIdLClusterShapeSigmavvL1SeededFilter_cfi import *
from ..modules.hltSingleEG13CaloIdLHgcalHEL1SeededFilter_cfi import *
from ..modules.hltSingleEG13CaloIdLHEL1SeededFilter_cfi import *
from ..modules.hltSingleEle13CaloIdLPixelMatchL1SeededFilter_cfi import *
from ..modules.hltSingleEle13CaloIdLPMS2L1SeededFilter_cfi import *

from ..modules.hltEle13WPTightGsfTrackIsoFromL1TracksL1SeededFilter_cfi import *
from ..modules.hltEgammaEleL1TrkIsoL1Seeded_cfi import *
from ..modules.hltEgammaEleGsfTrackIsoL1Seeded_cfi import *
from ..modules.hltEle13WPTightGsfTrackIsoL1SeededFilter_cfi import *
from ..sequences.HLTGsfElectronL1SeededSequence_cfi import *

from ..sequences.HLTTrackingSequence_cfi import *
from ..sequences.HLTDoFullUnpackingEgammaEcalL1SeededSequence_cfi import *
from ..sequences.HLTEGammaDoLocalHcalSequence_cfi import *
from ..sequences.HLTElePixelMatchL1SeededSequence_cfi import *
from ..sequences.HLTHgcalTiclPFClusteringForEgammaL1SeededSequence_cfi import *
from ..sequences.HLTPFClusteringForEgammaL1SeededSequence_cfi import *

HLTMu23TrkIsoVVLEle13CaloIdLTrackIdLIsoVLElectronLegSequence = cms.Sequence(
                                                         HLTDoFullUnpackingEgammaEcalL1SeededSequence
                                                         +HLTPFClusteringForEgammaL1SeededSequence
                                                         +HLTHgcalTiclPFClusteringForEgammaL1SeededSequence
                                                         +hltEgammaCandidatesL1Seeded
                                                         +hltEgammaCandidatesWrapperL1Seeded
                                                         +hltSingleEG13EtL1SeededFilter
                                                         +hltEgammaClusterShapeL1Seeded
                                                         +hltSingleEG13CaloIdLClusterShapeL1SeededFilter
                                                         +hltEgammaHGCALIDVarsL1Seeded
                                                         +hltSingleEG13CaloIdLClusterShapeSigmavvL1SeededFilter
                                                         +hltSingleEG13CaloIdLHgcalHEL1SeededFilter
                                                         +HLTEGammaDoLocalHcalSequence
                                                         +hltEgammaHoverEL1Seeded
                                                         +hltSingleEG13CaloIdLHEL1SeededFilter
                                                         +HLTElePixelMatchL1SeededSequence
                                                         +hltSingleEle13CaloIdLPixelMatchL1SeededFilter
                                                         +hltSingleEle13CaloIdLPMS2L1SeededFilter
                                                         +HLTGsfElectronL1SeededSequence
                                                         +hltEle13CaloIdLTrackIdLGsfOneOEMinusOneOPL1SeededFilter
                                                         +hltEle13CaloIdLTrackIdLGsfDetaL1SeededFilter
                                                         +hltEle13CaloIdLTrackIdLGsfDphiL1SeededFilter
                                                         +hltEgammaEleL1TrkIsoL1Seeded
                                                         +hltEle13WPTightGsfTrackIsoFromL1TracksL1SeededFilter
                                                         +HLTTrackingSequence
                                                         +hltEgammaEleGsfTrackIsoL1Seeded
                                                         +hltEle13WPTightGsfTrackIsoL1SeededFilter 
                                                         )
                                                         
