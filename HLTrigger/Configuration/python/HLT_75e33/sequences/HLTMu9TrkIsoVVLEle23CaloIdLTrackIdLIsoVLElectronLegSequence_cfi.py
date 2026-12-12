import FWCore.ParameterSet.Config as cms

from ..modules.hltEgammaCandidatesWrapperL1Seeded_cfi import *
from ..modules.hltEgammaCandidatesL1Seeded_cfi import *
from ..modules.hltEgammaClusterShapeL1Seeded_cfi import *
from ..modules.hltEgammaHGCALIDVarsL1Seeded_cfi import *
from ..modules.hltEgammaHoverEL1Seeded_cfi import *

from ..modules.hltEG23EtL1SeededFilter_cfi import *
from ..modules.hltEle23CaloIdLTrackIdLGsfOneOEMinusOneOPL1SeededFilter_cfi import *
from ..modules.hltEle23CaloIdLTrackIdLGsfDetaL1SeededFilter_cfi import *
from ..modules.hltEle23CaloIdLTrackIdLGsfDphiL1SeededFilter_cfi import *
from ..modules.hltSingleEG23CaloIdLClusterShapeL1SeededFilter_cfi import *
from ..modules.hltSingleEG23CaloIdLClusterShapeSigmavvL1SeededFilter_cfi import *
from ..modules.hltSingleEG23CaloIdLHgcalHEL1SeededFilter_cfi import *
from ..modules.hltSingleEG23CaloIdLHEL1SeededFilter_cfi import *
from ..modules.hltSingleEle23CaloIdLPixelMatchL1SeededFilter_cfi import *
from ..modules.hltSingleEle23CaloIdLPMS2L1SeededFilter_cfi import *

from ..modules.hltEle23WPTightGsfTrackIsoFromL1TracksL1SeededFilter_cfi import *
from ..modules.hltEgammaEleL1TrkIsoL1Seeded_cfi import *
from ..modules.hltEgammaEleGsfTrackIsoL1Seeded_cfi import *
from ..modules.hltEle23WPTightGsfTrackIsoL1SeededFilter_cfi import *
from ..sequences.HLTGsfElectronL1SeededSequence_cfi import *

from ..sequences.HLTTrackingSequence_cfi import *
from ..sequences.HLTDoFullUnpackingEgammaEcalL1SeededSequence_cfi import *
from ..sequences.HLTEGammaDoLocalHcalSequence_cfi import *
from ..sequences.HLTElePixelMatchL1SeededSequence_cfi import *
from ..sequences.HLTHgcalTiclPFClusteringForEgammaL1SeededSequence_cfi import *
from ..sequences.HLTPFClusteringForEgammaL1SeededSequence_cfi import *

HLTMu9TrkIsoVVLEle23CaloIdLTrackIdLIsoVLElectronLegSequence = cms.Sequence(
                                                         HLTDoFullUnpackingEgammaEcalL1SeededSequence
                                                         +HLTPFClusteringForEgammaL1SeededSequence
                                                         +HLTHgcalTiclPFClusteringForEgammaL1SeededSequence
                                                         +hltEgammaCandidatesL1Seeded
                                                         +hltEgammaCandidatesWrapperL1Seeded
                                                         +hltEG23EtL1SeededFilter
                                                         +hltEgammaClusterShapeL1Seeded
                                                         +hltSingleEG23CaloIdLClusterShapeL1SeededFilter
                                                         +hltEgammaHGCALIDVarsL1Seeded
                                                         +hltSingleEG23CaloIdLClusterShapeSigmavvL1SeededFilter
                                                         +hltSingleEG23CaloIdLHgcalHEL1SeededFilter
                                                         +HLTEGammaDoLocalHcalSequence
                                                         +hltEgammaHoverEL1Seeded
                                                         +hltSingleEG23CaloIdLHEL1SeededFilter
                                                         +HLTElePixelMatchL1SeededSequence
                                                         +hltSingleEle23CaloIdLPixelMatchL1SeededFilter
                                                         +hltSingleEle23CaloIdLPMS2L1SeededFilter
                                                         +HLTGsfElectronL1SeededSequence
                                                         +hltEle23CaloIdLTrackIdLGsfOneOEMinusOneOPL1SeededFilter
                                                         +hltEle23CaloIdLTrackIdLGsfDetaL1SeededFilter
                                                         +hltEle23CaloIdLTrackIdLGsfDphiL1SeededFilter
                                                         +hltEgammaEleL1TrkIsoL1Seeded
                                                         +hltEle23WPTightGsfTrackIsoFromL1TracksL1SeededFilter
                                                         +HLTTrackingSequence
                                                         +hltEgammaEleGsfTrackIsoL1Seeded
                                                         +hltEle23WPTightGsfTrackIsoL1SeededFilter 
                                                         )
