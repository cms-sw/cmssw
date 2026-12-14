import FWCore.ParameterSet.Config as cms

from ..sequences.HLTBeginSequence_cfi import *
from ..sequences.HLTDoLocalHcalSequence_cfi import *
from ..sequences.HLTPfRecHitUnseededSequence_cfi import *
from ..sequences.HLTPfClusteringHBHEHFSequence_cfi import *
from .DQM_TRKHeterogeneousValidation_cfi import hltBackend,hltStatusOnGPUFilter

# Runs the HCAL HBHE local reconstruction and PF clustering when a GPU is available;
# under alpakaValidationHLT the sequences also include the 'SerialSync' (CPU) chain,
# compared offline by hltPfHcalGPUComparisonTask (DQMOffline/Trigger/HeterogeneousMonitoring_cff)
DQM_HCALHeterogeneousValidation = cms.Path(
    HLTBeginSequence
    + hltBackend
    + hltStatusOnGPUFilter
    + HLTDoLocalHcalSequence
    + HLTPfRecHitUnseededSequence
    + HLTPfClusteringHBHEHFSequence
)
