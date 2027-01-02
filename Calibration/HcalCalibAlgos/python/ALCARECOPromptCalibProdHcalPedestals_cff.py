import FWCore.ParameterSet.Config as cms

#------------------------------------------------------------------
# Prompt calibration of the HCAL pedestals: per-channel pedestal
# profiles from the events selected by ALCARECOHcalCalPedestalRaw
#------------------------------------------------------------------

import HLTrigger.HLTfilters.hltHighLevel_cfi
ALCARECOHcalPedestalsFilter = HLTrigger.HLTfilters.hltHighLevel_cfi.hltHighLevel.clone(
    HLTPaths = ['pathALCARECOHcalCalPedestalRaw'],
    TriggerResultsTag = ("TriggerResults", "", "RECO"),
    throw = True # the selection must have been run in the previous step
)

import EventFilter.HcalRawToDigi.HcalRawToDigi_cfi
ALCARECOHcalPedestalsDigis = EventFilter.HcalRawToDigi.HcalRawToDigi_cfi.hcalDigis.clone(
    InputLabel = 'hltHcalCalibrationRaw'
)

# lists of the channels in the electronics map, run product used to book the histograms
ALCARECOHcalPedestalsDetIds = cms.EDProducer("HcalDetIdTableProducer")

from Calibration.HcalCalibAlgos.hcalPedestalCalibDQMAnalyzer_cfi import hcalPedestalCalibDQMAnalyzer
ALCARECOHcalPedestals = hcalPedestalCalibDQMAnalyzer.clone(
    HBDetIdList = ("ALCARECOHcalPedestalsDetIds", "HBDetIdList"),
    HEDetIdList = ("ALCARECOHcalPedestalsDetIds", "HEDetIdList"),
    HFDetIdList = ("ALCARECOHcalPedestalsDetIds", "HFDetIdList"),
    HODetIdList = ("ALCARECOHcalPedestalsDetIds", "HODetIdList"),
    tagQIE11 = "ALCARECOHcalPedestalsDigis",
    tagQIE10 = "ALCARECOHcalPedestalsDigis",
    tagHO = "ALCARECOHcalPedestalsDigis",
    dqmDir = 'AlCaReco/HcalPedestalsPCL'
)

from DQMServices.Components.MEtoEDMConverter_cfi import MEtoEDMConverter
MEtoEDMConvertHcalPedestals = MEtoEDMConverter.clone(
    MEPathToSave = ALCARECOHcalPedestals.dqmDir.value()
)

seqALCARECOPromptCalibProdHcalPedestals = cms.Sequence(ALCARECOHcalPedestalsFilter *
                                                       ALCARECOHcalPedestalsDigis *
                                                       ALCARECOHcalPedestalsDetIds *
                                                       ALCARECOHcalPedestals *
                                                       MEtoEDMConvertHcalPedestals)
