import FWCore.ParameterSet.Config as cms

#------------------------------------------------------------------
# AlCaReco selecting the RAW data of the HCAL pedestal events taken
# in the orbit gap (TestEnablesEcalHcal), input to the pedestal PCL
#------------------------------------------------------------------

# the HCAL raw data are not there in the events triggered only by HLT_EcalCalibration
import HLTrigger.HLTfilters.hltHighLevel_cfi
ALCARECOHcalCalPedestalRawHLT = HLTrigger.HLTfilters.hltHighLevel_cfi.hltHighLevel.clone(
    HLTPaths = ['HLT_HcalCalibration_v*'],
    throw = False # tolerate triggers stated above, but not available
)

import EventFilter.HcalRawToDigi.HcalRawToDigi_cfi
ALCARECOHcalCalPedestalRawDigis = EventFilter.HcalRawToDigi.HcalRawToDigi_cfi.hcalDigis.clone(
    InputLabel = 'hltHcalCalibrationRaw'
)

# keep only pedestal events: the same stream has also the laser, LED and HF raddam ones
from Calibration.HcalAlCaRecoProducers.hcalUMNioEventTypeFilter_cfi import hcalUMNioEventTypeFilter
ALCARECOHcalCalPedestalRawEventType = hcalUMNioEventTypeFilter.clone(
    src = 'ALCARECOHcalCalPedestalRawDigis',
    eventTypes = [1]
)

seqALCARECOHcalCalPedestalRaw = cms.Sequence(ALCARECOHcalCalPedestalRawHLT *
                                             ALCARECOHcalCalPedestalRawDigis *
                                             ALCARECOHcalCalPedestalRawEventType)
