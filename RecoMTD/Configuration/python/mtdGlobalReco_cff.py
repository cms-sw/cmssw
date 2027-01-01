import FWCore.ParameterSet.Config as cms

from RecoMTD.TrackExtender.trackExtenderWithMTD_cfi import *
from RecoMTD.TimingIDTools.mtdTrackQualityMVA_cfi import *

fastTimingGlobalRecoTask = cms.Task(trackExtenderWithMTD,mtdTrackQualityMVA)
fastTimingGlobalReco = cms.Sequence(fastTimingGlobalRecoTask)

# MTD track extension with Alpaka (no track refit): the SoA producer runs on the device; with the same modifier
# trackExtenderWithMTD is its converter (RecoMTD/TrackExtender/python/trackExtenderWithMTD_cfi.py)
from Configuration.ProcessModifiers.trackExtenderWithMTDPortable_cff import trackExtenderWithMTDPortable
from RecoMTD.TrackExtender.trackExtenderWithMTDSoA_cfi import trackExtenderWithMTDSoA
# its navigation tables (event setup; produced only when consumed)
from RecoMTD.TrackExtender.mtdNavigationESProducer_cfi import mtdNavigationESProducer
trackExtenderWithMTDPortable.toReplaceWith(fastTimingGlobalRecoTask,
                                           cms.Task(fastTimingGlobalRecoTask.copy(), trackExtenderWithMTDSoA))
