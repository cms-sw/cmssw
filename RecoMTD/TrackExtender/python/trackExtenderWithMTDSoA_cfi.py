import FWCore.ParameterSet.Config as cms

from RecoMTD.TrackExtender.trackExtenderWithMTDBase_cfi import trackExtenderWithMTDBase as _trackExtenderWithMTDBase
from RecoMTD.TrackExtender.trackExtenderWithMTDPortable_cfi import trackExtenderWithMTDPortable as _trackExtenderWithMTDPortable

# MTD track extension with Alpaka, with the inputs and the MTDHitMatcher cuts of trackExtenderWithMTD
# (process modifier trackExtenderWithMTDPortable; trackExtenderWithMTD is then its converter)
trackExtenderWithMTDSoA = _trackExtenderWithMTDPortable.clone(
    tracksSrc = _trackExtenderWithMTDBase.tracksSrc,
    hitsSrc = _trackExtenderWithMTDBase.hitsSrc,
    MTDHitMatcher = dict(
        estimatorMaxChi2 = _trackExtenderWithMTDBase.MTDHitMatcher.estimatorMaxChi2,
        estimatorMaxNSigma = _trackExtenderWithMTDBase.MTDHitMatcher.estimatorMaxNSigma,
        btlChi2Cut = _trackExtenderWithMTDBase.MTDHitMatcher.btlChi2Cut,
        btlTimeChi2Cut = _trackExtenderWithMTDBase.MTDHitMatcher.btlTimeChi2Cut,
        etlChi2Cut = _trackExtenderWithMTDBase.MTDHitMatcher.etlChi2Cut,
        etlTimeChi2Cut = _trackExtenderWithMTDBase.MTDHitMatcher.etlTimeChi2Cut,
        bsTimeSpread = _trackExtenderWithMTDBase.MTDHitMatcher.bsTimeSpread
    )
)
