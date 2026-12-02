import FWCore.ParameterSet.Config as cms

from RecoMTD.TrackExtender.PropagatorWithMaterialForMTD_cfi import *
from RecoMTD.TrackExtender.trackExtenderWithMTDBase_cfi import *

trackExtenderWithMTD = trackExtenderWithMTDBase.clone()

# MTD track extension with Alpaka: the converter of trackExtenderWithMTDSoA keeps the label and the products
from Configuration.ProcessModifiers.trackExtenderWithMTDPortable_cff import trackExtenderWithMTDPortable
from RecoMTD.TrackExtender.trackExtenderWithMTDFromSoAProducer_cfi import trackExtenderWithMTDFromSoAProducer as _trackExtenderWithMTDFromSoAProducer
trackExtenderWithMTDPortable.toReplaceWith(trackExtenderWithMTD, _trackExtenderWithMTDFromSoAProducer.clone(
    tracksSrc = trackExtenderWithMTD.tracksSrc,
    hitsSrc = trackExtenderWithMTD.hitsSrc,
    soaSrc = 'trackExtenderWithMTDSoA'
))
