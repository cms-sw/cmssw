import FWCore.ParameterSet.Config as cms

from CalibTracker.SiPixelLorentzAngle.siPixelLorentzAngle_cfi import siPixelLorentzAngle as _siPixelLorentzAngle
SiPixelLorentzAngle = _siPixelLorentzAngle.clone()

# names of the pixel digi-sim links, used only with simData = True
from Configuration.Eras.Modifier_phase2_tracker_cff import phase2_tracker
phase2_tracker.toModify(SiPixelLorentzAngle,
                        associator = dict(usePhase2Tracker = True,
                                          pixelSimLinkSrc = ("simSiPixelDigis", "Pixel")))

from Configuration.ProcessModifiers.premix_stage2_cff import premix_stage2
premix_stage2.toModify(SiPixelLorentzAngle,
                       associator = dict(pixelSimLinkSrc = "mixData:PixelDigiSimLink"))
