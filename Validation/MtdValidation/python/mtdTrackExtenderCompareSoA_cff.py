import FWCore.ParameterSet.Config as cms

# Host/device validation of TrackExtenderWithMTDPortable (alpakaValidationMTD): the module is run again on the
# serial CPU backend and the two results are compared track by track
from HeterogeneousCore.AlpakaCore.functions import makeSerialClone
from RecoMTD.TrackExtender.trackExtenderWithMTDSoA_cfi import trackExtenderWithMTDSoA
from Validation.MtdValidation.mtdTrackExtenderCompareSoA_cfi import mtdTrackExtenderCompareSoA

trackExtenderWithMTDSoASerialSync = makeSerialClone(trackExtenderWithMTDSoA)

mtdTrackExtenderCompareSoATask = cms.Task(trackExtenderWithMTDSoASerialSync)
mtdTrackExtenderCompareSoASequence = cms.Sequence(mtdTrackExtenderCompareSoA, mtdTrackExtenderCompareSoATask)
