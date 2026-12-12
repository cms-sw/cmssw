import FWCore.ParameterSet.Config as cms

# High-granularity alignables of the HLT-based pixel alignment PCL in Phase-2
# (Inner Tracker ladders and panels). The Mille (ALCARECO) and the Pede
# (harvesting) producers must use the same selection, so it is defined once here.
alignParamsHLTHGPhase2 = ["TrackerP2PXBLadder,111111",
                          "TrackerP2PXECPanel,111111"]

def setPhase2AlignParamsHLTHG(producer):
    """Use the Phase-2 HG selection for an AlignmentProducer when the phase2_common modifier is active"""
    from Configuration.Eras.Modifier_phase2_common_cff import phase2_common
    phase2_common.toModify(producer,
                           ParameterBuilder = dict(Selector = dict(alignParams = alignParamsHLTHGPhase2)))
