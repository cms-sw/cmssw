import FWCore.ParameterSet.Config as cms

# HLT ESProducers used to refit the HLT tracks, taken from the HLT menu to avoid going out of sync.
# The Run-3 labels are the interface (e.g. TTRHBuilder = 'hltESPTTRHBWithTrackAngle'),
# so that the consumers need no era-specific code.
from HLTrigger.Configuration.HLT_FULL_cff import fragment

# clones, so that the Phase-2 replacements below do not modify the objects of the HLT_FULL fragment
hltESPStripCPEfromTrackAngle = fragment.hltESPStripCPEfromTrackAngle.clone()
hltESPPixelCPEGeneric = fragment.hltESPPixelCPEGeneric.clone()
hltESPTTRHBWithTrackAngle = fragment.hltESPTTRHBWithTrackAngle.clone()

# ------------------------------------------------------------------------------
# Phase-2: same labels, content from the 75e33 menu
from Configuration.Eras.Modifier_phase2_common_cff import phase2_common
from HLTrigger.Configuration.HLT_75e33.eventsetup.hltESPPhase2StripCPE_cfi import hltESPPhase2StripCPE as _hltESPPhase2StripCPE
from HLTrigger.Configuration.HLT_75e33.eventsetup.hltESPPixelCPEGeneric_cfi import hltESPPixelCPEGeneric as _hltESPPixelCPEGenericPhase2
from HLTrigger.Configuration.HLT_75e33.eventsetup.hltESPTTRHBuilderWithTrackAngle_cfi import hltESPTTRHBuilderWithTrackAngle as _hltESPTTRHBuilderWithTrackAnglePhase2

# Outer Tracker CPE (data label 'Phase2StripCPEHLT') in place of the Phase-1 strip CPE
phase2_common.toReplaceWith(hltESPStripCPEfromTrackAngle, _hltESPPhase2StripCPE.clone())

# Inner Tracker pixel CPE (ComponentName 'hltESPPixelCPEGeneric', isPhase2 = True)
phase2_common.toReplaceWith(hltESPPixelCPEGeneric, _hltESPPixelCPEGenericPhase2.clone())

# 75e33 builder under the Run-3 ComponentName. There are no strip (matched) hits in Phase-2,
# so the strip CPE and the matcher are disabled rather than requiring extra ESProducers.
phase2_common.toReplaceWith(hltESPTTRHBWithTrackAngle,
    _hltESPTTRHBuilderWithTrackAnglePhase2.clone(ComponentName = 'hltESPTTRHBWithTrackAngle',
                                                 StripCPE = 'Fake',
                                                 Matcher = 'Fake'))
