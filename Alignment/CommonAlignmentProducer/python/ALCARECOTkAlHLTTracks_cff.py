# AlCaReco for track based alignment using HLT tracks
import FWCore.ParameterSet.Config as cms

import HLTrigger.HLTfilters.hltHighLevel_cfi

ALCARECOTkAlHLTTracksHLT = HLTrigger.HLTfilters.hltHighLevel_cfi.hltHighLevel.clone(
    andOr = True, ## choose logical OR between Triggerbits
    # eventSetupPathsKey = 'TkAlMinBias',
    HLTPaths = ['HLT_*'],
    throw = False # tolerate triggers stated above, but not available
    )

# DCS partitions
# "EBp","EBm","EEp","EEm","HBHEa","HBHEb","HBHEc","HF","HO","RPC"
# "DT0","DTp","DTm","CSCp","CSCm","CASTOR","TIBTID","TOB","TECp","TECm"
# "BPIX","FPIX","ESp","ESm"
import DPGAnalysis.Skims.skim_detstatus_cfi
ALCARECOTkAlHLTTracksDCSFilter = DPGAnalysis.Skims.skim_detstatus_cfi.dcsstatus.clone(
    DetectorType = cms.vstring('TIBTID','TOB','TECp','TECm','BPIX','FPIX'),
    ApplyFilter  = cms.bool(True),
    AndOr        = cms.bool(True),
    DebugOn      = cms.untracked.bool(False)
)

import Alignment.CommonAlignmentProducer.AlignmentTrackSelector_cfi
ALCARECOTkAlHLTTracks = Alignment.CommonAlignmentProducer.AlignmentTrackSelector_cfi.AlignmentTrackSelector.clone()
ALCARECOTkAlHLTTracks.src = cms.InputTag("hltMergedTracks") # run on hltMergedTracks instead of generalTracks
ALCARECOTkAlHLTTracks.filter = True ##do not store empty events	

## modify input tracks for HLT Aligmment PCL during Heavy Ions
from Configuration.Eras.Modifier_pp_on_PbPb_run3_cff import pp_on_PbPb_run3
pp_on_PbPb_run3.toModify(ALCARECOTkAlHLTTracks,
                         src = "hltMergedTracksPPOnAA")

ALCARECOTkAlHLTTracks.applyBasicCuts = True
ALCARECOTkAlHLTTracks.ptMin = 0.65 ##GeV
ALCARECOTkAlHLTTracks.pMin = 1.5 ##GeV

ALCARECOTkAlHLTTracks.etaMin = -3.5
ALCARECOTkAlHLTTracks.etaMax = 3.5
ALCARECOTkAlHLTTracks.nHitMin = 7 ## at least 7 hits required

## modify input tracks and acceptance for the Phase-2 HLT (hltGeneralTracks, |eta| < 4),
## after the common cuts above, which would otherwise override the acceptance
from Configuration.Eras.Modifier_phase2_common_cff import phase2_common
phase2_common.toModify(ALCARECOTkAlHLTTracks,
                       src = "hltGeneralTracks",
                       etaMin = -4.0,
                       etaMax = 4.0)

ALCARECOTkAlHLTTracks.GlobalSelector.applyIsolationtest = False
ALCARECOTkAlHLTTracks.GlobalSelector.applyGlobalMuonFilter = False
ALCARECOTkAlHLTTracks.TwoBodyDecaySelector.applyMassrangeFilter = False
ALCARECOTkAlHLTTracks.TwoBodyDecaySelector.applyChargeFilter = False
ALCARECOTkAlHLTTracks.TwoBodyDecaySelector.applyAcoplanarityFilter = False

seqALCARECOTkAlHLTTracks = cms.Sequence(ALCARECOTkAlHLTTracksHLT+ALCARECOTkAlHLTTracksDCSFilter+ALCARECOTkAlHLTTracks)

## Phase-2: no DCSRecord / scalersRawToDigi in the event, and the Run-1/2/3
## tracker partitions (TIB/TID/TOB/TEC, BPIX/FPIX) do not exist, so the DCS
## filter has nothing to look at. Drop it from the sequence.
_seqALCARECOTkAlHLTTracksPhase2 = seqALCARECOTkAlHLTTracks.copyAndExclude([ALCARECOTkAlHLTTracksDCSFilter])
phase2_common.toReplaceWith(seqALCARECOTkAlHLTTracks, _seqALCARECOTkAlHLTTracksPhase2)
