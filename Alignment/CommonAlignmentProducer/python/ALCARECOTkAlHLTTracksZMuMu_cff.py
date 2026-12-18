import FWCore.ParameterSet.Config as cms

import HLTrigger.HLTfilters.hltHighLevel_cfi
# AlCaReco for track based alignment using ZMuMu events
ALCARECOTkAlHLTTracksZMuMuHLT = HLTrigger.HLTfilters.hltHighLevel_cfi.hltHighLevel.clone(
    andOr = True, ## choose logical OR between Triggerbits
    # eventSetupPathsKey = 'TkAlZMuMu',
    HLTPaths = ['HLT_*Mu*'],
    throw = False # tolerate triggers stated above, but not available
    )

# DCS partitions
# "EBp","EBm","EEp","EEm","HBHEa","HBHEb","HBHEc","HF","HO","RPC"
# "DT0","DTp","DTm","CSCp","CSCm","CASTOR","TIBTID","TOB","TECp","TECm"
# "BPIX","FPIX","ESp","ESm"
import DPGAnalysis.Skims.skim_detstatus_cfi
ALCARECOTkAlHLTTracksZMuMuDCSFilter = DPGAnalysis.Skims.skim_detstatus_cfi.dcsstatus.clone(
    DetectorType = cms.vstring('TIBTID','TOB','TECp','TECm','BPIX','FPIX',
                               'DT0','DTp','DTm','CSCp','CSCm'),
    ApplyFilter  = cms.bool(True),
    AndOr        = cms.bool(True),
    DebugOn      = cms.untracked.bool(False)
)

import Alignment.CommonAlignmentProducer.TkAlMuonSelectors_cfi
ALCARECOTkAlHLTTracksZMuMuGoodMuons = Alignment.CommonAlignmentProducer.TkAlMuonSelectors_cfi.TkAlGoodIdMuonSelector.clone(
    #    src =  cms.InputTag("hltPFMuonMerging") # TODO type cast to muon ???
)

from Configuration.Eras.Modifier_phase2_common_cff import phase2_common
phase2_common.toModify(ALCARECOTkAlHLTTracksZMuMuGoodMuons,
                       throwOnMissing = False,
                       src = "hltPhase2L3Muons")

ALCARECOTkAlHLTTracksZMuMuRelCombIsoMuons = Alignment.CommonAlignmentProducer.TkAlMuonSelectors_cfi.TkAlRelCombIsoMuonSelector.clone(
    src = 'ALCARECOTkAlHLTTracksZMuMuGoodMuons'
)

import Alignment.CommonAlignmentProducer.AlignmentTrackSelector_cfi
ALCARECOTkAlHLTTracksZMuMu = Alignment.CommonAlignmentProducer.AlignmentTrackSelector_cfi.AlignmentTrackSelector.clone()
ALCARECOTkAlHLTTracksZMuMu.src = cms.InputTag("hltMergedTracks") 
ALCARECOTkAlHLTTracksZMuMu.filter = True ##do not store empty events

## modify input tracks for HLT Aligmment PCL during Heavy Ions
from Configuration.Eras.Modifier_pp_on_PbPb_run3_cff import pp_on_PbPb_run3
pp_on_PbPb_run3.toModify(ALCARECOTkAlHLTTracksZMuMu,
                         src = "hltMergedTracksPPOnAA")

ALCARECOTkAlHLTTracksZMuMu.applyBasicCuts = True
ALCARECOTkAlHLTTracksZMuMu.ptMin = 15.0 ##GeV
ALCARECOTkAlHLTTracksZMuMu.etaMin = -3.5
ALCARECOTkAlHLTTracksZMuMu.etaMax = 3.5
ALCARECOTkAlHLTTracksZMuMu.nHitMin = 0

## modify input tracks and acceptance for the Phase-2 HLT (hltGeneralTracks, |eta| < 4),
## after the common cuts above, which would otherwise override the acceptance
phase2_common.toModify(ALCARECOTkAlHLTTracksZMuMu,
                       src = "hltGeneralTracks",
                       etaMin = -4.0,
                       etaMax = 4.0)

ALCARECOTkAlHLTTracksZMuMu.GlobalSelector.muonSource = 'ALCARECOTkAlHLTTracksZMuMuRelCombIsoMuons'
# Isolation is shifted to the muon preselection, and then applied intrinsically if applyGlobalMuonFilter = True
ALCARECOTkAlHLTTracksZMuMu.GlobalSelector.applyIsolationtest = False
ALCARECOTkAlHLTTracksZMuMu.GlobalSelector.applyGlobalMuonFilter = True

ALCARECOTkAlHLTTracksZMuMu.TwoBodyDecaySelector.applyMassrangeFilter = True
ALCARECOTkAlHLTTracksZMuMu.TwoBodyDecaySelector.minXMass = 65.0 ##GeV
ALCARECOTkAlHLTTracksZMuMu.TwoBodyDecaySelector.maxXMass = 115.0 ##GeV
ALCARECOTkAlHLTTracksZMuMu.TwoBodyDecaySelector.daughterMass = 0.105 ##GeV (Muons)
ALCARECOTkAlHLTTracksZMuMu.TwoBodyDecaySelector.applyChargeFilter = True
ALCARECOTkAlHLTTracksZMuMu.TwoBodyDecaySelector.charge = 0
ALCARECOTkAlHLTTracksZMuMu.TwoBodyDecaySelector.applyAcoplanarityFilter = False
ALCARECOTkAlHLTTracksZMuMu.TwoBodyDecaySelector.numberOfCandidates = 1

##################################################################
# Tracks from the selected vertex
#################################################################
import Alignment.CommonAlignmentProducer.AlignmentTracksFromVertexSelector_cfi as _TracksFromPixelVertex
ALCARECOTkAlHLTPixelZMuMuVertexTracks = _TracksFromPixelVertex.AlignmentTracksFromVertexSelector.clone(
    src = 'hltPixelTracks',
    vertices = 'hltPixelVertices',
    leptonTracks = 'ALCARECOTkAlHLTTracksZMuMu',
    useClosestVertexToDilepton = True,
)

pp_on_PbPb_run3.toModify(ALCARECOTkAlHLTPixelZMuMuVertexTracks,
                         src = 'hltPixelTracksPPOnAA',
                         vertices = 'hltPixelVerticesPPOnAA')

phase2_common.toModify(ALCARECOTkAlHLTPixelZMuMuVertexTracks,
                       src = 'hltPhase2PixelTracks',
                       vertices = 'hltPhase2PixelVertices')


seqALCARECOTkAlHLTTracksZMuMu = cms.Sequence(ALCARECOTkAlHLTTracksZMuMuHLT+
                                             ALCARECOTkAlHLTTracksZMuMuDCSFilter+
                                             ALCARECOTkAlHLTTracksZMuMuGoodMuons+
                                             ALCARECOTkAlHLTTracksZMuMuRelCombIsoMuons+
                                             ALCARECOTkAlHLTTracksZMuMu+
                                             ALCARECOTkAlHLTPixelZMuMuVertexTracks)

## Phase-2: no DCSRecord / scalersRawToDigi in the event, and the Run-1/2/3
## tracker partitions (TIB/TID/TOB/TEC, BPIX/FPIX) do not exist, so the DCS
## filter has nothing to look at. Drop it from the sequence.
_seqALCARECOTkAlHLTTracksZMuMuPhase2 = seqALCARECOTkAlHLTTracksZMuMu.copyAndExclude([ALCARECOTkAlHLTTracksZMuMuDCSFilter])

phase2_common.toReplaceWith(seqALCARECOTkAlHLTTracksZMuMu, _seqALCARECOTkAlHLTTracksZMuMuPhase2)
