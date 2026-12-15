# ==============================================================================
# Phase-2 Outer Tracker DQM Efficiency Client Configuration
#
# This configuration defines DQMGenericClient modules to calculate
# tracking and stub efficiencies for the Phase-2 Outer Tracker. It computes
# ratios for Nominal L1 tracks and Extended L1 tracks (prompt and displaced tracking particles),
# along with Barrel and Endcap stubs, reading from Efficiency/Ingredients and
# outputting to Efficiency folders.
#
# Author: Brandi Skipworth
# ==============================================================================

import FWCore.ParameterSet.Config as cms

# ============================================================================
# TRACK EFFICIENCY CLIENT
# ============================================================================
_topFolder = "TrackerPhase2OTL1TrackV"

phase2OTEffClient = cms.EDProducer(
    "DQMGenericClient",
    subDirs=cms.untracked.vstring(
        f"{_topFolder}/Nominal_L1TF",
        f"{_topFolder}/Extended_L1TF/PromptParticles",
        f"{_topFolder}/Extended_L1TF/DisplacedParticles",
    ),
    # Output: Efficiency/Name
    # Input:  Efficiency/Ingredients/Name
    efficiency=cms.vstring(
        # Nominal
        "Efficiency/EtaEfficiency        'Nominal L1 tracks #eta efficiency;tracking particle #eta;Efficiency'      Efficiency/Ingredients/match_tp_eta       Efficiency/Ingredients/tp_eta",
        "Efficiency/PtEfficiency         'Nominal L1 tracks p_{T} efficiency;p_{T} [GeV];Efficiency'                Efficiency/Ingredients/match_tp_pt        Efficiency/Ingredients/tp_pt",
        "Efficiency/PtEfficiencyZoom     'Nominal L1 tracks p_{T} efficiency (zoom);p_{T} [GeV];Efficiency'         Efficiency/Ingredients/match_tp_pt_zoom   Efficiency/Ingredients/tp_pt_zoom",
        "Efficiency/d0Efficiency         'Nominal L1 tracks d_{0} efficiency;d_{0} [cm];Efficiency'                 Efficiency/Ingredients/match_tp_d0        Efficiency/Ingredients/tp_d0",
        "Efficiency/LxyEfficiency        'Nominal L1 tracks L_{xy} efficiency;L_{xy} [cm];Efficiency'               Efficiency/Ingredients/match_tp_Lxy       Efficiency/Ingredients/tp_Lxy",
        "Efficiency/z0Efficiency         'Nominal L1 tracks z_{0} efficiency;z_{0} [cm];Efficiency'                 Efficiency/Ingredients/match_tp_z0        Efficiency/Ingredients/tp_z0",

        # Prompt particles
        "Efficiency/EtaEfficiency        'Prompt particles #eta efficiency;tracking particle #eta;Efficiency'       Efficiency/Ingredients/match_prompt_tp_eta       Efficiency/Ingredients/tp_eta_for_prompt",
        "Efficiency/PtEfficiency         'Prompt particles p_{T} efficiency;p_{T} [GeV];Efficiency'                 Efficiency/Ingredients/match_prompt_tp_pt        Efficiency/Ingredients/tp_pt_for_prompt",
        "Efficiency/PtEfficiencyZoom     'Prompt particles p_{T} efficiency (zoom);p_{T} [GeV];Efficiency'          Efficiency/Ingredients/match_prompt_tp_pt_zoom   Efficiency/Ingredients/tp_pt_zoom_for_prompt",
        "Efficiency/d0Efficiency         'Prompt particles d_{0} efficiency;d_{0} [cm];Efficiency'                  Efficiency/Ingredients/match_prompt_tp_d0        Efficiency/Ingredients/tp_d0_for_prompt",
        "Efficiency/LxyEfficiency        'Prompt particles L_{xy} efficiency;L_{xy} [cm];Efficiency'                Efficiency/Ingredients/match_prompt_tp_Lxy       Efficiency/Ingredients/tp_Lxy_for_prompt",
        "Efficiency/z0Efficiency         'Prompt particles z_{0} efficiency;z_{0} [cm];Efficiency'                  Efficiency/Ingredients/match_prompt_tp_z0        Efficiency/Ingredients/tp_z0_for_prompt",

        # Displaced particles
        "Efficiency/EtaEfficiency        'Displaced particles #eta efficiency;tracking particle #eta;Efficiency'    Efficiency/Ingredients/match_displaced_tp_eta       Efficiency/Ingredients/tp_eta_for_dis",
        "Efficiency/PtEfficiency         'Displaced particles p_{T} efficiency;p_{T} [GeV];Efficiency'              Efficiency/Ingredients/match_displaced_tp_pt        Efficiency/Ingredients/tp_pt_for_dis",
        "Efficiency/PtEfficiencyZoom     'Displaced particles p_{T} efficiency (zoom);p_{T} [GeV];Efficiency'       Efficiency/Ingredients/match_displaced_tp_pt_zoom   Efficiency/Ingredients/tp_pt_zoom_for_dis",
        "Efficiency/d0Efficiency         'Displaced particles d_{0} efficiency;d_{0} [cm];Efficiency'               Efficiency/Ingredients/match_displaced_tp_d0        Efficiency/Ingredients/tp_d0_for_dis",
        "Efficiency/LxyEfficiency        'Displaced particles L_{xy} efficiency;L_{xy} [cm];Efficiency'             Efficiency/Ingredients/match_displaced_tp_Lxy       Efficiency/Ingredients/tp_Lxy_for_dis",
        "Efficiency/z0Efficiency         'Displaced particles z_{0} efficiency;z_{0} [cm];Efficiency'               Efficiency/Ingredients/match_displaced_tp_z0        Efficiency/Ingredients/tp_z0_for_dis",
   ),
    resolution=cms.vstring(),
    efficiencyProfile=cms.untracked.vstring(),
    verbose=cms.untracked.uint32(0)
)

# ============================================================================
# STUB EFFICIENCY CLIENT
# ============================================================================
_topFolderStubs = "TrackerPhase2OTStubV"

phase2OTStubEffClient = cms.EDProducer(
    "DQMGenericClient",
    subDirs=cms.untracked.vstring(
        f"{_topFolderStubs}",
    ),
    # Path logic: Efficiency/Name vs Efficiency/Ingredients/Name
    efficiency=cms.vstring(
        "Efficiency/StubEfficiencyBarrel       'Stub Efficiency Barrel;tracking particle p_{T} [GeV];Efficiency'        Efficiency/Ingredients/gen_clusters_if_stub_barrel         Efficiency/Ingredients/gen_clusters_barrel",
        "Efficiency/StubEfficiencyZoomBarrel   'Stub Efficiency Zoom Barrel;tracking particle p_{T} [GeV];Efficiency'   Efficiency/Ingredients/gen_clusters_if_stub_zoom_barrel    Efficiency/Ingredients/gen_clusters_zoom_barrel",
        "Efficiency/StubEfficiencyEndcaps      'Stub Efficiency Endcaps;tracking particle p_{T} [GeV];Efficiency'       Efficiency/Ingredients/gen_clusters_if_stub_endcaps        Efficiency/Ingredients/gen_clusters_endcaps",
        "Efficiency/StubEfficiencyZoomEndcaps  'Stub Efficiency Zoom Endcaps;tracking particle p_{T} [GeV];Efficiency'  Efficiency/Ingredients/gen_clusters_if_stub_zoom_endcaps   Efficiency/Ingredients/gen_clusters_zoom_endcaps",
    ),
    resolution=cms.vstring(),
    efficiencyProfile=cms.untracked.vstring(),
    verbose=cms.untracked.uint32(0)
)

# Sequence
phase2OTEffClientSeq = cms.Sequence(
    phase2OTEffClient +
    phase2OTStubEffClient
)