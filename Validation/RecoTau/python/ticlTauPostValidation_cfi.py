import FWCore.ParameterSet.Config as cms
from DQMServices.Core.DQMEDHarvester import DQMEDHarvester

# Harvest the numerator and denominator histograms booked by TICLTauValidator
# Per-leg efficiencies use truth CaloParticle pT and eta
# Tau-level efficiencies use the selected truth tau as the denominator
# Fake-rate plots use reconstructed tau pT and eta

# Hadronic tau decay modes: 0/1/2 = 1 prong + 0/1/2 pi0; 10/11 = 3 prongs + 0/1 pi0.
dm_list = [0, 1, 2, 10, 11]
effs = []

# Harvested stage indices for the calorimeter, tracking, and combined chains.
# Which per-leg efficiency plots to produce
# Calo (charged hadrons and photons):
# sim trackster -> reco trackster -> TICL candidate -> PF -> jet -> tau
steps_to_keep = [0, 1, 2, 3, 4, 5]
# Tracking (charged hadrons):
# sim TICL candidate -> reco track -> PF -> jet -> tau
track_steps = [0, 1, 2, 3, 4]
# Combined (charged hadrons):
# require both chains at PF, jet, and the selected tau
combi_steps = [0, 1, 2]

# per-DM leg caps, matching what ticlTauValidator books
ch_cap = {0: 1, 1: 1, 2: 1, 10: 3, 11: 3}
pho_cap = {0: 0, 1: 2, 2: 4, 10: 0, 11: 2}
pi0_cap = {0: 0, 1: 1, 2: 2, 10: 0, 11: 1}

for dm in dm_list:
    for leg in range(ch_cap[dm]):
        for s in steps_to_keep:
            effs.append(
                f"eff_ch_dm{dm}_leg{leg}_step{s}_pt  "
                f"'DM {dm} ch leg{leg} step{s}: efficiency vs pT'  "
                f"ch_dm{dm}_leg{leg}_step{s}_num_pt  ch_dm{dm}_leg{leg}_step{s}_den_pt"
            )
            effs.append(
                f"eff_ch_dm{dm}_leg{leg}_step{s}_eta "
                f"'DM {dm} ch leg{leg} step{s}: efficiency vs eta' "
                f"ch_dm{dm}_leg{leg}_step{s}_num_eta ch_dm{dm}_leg{leg}_step{s}_den_eta"
            )
        # track chain (charged hadrons only)
        for s in track_steps:
            effs.append(
                f"eff_ch_dm{dm}_leg{leg}_trkstep{s}_pt  "
                f"'DM {dm} ch leg{leg} trkStep{s}: efficiency vs pT'  "
                f"ch_dm{dm}_leg{leg}_trkstep{s}_num_pt  ch_dm{dm}_leg{leg}_trkstep{s}_den_pt"
            )
            effs.append(
                f"eff_ch_dm{dm}_leg{leg}_trkstep{s}_eta "
                f"'DM {dm} ch leg{leg} trkStep{s}: efficiency vs eta' "
                f"ch_dm{dm}_leg{leg}_trkstep{s}_num_eta ch_dm{dm}_leg{leg}_trkstep{s}_den_eta"
            )
        # combi (AND) chain (charged hadrons only)
        for s in combi_steps:
            effs.append(
                f"eff_ch_dm{dm}_leg{leg}_combistep{s}_pt  "
                f"'DM {dm} ch leg{leg} combiStep{s}: efficiency vs pT'  "
                f"ch_dm{dm}_leg{leg}_combistep{s}_num_pt  ch_dm{dm}_leg{leg}_combistep{s}_den_pt"
            )
            effs.append(
                f"eff_ch_dm{dm}_leg{leg}_combistep{s}_eta "
                f"'DM {dm} ch leg{leg} combiStep{s}: efficiency vs eta' "
                f"ch_dm{dm}_leg{leg}_combistep{s}_num_eta ch_dm{dm}_leg{leg}_combistep{s}_den_eta"
            )
    for leg in range(pho_cap[dm]):
        for s in steps_to_keep:
            effs.append(
                f"eff_pho_dm{dm}_leg{leg}_step{s}_pt  "
                f"'DM {dm} pho leg{leg} step{s}: efficiency vs pT'  "
                f"pho_dm{dm}_leg{leg}_step{s}_num_pt  pho_dm{dm}_leg{leg}_step{s}_den_pt"
            )
            effs.append(
                f"eff_pho_dm{dm}_leg{leg}_step{s}_eta "
                f"'DM {dm} pho leg{leg} step{s}: efficiency vs eta' "
                f"pho_dm{dm}_leg{leg}_step{s}_num_eta pho_dm{dm}_leg{leg}_step{s}_den_eta"
            )

for dm in dm_list:
    cap_ch = ch_cap.get(dm, 0)
    for N in range(1, cap_ch + 1):
        effs.append(
            f"eff_tau_dm{dm}_ge{N}ch_pt  'DM {dm}: >= {N} charged @step5 vs pT'  tau_dm{dm}_ge{N}ch_num_pt  tau_dm{dm}_den_pt"
        )
        effs.append(
            f"eff_tau_dm{dm}_ge{N}ch_eta 'DM {dm}: >= {N} charged @step5 vs eta' tau_dm{dm}_ge{N}ch_num_eta tau_dm{dm}_den_eta"
        )
        # tau-level two-fold: track / calo / both / either
        for kind, tag in [("track", "track-matched"), ("calo", "calo-matched"),
                          ("both", "track AND calo"), ("either", "track OR calo")]:
            effs.append(
                f"eff_tau_dm{dm}_ge{N}ch_{kind}_pt  'DM {dm}: >= {N} charged {tag} vs pT'  "
                f"tau_dm{dm}_ge{N}ch_{kind}_num_pt  tau_dm{dm}_den_pt"
            )
            effs.append(
                f"eff_tau_dm{dm}_ge{N}ch_{kind}_eta 'DM {dm}: >= {N} charged {tag} vs eta' "
                f"tau_dm{dm}_ge{N}ch_{kind}_num_eta tau_dm{dm}_den_eta"
            )
        # signal / isolation region split (numerators named ..._num_signal / ..._num_iso)
        for kind in ["signal", "iso"]:
            effs.append(
                f"eff_tau_dm{dm}_ge{N}ch_{kind}_pt  'DM {dm}: >= {N} charged in {kind} vs pT'  "
                f"tau_dm{dm}_ge{N}ch_num_{kind}_pt  tau_dm{dm}_den_pt"
            )
            effs.append(
                f"eff_tau_dm{dm}_ge{N}ch_{kind}_eta 'DM {dm}: >= {N} charged in {kind} vs eta' "
                f"tau_dm{dm}_ge{N}ch_num_{kind}_eta tau_dm{dm}_den_eta"
            )
    cap_pi0 = pi0_cap.get(dm, 0)
    for N in range(1, cap_pi0 + 1):
        effs.append(
            f"eff_tau_dm{dm}_ge{N}pi0_pt  'DM {dm}: >= {N} truth pi0 equivalents @step5 vs pT'  tau_dm{dm}_ge{N}pi0_num_pt  tau_dm{dm}_den_pt"
        )
        effs.append(
            f"eff_tau_dm{dm}_ge{N}pi0_eta 'DM {dm}: >= {N} truth pi0 equivalents @step5 vs eta' tau_dm{dm}_ge{N}pi0_num_eta tau_dm{dm}_den_eta"
        )
        for kind in ["signal", "iso"]:
            effs.append(
                f"eff_tau_dm{dm}_ge{N}pi0_{kind}_pt  'DM {dm}: >= {N} pi0 in {kind} vs pT'  "
                f"tau_dm{dm}_ge{N}pi0_num_{kind}_pt  tau_dm{dm}_den_pt"
            )
            effs.append(
                f"eff_tau_dm{dm}_ge{N}pi0_{kind}_eta 'DM {dm}: >= {N} pi0 in {kind} vs eta' "
                f"tau_dm{dm}_ge{N}pi0_num_{kind}_eta tau_dm{dm}_den_eta"
            )
    if dm in (1, 2, 11):
        effs.append(
            f"eff_tau_dm{dm}_all_pt  'DM {dm}: ALL expected @step5 vs pT'  tau_dm{dm}_all_num_pt  tau_dm{dm}_den_pt"
        )
        effs.append(
            f"eff_tau_dm{dm}_all_eta 'DM {dm}: ALL expected @step5 vs eta' tau_dm{dm}_all_num_eta tau_dm{dm}_den_eta"
        )
    # Two-fold CP-level efficiencies (charged: trackOnly, caloOnly, trackAndCalo)
    for kind in ["trackOnly", "caloOnly", "trackAndCalo"]:
        effs.append(
            f"eff_cp_chHad_dm{dm}_{kind}_pt  "
            f"'DM {dm} charged CP {kind} vs pT'  "
            f"cp_chHad_dm{dm}_{kind}_pt  cp_chHad_dm{dm}_pt"
        )
        effs.append(
            f"eff_cp_chHad_dm{dm}_{kind}_eta "
            f"'DM {dm} charged CP {kind} vs eta' "
            f"cp_chHad_dm{dm}_{kind}_eta cp_chHad_dm{dm}_eta"
        )
    # Two-fold CP-level efficiencies (photon: caloOnly; only DMs with photons)
    if pho_cap[dm] > 0:
        effs.append(
            f"eff_cp_gamma_dm{dm}_caloOnly_pt  "
            f"'DM {dm} photon CP caloOnly vs pT'  "
            f"cp_gamma_dm{dm}_caloOnly_pt  cp_gamma_dm{dm}_pt"
        )
        effs.append(
            f"eff_cp_gamma_dm{dm}_caloOnly_eta "
            f"'DM {dm} photon CP caloOnly vs eta' "
            f"cp_gamma_dm{dm}_caloOnly_eta cp_gamma_dm{dm}_eta"
        )

# Fake rate efficiencies (num / den = fake rate)
fake_effs = []

# Inclusive fake rate
fake_effs.append(
    "fake_rate_pt  'Fake rate vs pT'  fake_num_pt  fake_den_pt"
)
fake_effs.append(
    "fake_rate_eta 'Fake rate vs eta' fake_num_eta fake_den_eta"
)

# Per reco DM fake rate (DMs 0,1,2,5,10,11)
fake_dm_list = [0, 1, 2, 5, 10, 11]
for dm in fake_dm_list:
    fake_effs.append(
        f"fake_rate_dm{dm}_pt  'DM {dm}: fake rate vs pT'  fake_dm{dm}_num_pt  fake_dm{dm}_den_pt"
    )
    fake_effs.append(
        f"fake_rate_dm{dm}_eta 'DM {dm}: fake rate vs eta' fake_dm{dm}_num_eta fake_dm{dm}_den_eta"
    )

# Calo-only and track-only fake rates (same structure, different prefix)
for assoc, tag in [("calo", "calo assoc"), ("track", "track assoc")]:
    prefix = f"fake_{assoc}"
    fake_effs.append(
        f"{prefix}_rate_pt  'Fake rate ({tag}) vs pT'  {prefix}_num_pt  {prefix}_den_pt"
    )
    fake_effs.append(
        f"{prefix}_rate_eta 'Fake rate ({tag}) vs eta' {prefix}_num_eta {prefix}_den_eta"
    )
    for dm in fake_dm_list:
        fake_effs.append(
            f"{prefix}_rate_dm{dm}_pt  'DM {dm}: fake rate ({tag}) vs pT'  {prefix}_dm{dm}_num_pt  {prefix}_dm{dm}_den_pt"
        )
        fake_effs.append(
            f"{prefix}_rate_dm{dm}_eta 'DM {dm}: fake rate ({tag}) vs eta' {prefix}_dm{dm}_num_eta {prefix}_dm{dm}_den_eta"
        )

# Final charged-isolation HLT path: combined, calo-only and track-only.
filtered_fake_sets = [
    ("fake_chargedIsoPath", "charged-isolation path"),
    ("fake_calo_chargedIsoPath", "calo assoc, charged-isolation path"),
    ("fake_track_chargedIsoPath", "track assoc, charged-isolation path"),
]
filtered_fake_effs = []
for prefix, tag in filtered_fake_sets:
    filtered_fake_effs.append(
        f"{prefix}_rate_pt  'Fake rate ({tag}) vs pT'  {prefix}_num_pt  {prefix}_den_pt"
    )
    filtered_fake_effs.append(
        f"{prefix}_rate_eta 'Fake rate ({tag}) vs eta' {prefix}_num_eta {prefix}_den_eta"
    )
    for dm in fake_dm_list:
        filtered_fake_effs.append(
            f"{prefix}_rate_dm{dm}_pt  'DM {dm}: fake rate ({tag}) vs pT'  "
            f"{prefix}_dm{dm}_num_pt  {prefix}_dm{dm}_den_pt"
        )
        filtered_fake_effs.append(
            f"{prefix}_rate_dm{dm}_eta 'DM {dm}: fake rate ({tag}) vs eta' "
            f"{prefix}_dm{dm}_num_eta {prefix}_dm{dm}_den_eta"
        )

# Signal-candidate multiplicity subdivisions for every inclusive/filtered
# association definition.  A tau with N candidates contributes to all >=n,
# n <= N, exactly matching the analyzer's nested histogram filling.
base_fake_sets = [
    ("fake", "combined"),
    ("fake_calo", "calo assoc"),
    ("fake_track", "track assoc"),
]
for prefix, tag in base_fake_sets + filtered_fake_sets:
    target = filtered_fake_effs if (prefix, tag) in filtered_fake_sets else fake_effs
    for particle, max_count in [("ch", 3), ("pi0", 2)]:
        for n in range(1, max_count + 1):
            stem = f"{prefix}_ge{n}{particle}_sig"
            target.append(
                f"{stem}_rate_pt  'Fake rate ({tag}, >= {n} {particle} in signal) vs pT'  "
                f"{stem}_num_pt  {stem}_den_pt"
            )
            target.append(
                f"{stem}_rate_eta 'Fake rate ({tag}, >= {n} {particle} in signal) vs eta' "
                f"{stem}_num_eta {stem}_den_eta"
            )
            for dm in fake_dm_list:
                dm_stem = f"{prefix}_dm{dm}_ge{n}{particle}_sig"
                target.append(
                    f"{dm_stem}_rate_pt  'DM {dm}: fake rate ({tag}, >= {n} {particle}) vs pT'  "
                    f"{dm_stem}_num_pt  {dm_stem}_den_pt"
                )
                target.append(
                    f"{dm_stem}_rate_eta 'DM {dm}: fake rate ({tag}, >= {n} {particle}) vs eta' "
                    f"{dm_stem}_num_eta {dm_stem}_den_eta"
                )

effs += fake_effs
hlt_effs = effs + filtered_fake_effs

recoTiclTauHarvester = DQMEDHarvester(
    "DQMGenericClient",
    verbose=cms.untracked.uint32(1),
    runOnEndLumi=cms.untracked.bool(False),
    runOnEndJob=cms.untracked.bool(True),
    makeGlobalEffienciesPlot=cms.untracked.bool(False),

    # matches recoTiclTauValidator.folder
    subDirs=cms.untracked.vstring("Tau/ticlTauValidator/*"),

    efficiency=cms.vstring(*effs),
    resolution=cms.vstring(),
    efficiencyProfile=cms.untracked.vstring(),
    resolutionProfile=cms.untracked.vstring(),
    profile=cms.untracked.vstring(),
    normalization=cms.untracked.vstring(),
    cumulativeDists=cms.untracked.vstring(),
    noFlowDists=cms.untracked.vstring(),
    resolutionLimitedFit=cms.untracked.bool(False),
    outputFileName=cms.untracked.string(""),
)

hltTiclTauHarvester = DQMEDHarvester(
    "DQMGenericClient",
    verbose=cms.untracked.uint32(5),
    runOnEndLumi=cms.untracked.bool(False),
    runOnEndJob=cms.untracked.bool(True),
    makeGlobalEffienciesPlot=cms.untracked.bool(False),
    subDirs=cms.untracked.vstring("HLT/Tau/ticlTauValidator/*"),
    efficiency=cms.vstring(*hlt_effs),
    resolution=cms.vstring(),
    efficiencyProfile=cms.untracked.vstring(),
    resolutionProfile=cms.untracked.vstring(),
    profile=cms.untracked.vstring(),
    normalization=cms.untracked.vstring(),
    cumulativeDists=cms.untracked.vstring(),
    noFlowDists=cms.untracked.vstring(),
    resolutionLimitedFit=cms.untracked.bool(False),
    outputFileName=cms.untracked.string(""),
)

# The default sequence harvests the HLT histograms.
# Schedule the RECO harvester in workflows that also run recoTiclTauValidator.
ticlTauHarvesting = cms.Sequence(
    hltTiclTauHarvester
)
