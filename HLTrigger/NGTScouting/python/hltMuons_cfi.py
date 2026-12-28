import FWCore.ParameterSet.Config as cms

# HLT L3 muons: one row per L3 muon candidate (hltPhase2L3MuonCandidates, the objects the HLT muon filters cut on), with the
# candidate (inner-track) kinematics, the muon-system information of the matching reco::Muon and the isolations of
# HLT_IsoMu24_FromL1TkMuon. Variable names as in the Run-3 scouting muon table (PhysicsTools/NanoAOD/python/run3scouting_cff.py).
# The isolation producers run in DST_PFScouting.
hltMuonTable = cms.EDProducer("HLTMuonTableProducer",
    src = cms.InputTag("hltPhase2L3MuonCandidates"),
    muons = cms.InputTag("hltPhase2L3Muons"),
    name = cms.string("hltMuon"),
    doc = cms.string("HLT L3 muons (L3 muon candidates; kinematics of the inner track)"),
    precision = cms.int32(10),
    storeTrackParameters = cms.bool(False),
    isoMaps = cms.VPSet(
        cms.PSet(name = cms.string("ecalIso"),
                 src = cms.InputTag("hltPhase2L3MuonsEcalIsodR0p3dRVeto0p000MuonSeeded"),
                 doc = cms.string("ECAL PF-cluster isolation, dR < 0.3 (GeV)")),
        cms.PSet(name = cms.string("hcalIso"),
                 src = cms.InputTag("hltPhase2L3MuonsHcalIsodR0p3dRVeto0p000"),
                 doc = cms.string("HCAL PF-cluster isolation, dR < 0.3 (GeV)")),
        cms.PSet(name = cms.string("hgcalIso"),
                 src = cms.InputTag("hltPhase2L3MuonsHgcalLCIsodR0p2dRVetoEM0p00dRVetoHad0p02minEEM0p00minEHad0p00MuonSeeded"),
                 doc = cms.string("HGCAL layer-cluster isolation, dR < 0.2 (GeV)")),
        cms.PSet(name = cms.string("hgcalIsoEM"),
                 src = cms.InputTag("hltPhase2L3MuonsHgcalLCIsodR0p2dRVetoEM0p00dRVetoHad0p02minEEM0p00minEHad0p00MuonSeeded", "em"),
                 doc = cms.string("HGCAL layer-cluster isolation, EM part (GeV)")),
        cms.PSet(name = cms.string("hgcalIsoHad"),
                 src = cms.InputTag("hltPhase2L3MuonsHgcalLCIsodR0p2dRVetoEM0p00dRVetoHad0p02minEEM0p00minEHad0p00MuonSeeded", "had"),
                 doc = cms.string("HGCAL layer-cluster isolation, hadronic part (GeV)")),
    ),
    valueMaps = cms.VPSet(
        cms.PSet(name = cms.string("trackIso"),
                 src = cms.InputTag("hltPhase2L3MuonsTrkIsoRegionalNewdR0p3dRVeto0p005dz0p25dr0p20ChisqInfPtMin0p0Cut0p07",
                                    "combinedRelativeIsoDeposits"),
                 doc = cms.string("relative track isolation, dR < 0.3")),
    ),
)
