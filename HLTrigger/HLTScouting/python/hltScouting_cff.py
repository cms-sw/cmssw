import copy
import FWCore.ParameterSet.Config as cms

# EDM scouting format (namespace hlt, DataFormats/HLTScouting), made from the same HLT
# collections as the HLT-NANO tables of NANO:@NGTScouting. It does not need the NANO step: the
# muon tracks, which HLT-NANO makes in its own sequence, are run here as well. The photons and
# electrons are made from the HLT e/gamma collections directly, without the e/gamma packer
# of HLT-NANO and its Run3Scouting objects, with the same inputs and cuts.
#  - Vertices, GSF tracks, photons, electrons, muons, jets, MET, HT and V0 candidates: one
#    class per table, one member per column, same precision. Every module reads the same
#    input as the corresponding table producer. The muons also get their charge and hit
#    pattern, the electrons the indices of their GSF tracks.
#  - General tracks and PF candidates: the packed layout, with the track-vertex links and
#    the covariance of a selection of tracks.

from HLTrigger.NGTScouting.hltVertices_cfi import hltVertexTable, hltPixelVertexTable
from HLTrigger.NGTScouting.hltJets_cfi import hltJetTable
from HLTrigger.NGTScouting.hltV0s_cfi import hltKshortTable, hltLambdaTable
# The muon tracks are not made by the HLT step. They are the module of HLT-NANO, with the
# same label: in a job that also has NANO:@NGTScouting it is the same module, and runs once.
from Validation.RecoMuon.track_selectors_cff import hltPhase2L3MuonIdTracks
# inputs and cuts of the e/gamma objects: those of the packer that the HLT-NANO tables read
from HLTrigger.NGTScouting.hltEGammaPacker_cfi import hltEgammaPacker as _egammaPacker

# the inputs and cuts are those of the table producers at the time this file is loaded: they
# are copied, so that changing a module here does not change the table, and vice versa
_pvTable, _pixTable, _jetTable = hltVertexTable.clone(), hltPixelVertexTable.clone(), hltJetTable.clone()
_kshortTable, _lambdaTable = hltKshortTable.clone(), hltLambdaTable.clone()
_packer = _egammaPacker.clone()

hltScoutingPrimaryVertices = cms.EDProducer("HLTScoutingVertexProducer",
    pvSrc = _pvTable.pvSrc, pfSrc = _pvTable.pfSrc, svSrc = _pvTable.svSrc,
    usePF = _pvTable.usePF, doSVs = _pvTable.doSVs,
    goodPvCut = _pvTable.goodPvCut, goodSvCut = _pvTable.goodSvCut,
    dlenMin = _pvTable.dlenMin, dlenSigMin = _pvTable.dlenSigMin)

hltScoutingPixelVertices = cms.EDProducer("HLTScoutingVertexProducer",
    pvSrc = _pixTable.pvSrc, pfSrc = _pixTable.pfSrc,
    svSrc = cms.InputTag("hltDeepInclusiveSecondaryVerticesPF"),
    usePF = _pixTable.usePF, doSVs = _pixTable.doSVs,
    goodPvCut = _pixTable.goodPvCut, goodSvCut = cms.string(""),
    dlenMin = cms.double(0), dlenSigMin = cms.double(3))

hltScoutingGsfTracks = cms.EDProducer("HLTScoutingGsfTrackProducer",
    src = cms.InputTag("hltEgammaGsfTracksUnseeded"))

hltScoutingEgamma = cms.EDProducer("HLTPhase2ScoutingEgammaProducer",
    candidates = _packer.EgammaCandidates, gsfTracks = _packer.EgammaGsfTracks,
    sigmaIEtaIEtaMap = _packer.SigmaIEtaIEtaMap, r9Map = _packer.r9Map, hOverEMap = _packer.HoverEMap,
    dEtaMap = _packer.DetaMap, dPhiMap = _packer.DphiMap, missingHitsMap = _packer.MissingHitsMap,
    oneOEMinusOneOPMap = _packer.OneOEMinusOneOPMap, ecalIsoMap = _packer.EcalPFClusterIsoMap,
    hcalIsoMap = _packer.HcalPFClusterIsoMap, trackIsoMap = _packer.EleGsfTrackIsoMap,
    ecalRecHitsEB = _packer.ecalRechitEB, ecalRecHitsEE = _packer.ecalRechitEE,
    ptCut = _packer.egammaPtCut, etaCut = _packer.egammaEtaCut, hOverECut = _packer.egammaHoverECut,
    sigmaIEtaIEtaCut = _packer.egammaSigmaIEtaIEtaCut, absEtaBinUpperEdges = _packer.absEtaBinUpperEdges)
# the electrons index the GSF tracks that hltScoutingGsfTracks stores
assert hltScoutingEgamma.gsfTracks == hltScoutingGsfTracks.src

hltScoutingMuons = cms.EDProducer("HLTPhase2ScoutingMuonProducer", src = cms.InputTag("hltPhase2L3MuonIdTracks"))

_taggers = ["DeepFlavour_prob_b", "DeepFlavour_prob_bb", "DeepFlavour_prob_c", "DeepFlavour_prob_uds",
            "DeepFlavour_prob_g", "DeepFlavour_prob_lepb", "ParT_prob_b", "ParT_prob_c", "ParT_prob_uds",
            "ParT_prob_g", "ParT_prob_taup", "ParT_prob_taum", "ParT_TauvsAll"]
hltScoutingPFJets = cms.EDProducer("HLTScoutingPFJetProducer",
    src = _jetTable.src,
    taggers = cms.VInputTag(*[getattr(_jetTable.externalVariables, t).src for t in _taggers]))

hltScoutingMET = cms.EDProducer("HLTScoutingMETProducer", src = cms.InputTag("hltPFPuppiMETTypeOne"))
hltScoutingHT = cms.EDProducer("HLTScoutingMETProducer", src = cms.InputTag("hltPFPuppiMHT"))

hltScoutingKshort = cms.EDProducer("HLTScoutingV0Producer",
    src = _kshortTable.src, beamSpot = _kshortTable.beamSpot, primaryVertices = _kshortTable.primaryVertices)
hltScoutingLambda = hltScoutingKshort.clone(src = _lambdaTable.src)

# general tracks with the PF candidate folded in, the other PF candidates, the beam spot
hltScoutingTracks = cms.EDProducer("HLTScoutingPackedProducer",
    tracks = cms.InputTag("hltGeneralTracks"), beamSpot = cms.InputTag("hltOnlineBeamSpot"),
    candidates = cms.InputTag("hltParticleFlowTmp"), maxDirectionDiff = cms.double(1e-3))

# for each general track, the primary vertex it belongs to and whether it is in its fit
hltScoutingTrackVertexLinks = cms.EDProducer("HLTScoutingTrackVertexLinkProducer",
    tracks = cms.InputTag("hltGeneralTracks"), vertices = cms.InputTag("hltOfflinePrimaryVertices"),
    minWeight = cms.double(0.5))

# Covariance in Cholesky form: 12-bit uncertainties, 12-bit diagonal of the factor, 16-bit
# off-diagonal elements, floor of the diagonal 0.001. offBits and floor are needed to unpack
# (hlt::unpackCovariance). They are not stored with the objects: they are in the provenance
# of the file, as parameters of these two modules (edmProvDump).
def _covariancePacking():
    return dict(sigmaBits = cms.int32(12), diagBits = cms.int32(12), offBits = cms.int32(16), floor = cms.double(1e-3))
# for the general tracks of the first primary vertices, above 10 GeV whatever their vertex
# (decays of long-lived particles to hadrons) and of the muon PF candidates, with the index
# of each of them
hltScoutingTrackCov = cms.EDProducer("HLTScoutingTrackCovarianceProducer",
    src = cms.InputTag("hltGeneralTracks"), select = cms.bool(True),
    vertices = cms.InputTag("hltOfflinePrimaryVertices"), firstVertices = cms.int32(5),
    highPtTracks = cms.double(10.),
    muonCandidates = cms.InputTag("hltParticleFlowTmp"), **_covariancePacking())
# for all the muons, in their order
hltScoutingMuonCov = cms.EDProducer("HLTScoutingTrackCovarianceProducer",
    src = copy.deepcopy(hltScoutingMuons.src), select = cms.bool(False), **_covariancePacking())

hltScoutingSequence = cms.Sequence(
    hltPhase2L3MuonIdTracks
    + hltScoutingPrimaryVertices + hltScoutingPixelVertices + hltScoutingGsfTracks + hltScoutingEgamma
    + hltScoutingMuons + hltScoutingPFJets + hltScoutingMET + hltScoutingHT
    + hltScoutingKshort + hltScoutingLambda
    + hltScoutingTracks + hltScoutingTrackVertexLinks + hltScoutingTrackCov + hltScoutingMuonCov)

def hltScoutingEventContent(processName):
    return ["drop *", "keep *_hltScouting*_*_" + processName, "keep edmTriggerResults_TriggerResults__" + processName]

def customiseHLTScouting(process, fileName = "hltScouting.root"):
    """Run the scouting producers after the HLT and write hltScouting.root.

    To be used with -s ...,HLT:NGTScouting, with or without NANO:@NGTScouting. The producers
    go on the end path of the output module, in front of it: end paths run after all the
    trigger paths, and add nothing to the trigger results."""
    process.load("HLTrigger.HLTScouting.hltScouting_cff")
    # same event selection as hltNanoCustomize applies to the NANO output
    select = cms.untracked.PSet(SelectEvents = cms.vstring(
        [p for p in process.paths if p.startswith(("HLT_", "MC_", "DST_"))]))
    # tier defaults of MINIAOD, except the split level: 99 gives one branch per data member
    process.HLTScoutingOutput = cms.OutputModule("PoolOutputModule",
        fileName = cms.untracked.string(fileName),
        SelectEvents = select,
        outputCommands = cms.untracked.vstring(*hltScoutingEventContent(process.name_())),
        compressionAlgorithm = cms.untracked.string("LZMA"),
        compressionLevel = cms.untracked.int32(4),
        eventAutoFlushCompressedSize = cms.untracked.int32(-900),
        splitLevel = cms.untracked.int32(99),
        dropMetaData = cms.untracked.string("ALL"),
        fastCloning = cms.untracked.bool(False),
        overrideInputFileSplitLevels = cms.untracked.bool(True))
    process.HLTScoutingOutput_step = cms.EndPath(process.hltScoutingSequence + process.HLTScoutingOutput)
    process.schedule.append(process.HLTScoutingOutput_step)
    return process
