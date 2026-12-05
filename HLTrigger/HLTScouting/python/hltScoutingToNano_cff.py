import FWCore.ParameterSet.Config as cms

# The EDM scouting format back to the flat tables of HLT-NANO (NANO:@NGTScouting): same table
# names, same column names and types. To be run on a file written by customiseHLTScouting.

def _table(plugin, src, name):
    return cms.EDProducer(plugin, src = cms.InputTag(*src), name = cms.string(name),
                          doc = cms.string(name + " from the EDM scouting format"))

hltPrimaryVertexTable = _table("HLTScoutingVertexToNanoProducer", ("hltScoutingPrimaryVertices",), "hltPrimaryVertex")
hltSecondaryVertexTable = _table("HLTScoutingSecondaryVertexToNanoProducer", ("hltScoutingPrimaryVertices",), "hltSecondaryVertex")
hltPixelVertexTable = _table("HLTScoutingVertexToNanoProducer", ("hltScoutingPixelVertices",), "hltPixelVertex")
hltGsfTrackUnseededTable = _table("HLTScoutingGsfTrackToNanoProducer", ("hltScoutingGsfTracks",), "hltGsfTrackUnseeded")
hltPhotonTable = _table("HLTScoutingPhotonToNanoProducer", ("hltScoutingEgamma",), "hltPhoton")
hltElectronTable = _table("HLTScoutingElectronToNanoProducer", ("hltScoutingEgamma",), "hltElectron")
hltMuonTable = _table("HLTScoutingMuonToNanoProducer", ("hltScoutingMuons",), "hltMuon")
hltAK4PuppiJetTable = _table("HLTScoutingPFJetToNanoProducer", ("hltScoutingPFJets",), "hltAK4PuppiJet")
hltKshortTable = _table("HLTScoutingV0ToNanoProducer", ("hltScoutingKshort",), "hltKshort")
hltLambdaTable = _table("HLTScoutingV0ToNanoProducer", ("hltScoutingLambda",), "hltLambda")
hltPFPuppiMETTable = _table("HLTScoutingMETToNanoProducer", ("hltScoutingMET",), "hltPFPuppiMET")
hltPFPuppiMETTable.asHT = cms.bool(False)
hltPFPuppiHTTable = _table("HLTScoutingMETToNanoProducer", ("hltScoutingHT",), "hltPFPuppiHT")
hltPFPuppiHTTable.asHT = cms.bool(True)

# hltGeneralTrack and hltPFCandidate, rebuilt from the packed layout
hltTrackAndCandidateTables = cms.EDProducer("HLTScoutingPackedToNanoProducer",
    tracks = cms.InputTag("hltScoutingTracks"), candidates = cms.InputTag("hltScoutingTracks"),
    beamSpot = cms.InputTag("hltScoutingTracks"),
    trackName = cms.string("hltGeneralTrack"), candidateName = cms.string("hltPFCandidate"))

hltScoutingToNanoSequence = cms.Sequence(
    hltPrimaryVertexTable + hltSecondaryVertexTable + hltPixelVertexTable + hltTrackAndCandidateTables
    + hltGsfTrackUnseededTable + hltPhotonTable + hltElectronTable + hltMuonTable + hltAK4PuppiJetTable
    + hltKshortTable + hltLambdaTable + hltPFPuppiMETTable + hltPFPuppiHTTable)
