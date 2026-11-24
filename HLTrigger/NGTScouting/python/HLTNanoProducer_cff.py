import FWCore.ParameterSet.Config as cms

from PhysicsTools.JetMCAlgos.AK4GenJetFlavourInfos_cfi import *
from PhysicsTools.JetMCAlgos.HadronAndPartonSelector_cfi import *
from PhysicsTools.NanoAOD.common_cff import *
from PhysicsTools.NanoAOD.genparticles_cff import *
from PhysicsTools.NanoAOD.genVertex_cff import *
from PhysicsTools.NanoAOD.jetMC_cff import *
from PhysicsTools.NanoAOD.taus_cff import *
from PhysicsTools.PatAlgos.slimming.genParticles_cff import *
from PhysicsTools.PatAlgos.slimming.packedGenParticles_cfi import *
from PhysicsTools.PatAlgos.slimming.prunedGenParticles_cfi import *
from PhysicsTools.PatAlgos.slimming.slimmedGenJetsFlavourInfos_cfi import *
from PhysicsTools.PatAlgos.slimming.slimmedGenJets_cfi   import *
from RecoJets.Configuration.GenJetParticles_cff import *
from RecoJets.Configuration.RecoGenJets_cff import *
from HLTrigger.NGTScouting.hltVertices_cfi import *
from HLTrigger.NGTScouting.hltEGammaPacker_cfi import *
from HLTrigger.NGTScouting.hltPhotons_cfi import *
from HLTrigger.NGTScouting.hltElectrons_cfi import *
from HLTrigger.NGTScouting.hltMuons_cfi import *
from HLTrigger.NGTScouting.hltTracks_cfi import *
from HLTrigger.NGTScouting.hltV0s_cfi import *
from HLTrigger.NGTScouting.hltGsfTracks_cfi import *
from HLTrigger.NGTScouting.hltJets_cfi import *
from HLTrigger.NGTScouting.hltTaus_cfi import *
from HLTrigger.NGTScouting.hltTracksters_cfi import *
from HLTrigger.NGTScouting.hltTICLCandidates_cfi import *
from HLTrigger.NGTScouting.hltTICLSuperClusters_cfi import *
from HLTrigger.NGTScouting.hltLayerClusters_cfi import * 
from HLTrigger.NGTScouting.hltSums_cfi import *
from HLTrigger.NGTScouting.hltTriggerObjects_cff import *
from HLTrigger.NGTScouting.hltTriggerAcceptFilter_cfi import hltTriggerAcceptFilter,dstTriggerAcceptFilter

######################################
# Tables 
######################################

# Produce and store gen particles and gen jets
NanoGenTables = cms.Sequence(
    prunedGenParticlesWithStatusOne
    + prunedGenParticles
    + finalGenParticles
    + genParticleTable
    + genVertexTable
    + genParticlesForJetsNoNu
    + ak4GenJetsNoNu
    + selectedHadronsAndPartonsForGenJetsFlavourInfos
    + packedGenParticles
    + slimmedGenJets
    + ak4GenJetFlavourInfos
    + slimmedGenJetsFlavourInfos
    + genJetTable
    + genJetFlavourTable
    + tauGenJetsForNano
    + tauGenJetsSelectorAllHadronsForNano
    + genVisTaus
    + genVisTauTable
)

# Store hlt objects for NGT scouting
NanoHltTables = cms.Sequence(
    hltTriggerObjP4Table
    + hltVertexTable
    + hltPixelVertexTable
    + hltGeneralTrackTable
    + hltGeneralTrackExtTable
    + hltKshortTable
    + hltLambdaTable
    + hltGsfTracksL1SeededTable
    + hltGsfTracksUnseededTable
    + hltEgammaPacker
    + hltPhotonTable
    + hltElectronTable
    + hltPhase2L3MuonIdTracks
    + hltMuonTable
    + hltPFCandidateTable
    + hltPFCandidateExtTable
    + hltJetTable
    + hltTauTable
    + hltTauExtTable
    + METTable
    + HTTable
)

# Store HGCal lower-level objects
NanoHGCalTables = cms.Sequence(
    hltTrackstersTableSequence
    + hltTiclCandidateTable
    + hltTiclCandidateExtraTable
    + hltTiclSuperClustersTable
)

# Store PixelTracks objects
NanoPixelTables = cms.Sequence(
    pixelTrackAssoc
    + hltPixelTrackTable
    + hltPixelTrackExtTable
    + hltPixelTrackRecHitsTable
)

# The pixel-track SoA table is added only under phase2CAVectorHits.
from Configuration.ProcessModifiers.phase2CAVectorHits_cff import phase2CAVectorHits
from Configuration.ProcessModifiers.ngtScouting_cff import ngtScouting
_NanoPixelTablesCAVectorHits = cms.Sequence(
    pixelTrackAssoc
    + hltPixelTrackTable
    + hltPixelTrackExtTable
    + hltPixelTrackRecHitsTable
    + hltPixelTrackSoATable
)
(phase2CAVectorHits | ngtScouting).toReplaceWith(NanoPixelTables, _NanoPixelTablesCAVectorHits)

# Store variables and associators for validation purposes
NanoValTables = cms.Sequence(
    hltTiclAssociationsTableSequence
    + hltSimTracksterSequence
    + hltSimTiclCandidateTable
    + hltSimTiclCandidateExtraTable
    + hltLayerClustersTableSequence
    + hltTrackingParticleRecoTrackAssociationTable
    + hltRecoTrackTrackingParticleAssociationTable
    + generalTrackAssoc
    + hltGeneralTrackTPTable
    + hltGenV0Table
)

######################################
# Sequences for Nano flavours
######################################

# NGT Scouting Nano flavour (NANO:@NGTScouting)
dstNanoFlavour = cms.Sequence(
    NanoHltTables.copyAndExclude([hltGsfTracksL1SeededTable])
)

# NGT Scouting Nano flavour with MC/HGCal info (NANO:@NGTScoutingVal)
dstValidationNanoFlavour = cms.Sequence(
    NanoGenTables
    + dstTriggerAcceptFilter
    + NanoHltTables
    + NanoPixelTables
    + NanoHGCalTables
    + NanoValTables
)

# Phase-2 HLT Nano flavour (NANO:@Phase2HLT)
hltNanoFlavour = cms.Sequence(
    NanoHltTables
)

# Phase-2 HLT Nano flavour with MC/HGCal info (NANO:@Phase2HLTVal)
hltValidationNanoFlavour = cms.Sequence(
    NanoGenTables
    + NanoHltTables
    + NanoPixelTables
    + NanoHGCalTables
    + NanoValTables
)

# Phase-2 HLT Nano flavour for pixel tracking validation / optimization
hltPixelOnlyNanoFlavour = cms.Sequence(
    NanoGenTables
    + NanoPixelTables
)

from Configuration.ProcessModifiers.nano_l1_hlt_cff import nano_l1_hlt
nano_l1_hlt.toReplaceWith(dstValidationNanoFlavour, dstValidationNanoFlavour.copyAndExclude([dstTriggerAcceptFilter]))

######################################
# Customization
######################################

def hltNanoCustomize(process):

    # The trigger-object table reads the trigger summary of the "HLT" process by default,
    # which is right when NANO runs in a later step. When the HLT runs in this same process,
    # read the summary made here: the process may have another name (e.g. a re-HLT), and the
    # table producer throws if the summary of "HLT" is not there.
    if hasattr(process, "hltTriggerObjP4Table") and hasattr(process, "hltTriggerSummaryAOD"):
        process.hltTriggerObjP4Table.triggerEvent = cms.InputTag("hltTriggerSummaryAOD", "", "@currentProcess")

    if hasattr(process, "NANOAODSIMoutput"):
        # process.genJetTable.cut = "pt > 10"
        # process.genJetFlavourTable.deltaR = 0.3
        process.genParticleTable.externalVariables = cms.PSet() # remove iso as external variable from PhysicsTools/NanoAOD/python/genparticles_cff.py:37 (hopefully temporarily)
        process.genParticleTable.variables.vx = Var("vx", float, precision=10, doc="x coordinate of production vertex")
        process.genParticleTable.variables.vy = Var("vy", float, precision=10, doc="y coordinate of production vertex")
        process.genParticleTable.variables.vz = Var("vz", float, precision=16, doc="z coordinate of production vertex")
        process.NANOAODSIMoutput.outputCommands.append(
            "keep nanoaodFlatTable_*Table*_*_*"
        )
        process.NANOAODSIMoutput.SelectEvents = cms.untracked.PSet(
            SelectEvents = cms.vstring(
                [p for p in process.paths if p.startswith('HLT_') or p.startswith('MC_') or p.startswith('DST_')]
            )
        )

        # disable SelectEvents for nano_l1_hlt
        nano_l1_hlt.toModify(
            process.NANOAODSIMoutput,
            SelectEvents = cms.untracked.PSet()
        )

    return process
