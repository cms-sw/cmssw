"""
This config fragment is used to modify the RECO step to reconstruct the simulated taus (or electrons/muons) in the embedding samples.
The execution of a BeamSpotProducer is removed, as well as the vertex is put to the same as the measured one.
It is used in the combined simulation step (process name SIMembedding), which runs generation, detector simulation,
trigger simulation and reconstruction in one go. The LHE step must be carried out beforehand.
See TauAnalysis/MCEmbeddingTools/python/Simulation_GEN_cfi.py for the full cmsDriver command.
"""

import FWCore.ParameterSet.Config as cms

# replace the vertice producers with a custom producer that uses the measured vertex position
# The replacement is done in the following files:
# RecoTracker/IterativeTracking/python/InitialStep_cff.py
# RecoTracker/IterativeTracking/python/InitialStepPreSplitting_cff.py
# RecoVertex/Configuration/python/RecoVertex_cff.py
tau_embedding_correct_hlt_vertices = cms.EDProducer("EmbeddingHltPixelVerticesProducer")

# remove the beam spot producer from the RECO step, as we want to use the measured one in
# Configuration/StandardSequences/python/Reconstruction_cff.py
