# Remake TTClusters & TTStubs & their association to MC truth
# and prepend them to L1 tracking cms.Schedule.

import FWCore.ParameterSet.Config as cms

# configures track finding s/w to behave a little as track finding f/w
def remakeClusStubs(process):
  # As remaking them, drop clusters & stubs from input dataset to avoid confusion.
  process.source.inputCommands.append('drop  *_*TTCluster*_*_*')
  process.source.inputCommands.append('drop  *_*TTStub*_*_*')

  # Get cfg to remake clusters, stubs & association.
  process.load('L1Trigger.TrackTrigger.TrackTrigger_cff')
  process.load('SimTracker.TrackTriggerAssociation.TrackTriggerAssociator_cff')
  process.TTClusterAssociatorFromPixelDigis.digiSimLinks = cms.InputTag("simSiPixelDigis","Tracker")

  process.TTClusterStub = cms.Path(process.TrackTriggerClustersStubs)
  process.TTClusterStubTruth = cms.Path(process.TrackTriggerAssociatorClustersStubs)

  # To save CPU only do association for TTClusters that are part of a TTStub.
  process.TTClusterAssociatorFromPixelDigis.TTClusters = cms.VInputTag(
    "TTStubsFromPhase2TrackerDigis:ClusterAccepted",
    "TTStubsFromPhase2TrackerDigis:ClusterRejected"
  )

  # Prepend L1 tracking schedule by paths to remake clusters, stubs & association
  process.schedule = cms.Schedule(process.TTClusterStub,process.TTClusterStubTruth, *process.schedule)
