import FWCore.ParameterSet.Config as cms

TTStubAssociatorFromPixelDigis = cms.EDProducer("TTStubAssociator_Phase2TrackerDigi_",
    TTStubs = cms.VInputTag("TTStubsFromPhase2TrackerDigis:StubAccepted",
                            "TTStubsFromPhase2TrackerDigis:StubRejected"),
    TTClusterTruth = cms.VInputTag("TTClusterAssociatorFromPixelDigis:ClusterAccepted",
                                   "TTClusterAssociatorFromPixelDigis:ClusterRejected"),
    # NOTE: the two vectors of input tags must be of the same size and in the correct order
    # as the producer would run on a specific pair and return a big error message
    # if the vectors are uncorrectly dimensioned
    # so "StubAccepted" needs the "ClusterAccepted" MC truth,
    # and "StubRejected" the "ClusterRejected" MC truth.
)

