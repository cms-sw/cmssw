# TTCluster and TTStub production

TTClusters & TTStubs are clusters & stubs produced in the FE electronics for the purpose of L1 track finding. 

TTClusters are emulated by TTClusterBuilderNew.cc. It produces one EDProduct with the indicated instance label.
   * TTCluster (ClusterInclusive)
     
P.S. TTClusterBuilder.cc is old code that doesn't correspond to what the FE electronics does -- it should be deleted at some point.

TTStubs are emulated by TTStubBuilder.cc. This models truncation of stubs due to excess data rates in the FE electronics. 
It produces four EDProducts, with the following instance labels.
   * TTStubs (StubAccepted) + TTClusters (ClusterAccepted) -- stubs not truncated by FE & the subset of clusters associated to them.
   * TTStubs (StubRejected) + TTClusters (ClusterRejected) -- stubs truncated by FE & the subset of clusters associated to them.

The L1 tracking uses only the "Accepted" collections.
