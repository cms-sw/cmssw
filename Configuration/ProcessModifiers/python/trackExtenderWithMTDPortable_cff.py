import FWCore.ParameterSet.Config as cms

# Enables the Alpaka MTD track extension (TrackExtenderWithMTDPortable, without the track refit) in place of
# TrackExtenderWithMTD: reco::Tracks + MTD rechits -> device SoA -> legacy trackExtenderWithMTD products
trackExtenderWithMTDPortable = cms.Modifier()
