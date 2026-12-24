import FWCore.ParameterSet.Config as cms

# Phase 2: use the CKF fit instead of the mkFit final fit where mkFit builds the track candidates
trackingCKFFit = cms.Modifier()
