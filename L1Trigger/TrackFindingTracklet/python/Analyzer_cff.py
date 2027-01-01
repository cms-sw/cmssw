# EDAnalyzer to analyze hybrid track reconstruction emulation chain

import FWCore.ParameterSet.Config as cms

from L1Trigger.TrackFindingTracklet.Analyzer_cfi import TrackFindingTrackletAnalyzer_params
from L1Trigger.TrackFindingTracklet.Producer_cfi import TrackFindingTrackletProducer_params
from L1Trigger.TrackFindingTracklet.Setup_cfi import TrackFindingTracklet_params
from SimTracker.TrackTriggerAssociation.StubAssociator_cfi import StubAssociator_params

AnalyzerTQ = cms.EDAnalyzer( 'trklet::AnalyzerTQ', TrackFindingTrackletAnalyzer_params, TrackFindingTrackletProducer_params, StubAssociator_params )
AnalyzerAS = cms.EDAnalyzer( 'trklet::AnalyzerAS', TrackFindingTrackletAnalyzer_params, TrackFindingTrackletProducer_params, StubAssociator_params )

AnalyzerStream  = cms.EDAnalyzer( 'tt::AnalyzerStreamTrack',  TrackFindingTrackletAnalyzer_params, TrackFindingTrackletProducer_params, StubAssociator_params )
AnalyzerTTTrack = cms.EDAnalyzer( 'tt::AnalyzerTTTrack',      TrackFindingTrackletAnalyzer_params, TrackFindingTrackletProducer_params, StubAssociator_params )

AnalyzerTM = AnalyzerStream.clone( Process = "TM" )
AnalyzerDR = AnalyzerStream.clone( Process = "DR" )
AnalyzerKF = AnalyzerStream.clone( Process = "KF" )

AnalyzerTracklet = AnalyzerTTTrack.clone( InputTag = cms.InputTag( "l1tTTTracksFromTrackletEmulation", "Level1TTTracks"  ), Process = "Tracklet" )
AnalyzerTFP      = AnalyzerTTTrack.clone( InputTag = cms.InputTag( "ProducerTFP",                      "TTTrackAccepted" ), Process = "TFP"      )

AnalyzerSim = AnalyzerTTTrack.clone( InputTag = cms.InputTag( "ProducerSim", "TTTrackAccepted" ), Process = "Sim" )

NtupleMakerTQ = cms.EDAnalyzer( 'trklet::NtupleMakerTQ', TrackFindingTrackletAnalyzer_params, TrackFindingTrackletProducer_params, StubAssociator_params )

# Service module to collect and print EDAnalyzer performance summaries.

SummaryCollector = cms.Service("tt::SummaryCollector",
  order = cms.vstring("AnalyzerMC","AnalyzerDTC","AnalyzerTracklet","AnalyzerAS","AnalyzerTM","AnalyzerDR","AnalyzerKF","AnalyzerTQ","AnalyzerTFP","AnalyzerSim"))
