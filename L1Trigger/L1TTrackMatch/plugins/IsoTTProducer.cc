// Package:      L1Trigger/L1TTrackMatch
// Class:        IsoTTProducer
// Description:  Creates isolated track candidates from L1T tracker tracks alone: Isolated Track Trigger (IsoTT)
// Inputs:       edm::RefVector<std::vector<TTTrack<Ref_Phase2TrackerDigi_>>> - GTT-converted tracks
// Outputs:      l1t::IsoTTCollection (std::vector<l1t::IsoTTWord>): "IsolatedTracks" - one 64-bit word per isolated track
// Author:       Benjamin Radburn-Smith
// Created:      November 2026

// L1T include files
#include "DataFormats/L1TrackTrigger/interface/TTTrack.h"
#include "DataFormats/L1TrackTrigger/interface/TTTrack_TrackWord.h"
#include "DataFormats/L1TrackTrigger/interface/TTTypes.h"
#include "DataFormats/L1Trigger/interface/IsoTTWord.h"
#include "DataFormats/L1Trigger/interface/VertexWord.h"
#include "L1Trigger/L1TTrackMatch/plugins/L1TrackUnpacker.h"
#include "L1Trigger/L1TTrackMatch/interface/TkTripletEmuAlgo.h"  //For the localToGlobalPhi function

// CMSSW include files
#include "DataFormats/Common/interface/Handle.h"
#include "DataFormats/Common/interface/Ref.h"
#include "DataFormats/Common/interface/RefVector.h"
#include "DataFormats/Math/interface/deltaR.h"
#include "FWCore/Framework/interface/stream/EDProducer.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/EventSetup.h"
#include "FWCore/Framework/interface/Frameworkfwd.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/Utilities/interface/Exception.h"

// System include files
#include <vector>
#include <iomanip>

// hls include files
#include <ap_int.h>
#include <ap_fixed.h>

class IsoTTProducer : public edm::stream::EDProducer<> {
public:
  explicit IsoTTProducer(const edm::ParameterSet&);
  typedef TTTrack<Ref_Phase2TrackerDigi_> L1TTTrackType;
  typedef std::vector<L1TTTrackType> L1TTTrackCollectionType;
  typedef edm::RefVector<L1TTTrackCollectionType> L1TTTrackRefCollectionType;
  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);

private:
  void produce(edm::Event&, const edm::EventSetup&) override;
  void IsoTTProducerDebug(const l1t::IsoTTWord&) const;
  edm::EDGetTokenT<L1TTTrackRefCollectionType> l1TracksToken_;
  edm::EDGetTokenT<l1t::VertexWordCollection> l1PVertexToken_;
  const double minPt_;
  const double minIsoVetoPt_;
  const double maxEta_;
  const double minTQMVAScore_;
  const double minVtxAssoc_;
  const double deltaR_;
  const bool useDZCut_;
  const double dzCut_;
  const bool debug_;
  const std::vector<l1ttripletemu::global_phi_t> phiShifts_;
};

IsoTTProducer::IsoTTProducer(const edm::ParameterSet& iConfig)
    : l1TracksToken_(consumes<L1TTTrackRefCollectionType>(iConfig.getParameter<edm::InputTag>("L1TrackInputTag"))),
      l1PVertexToken_(consumes<l1t::VertexWordCollection>(iConfig.getParameter<edm::InputTag>("L1PVertexInputTag"))),
      minPt_(iConfig.getParameter<double>("minPt")),
      minIsoVetoPt_(iConfig.getParameter<double>("minIsoVetoPt")),
      maxEta_(iConfig.getParameter<double>("maxEta")),
      minTQMVAScore_(iConfig.getParameter<double>("minTQMVAScore")),
      minVtxAssoc_(iConfig.getParameter<double>("minVtxAssoc")),
      deltaR_(iConfig.getParameter<double>("deltaR")),
      useDZCut_(iConfig.getParameter<bool>("useDZCut")),
      dzCut_(iConfig.getParameter<double>("dzCut")),
      debug_(iConfig.getParameter<bool>("debug")),
      phiShifts_(l1ttripletemu::generatePhiSliceLUT(l1ttripletemu::kNSector)) {
  produces<l1t::IsoTTCollection>("IsolatedTracks");
  if (minIsoVetoPt_ > minPt_)
    throw cms::Exception("Configuration")
        << "IsoTTProducer: minIsoVetoPt (" << minIsoVetoPt_ << ") must be <= minPt (" << minPt_ << ")";
}

void IsoTTProducer::produce(edm::Event& iEvent, const edm::EventSetup& iSetup) {
  auto IsoTTContainer = std::make_unique<l1t::IsoTTCollection>();

  // Read tracks
  edm::Handle<L1TTTrackRefCollectionType> l1TracksHandle;
  iEvent.getByToken(l1TracksToken_, l1TracksHandle);
  if (!l1TracksHandle.isValid()) {
    edm::LogError("IsoTTProducer") << "Failed to get L1 tracks";
    iEvent.put(std::move(IsoTTContainer), "IsolatedTracks");
    return;
  }

  // Read primary vertices for manual dZ cut (and a vertex needs to exist for the vtxAssocEmulation to make sense)
  edm::Handle<l1t::VertexWordCollection> l1PVertexHandle;
  iEvent.getByToken(l1PVertexToken_, l1PVertexHandle);
  if (!l1PVertexHandle.isValid()) {
    edm::LogError("IsoTTProducer") << "Failed to get L1 primary vertices";
    iEvent.put(std::move(IsoTTContainer), "IsolatedTracks");
    return;
  }
  const auto& l1PVertices = *l1PVertexHandle;
  if (l1PVertices.empty()) {
    edm::LogError("IsoTTProducer") << "No L1 primary vertices found";
    iEvent.put(std::move(IsoTTContainer), "IsolatedTracks");
    return;
  }
  const auto& primaryVertex = l1PVertices.front();

  // Temporary container for refs of tracks passing the cuts along with their pT, eta, phi and MVA:
  std::vector<std::tuple<edm::Ref<L1TTTrackCollectionType>,
                         l1trackunpacker::pt_intern,
                         l1trackunpacker::glbeta_intern,
                         l1ttripletemu::global_phi_t,
                         TTTrack_TrackWord::qualityMVA_t>>
      tempIsoTracks;

  // Main loop over L1 tracks
  for (const auto& track : *l1TracksHandle) {
    // Read values from the TrackWord:
    // Track pT:
    ap_uint<TTTrack_TrackWord::TrackBitWidths::kRinvSize - 1> ptEmulationBits =
        track->getTrackWord()(TTTrack_TrackWord::TrackBitLocations::kRinvMSB - 1,
                              TTTrack_TrackWord::TrackBitLocations::kRinvLSB);  //-1 to drop the charge-sign
    l1trackunpacker::pt_intern ptEmulation;
    ptEmulation.V = ptEmulationBits;  //pt_intern etc from L1TrackUnpacker.h

    // Track eta:
    TTTrack_TrackWord::tanl_t etaEmulationBits = track->getTrackWord()(TTTrack_TrackWord::TrackBitLocations::kTanlMSB,
                                                                       TTTrack_TrackWord::TrackBitLocations::kTanlLSB);
    l1trackunpacker::glbeta_intern etaEmulation;
    etaEmulation.V = etaEmulationBits;

    // Track phi:
    l1ttripletemu::global_phi_t globalPhiEmulation =
        l1ttripletemu::localToGlobalPhi(track->getPhiWord(), phiShifts_[track->phiSector()]);

    // Track MVA Quality:
    TTTrack_TrackWord::qualityMVA_t TQMVAEmulation = track->getMVAQualityBits();

    // Track vertex association:
    double vtxAssocEmulation = 10;  // Set to max as we can take tracks from process.l1tTrackVertexNNAssociationProducer
    // minVtxAssoc must stay <= 10
    // use the associationModel = cms.string("L1TNNVtx_Assoc_Model_v0") if we want to run association within the class;
    // for example if we are going to train a network to take that as an input ... to be decided

    // Perform cuts based on the configured thresholds:
    if (ptEmulation < minIsoVetoPt_)
      continue;
    if (etaEmulation < -maxEta_ || etaEmulation > maxEta_)
      continue;
    if (TQMVAEmulation < minTQMVAScore_)
      continue;
    if (useDZCut_) {
      if (std::abs(track->getZ0() - primaryVertex.z0()) > dzCut_)
        continue;
    } else if (vtxAssocEmulation < minVtxAssoc_)
      continue;

    // If the track passes all cuts, store it temporarily along with its pT, eta, phi and MVA:
    tempIsoTracks.emplace_back(track, ptEmulation, etaEmulation, globalPhiEmulation, TQMVAEmulation);

  }  // End of main loop over L1 tracks

  // Loop over selected tracks and create IsoTT objects if they are isolated:
  for (size_t i = 0; i < tempIsoTracks.size(); ++i) {
    const auto& trackTuple = tempIsoTracks[i];
    const auto& track = std::get<0>(trackTuple);
    if (std::get<1>(trackTuple) < minPt_)
      continue;  // Skip tracks below the minimum track pT threshold
    // Check if the track is isolated based on deltaR with other tracks
    bool isIsolated = true;
    for (size_t j = 0; j < tempIsoTracks.size(); ++j) {
      if (i == j)
        continue;
      const auto& otherTrackTuple = tempIsoTracks[j];
      const auto& otherTrackRef = std::get<0>(otherTrackTuple);
      if (deltaR(*track, *otherTrackRef) < deltaR_) {  // TODO: move away from floating point comparison for isolation
        isIsolated = false;
        break;
      }
    }
    if (!isIsolated)
      continue;

    l1t::IsoTTWord::isott_eta_t etaHw =
        l1t::IsoTTWord::isott_eta_t(std::get<2>(trackTuple) * ap_ufixed<18, 11>(4096. / M_PI));
    l1t::IsoTTWord::isott_phi_t phiHw =
        l1t::IsoTTWord::isott_phi_t(std::get<3>(trackTuple) >> 1);  // ap_int<13> wrap around maps [pi,2*pi) to [-pi,0)

    //Construct the isolated track object:
    l1t::IsoTTWord isoTT(l1t::IsoTTWord::isott_pt_t(std::get<1>(trackTuple)),
                         etaHw,
                         phiHw,
                         l1t::IsoTTWord::isott_mvaquality_t(std::get<4>(trackTuple)),
                         l1t::IsoTTWord::isott_unassigned_t(0));

    // Print debug information for the isolated track:
    IsoTTProducerDebug(isoTT);

    // Store the isolated track in the container
    IsoTTContainer->push_back(isoTT);
  }

  iEvent.put(std::move(IsoTTContainer), "IsolatedTracks");
}

void IsoTTProducer::IsoTTProducerDebug(const l1t::IsoTTWord& isoTT) const {
  if (!debug_)
    return;
  edm::LogPrint("IsoTTProducer") << std::fixed << std::setprecision(3) << "-- IsoTTProducerDebug --\t"
                                 << "Track pt: " << isoTT.pt() << "\t"
                                 << "Track eta: " << isoTT.eta() << "\t"
                                 << "Track phi: " << isoTT.phi() << "\t"
                                 << "MVA Quality: " << isoTT.mvaQuality() << "\t"
                                 << "Unassigned: " << isoTT.unassigned();
}

void IsoTTProducer::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  desc.add<edm::InputTag>(
      "L1TrackInputTag",
      edm::InputTag("l1tTrackVertexNNAssociationProducer", "Level1TTTracksSelectedAssociatedEmulation"));
  desc.add<edm::InputTag>("L1PVertexInputTag", edm::InputTag("l1tVertexFinderEmulator", "L1VerticesEmulation"));
  desc.add<double>("minPt", 10.0);
  desc.add<double>("minIsoVetoPt", 5.0)
      ->setComment("pT threshold for tracks that can veto a candidate in the isolation cone");
  desc.add<double>("maxEta", 2.5);
  desc.add<double>("minTQMVAScore", 5);  //raw bit scale: 0-7
  desc.add<double>("minVtxAssoc", 6);
  desc.add<double>("deltaR", 0.1);
  desc.add<bool>("useDZCut", false);
  desc.add<double>("dzCut", 0.3);
  desc.add<bool>("debug", false);
  descriptions.add("l1tIsoTTEmulation", desc);
}

DEFINE_FWK_MODULE(IsoTTProducer);
