// Extension of the PF candidate table with the index of the associated general track.
//
// The index comes from ngtScouting::pfCandidateTrackIndex: see there why it is not simply
// trackRef().key().

#include "DataFormats/NanoAOD/interface/FlatTable.h"
#include "DataFormats/ParticleFlowCandidate/interface/PFCandidate.h"
#include "DataFormats/ParticleFlowCandidate/interface/PFCandidateFwd.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "DataFormats/TrackReco/interface/TrackFwd.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Framework/interface/global/EDProducer.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "HLTrigger/NGTScouting/interface/pfCandidateTrackIndex.h"

#include <memory>
#include <string>
#include <vector>

class HLTPFCandidateExtraTableProducer : public edm::global::EDProducer<> {
public:
  explicit HLTPFCandidateExtraTableProducer(const edm::ParameterSet& ps)
      : tableName_(ps.getParameter<std::string>("tableName")),
        cands_(consumes(ps.getParameter<edm::InputTag>("src"))),
        tracks_(consumes(ps.getParameter<edm::InputTag>("tracks"))) {
    produces<nanoaod::FlatTable>();
  }

  void produce(edm::StreamID, edm::Event& ev, const edm::EventSetup&) const override {
    auto cands = ev.getHandle(cands_);
    auto tracks = ev.getHandle(tracks_);
    std::vector<int> index;
    // one row per candidate also when the tracks are missing, as required for an extension table
    if (cands.isValid()) {
      index.reserve(cands->size());
      for (const auto& c : *cands)
        index.push_back(tracks.isValid() ? ngtScouting::pfCandidateTrackIndex(c, tracks.id()) : -1);
    }
    auto table =
        std::make_unique<nanoaod::FlatTable>(index.size(), tableName_, /*singleton*/ false, /*extension*/ true);
    table->addColumn<int>("trackIndex",
                          index,
                          "index of the associated track in hltGeneralTrack; -1 if none, or if the track is not a "
                          "general track (possible for muons)");
    ev.put(std::move(table));
  }

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
    edm::ParameterSetDescription desc;
    desc.add<std::string>("tableName", "hltPFCandidate")->setComment("name of the table to extend");
    desc.add<edm::InputTag>("src", edm::InputTag("hltParticleFlowTmp"))->setComment("PF candidates");
    desc.add<edm::InputTag>("tracks", edm::InputTag("hltGeneralTracks"))
        ->setComment("track collection the index refers to");
    descriptions.addWithDefaultLabel(desc);
  }

private:
  const std::string tableName_;
  const edm::EDGetTokenT<reco::PFCandidateCollection> cands_;
  const edm::EDGetTokenT<std::vector<reco::Track>> tracks_;
};

DEFINE_FWK_MODULE(HLTPFCandidateExtraTableProducer);
