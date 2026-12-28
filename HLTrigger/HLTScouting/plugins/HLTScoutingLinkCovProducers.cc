// Links between the general tracks and the primary vertices, and the covariance matrix of
// a selection of tracks.

#include "DataFormats/HLTScouting/interface/ScoutingIndex.h"
#include "DataFormats/ParticleFlowCandidate/interface/PFCandidate.h"
#include "DataFormats/ParticleFlowCandidate/interface/PFCandidateFwd.h"
#include "DataFormats/HLTScouting/interface/ScoutingTrackCovCholD.h"
#include "DataFormats/HLTScouting/interface/ScoutingTrackVertexLink.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "DataFormats/VertexReco/interface/Vertex.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Framework/interface/global/EDProducer.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "HLTrigger/NGTScouting/interface/pfCandidateTrackIndex.h"
#include "HLTrigger/HLTScouting/plugins/packCovariance.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <memory>
#include <vector>

namespace {
  // For each track, the vertex that uses it and its weight there, from the track references
  // of the vertices. References to another track collection are counted and ignored.
  struct TrackVertex {
    std::vector<int> vertex;
    std::vector<float> weight;
    unsigned int foreign = 0;
    unsigned int repeated = 0;
  };

  TrackVertex trackVertex(const edm::Handle<std::vector<reco::Track>>& tracks,
                          const edm::Handle<std::vector<reco::Vertex>>& vertices) {
    TrackVertex out;
    if (not tracks.isValid())
      return out;
    out.vertex.assign(tracks->size(), -1);
    out.weight.assign(tracks->size(), 0.f);
    if (not vertices.isValid())
      return out;
    for (size_t iv = 0; iv < vertices->size(); ++iv) {
      auto const& v = (*vertices)[iv];
      for (auto t = v.tracks_begin(); t != v.tracks_end(); ++t) {
        if (t->id() != tracks.id() or t->key() >= tracks->size()) {
          ++out.foreign;
        } else if (out.vertex[t->key()] >= 0) {
          // not seen in the reconstruction studied: the first vertex keeps the track
          ++out.repeated;
        } else {
          out.vertex[t->key()] = iv;
          out.weight[t->key()] = v.trackWeight(*t);
        }
      }
    }
    return out;
  }
}  // namespace

// Track -> vertex links: for each track the index of its vertex and whether it is in the fit.
class HLTScoutingTrackVertexLinkProducer : public edm::global::EDProducer<> {
public:
  explicit HLTScoutingTrackVertexLinkProducer(const edm::ParameterSet& ps)
      : tracks_(consumes(ps.getParameter<edm::InputTag>("tracks"))),
        vertices_(consumes(ps.getParameter<edm::InputTag>("vertices"))),
        minWeight_(ps.getParameter<double>("minWeight")) {
    produces<std::vector<hlt::ScoutingTrackVertexLink>>();
  }

  void produce(edm::StreamID, edm::Event& ev, const edm::EventSetup&) const override {
    auto out = std::make_unique<std::vector<hlt::ScoutingTrackVertexLink>>();
    const auto tv = trackVertex(ev.getHandle(tracks_), ev.getHandle(vertices_));
    out->reserve(tv.vertex.size());
    unsigned int tooMany = 0;
    for (size_t it = 0; it < tv.vertex.size(); ++it) {
      hlt::ScoutingTrackVertexLink o;
      if (tv.vertex[it] > std::numeric_limits<int16_t>::max()) {
        ++tooMany;
      } else if (tv.vertex[it] >= 0) {
        o.vertexIndex = tv.vertex[it];
        // same comparison as reco::Vertex::nTracks()
        o.inFit = tv.weight[it] >= minWeight_;
      }
      out->push_back(o);
    }
    if (tv.foreign or tv.repeated or tooMany)
      edm::LogWarning("HLTScoutingTrackVertexLinkProducer")
          << "links not stored: " << tv.foreign << " vertex tracks are not in the track collection, " << tv.repeated
          << " tracks are used by more than one vertex, " << tooMany
          << " tracks are in a vertex beyond the range of the index";
    ev.put(std::move(out));
  }

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
    edm::ParameterSetDescription desc;
    desc.add<edm::InputTag>("tracks", edm::InputTag("hltGeneralTracks"))
        ->setComment("must be the collection the vertices were made from");
    desc.add<edm::InputTag>("vertices", edm::InputTag("hltOfflinePrimaryVertices"));
    desc.add<double>("minWeight", 0.5)
        ->setComment("a track is flagged as in the fit of its vertex if its weight is at least this");
    descriptions.addWithDefaultLabel(desc);
  }

private:
  const edm::EDGetTokenT<std::vector<reco::Track>> tracks_;
  const edm::EDGetTokenT<std::vector<reco::Vertex>> vertices_;
  const float minWeight_;
};

// Covariance matrix, in Cholesky form, of all the tracks of a collection or of a selection:
// the tracks of the first vertices and those of the muon PF candidates.
class HLTScoutingTrackCovarianceProducer : public edm::global::EDProducer<> {
public:
  explicit HLTScoutingTrackCovarianceProducer(const edm::ParameterSet& ps)
      : tracks_(consumes(ps.getParameter<edm::InputTag>("src"))),
        packing_(ps),
        select_(ps.getParameter<bool>("select")),
        firstVertices_(ps.getParameter<int>("firstVertices")),
        highPtTracks_(ps.getParameter<double>("highPtTracks")) {
    if (select_) {
      vertices_ = consumes(ps.getParameter<edm::InputTag>("vertices"));
      cands_ = consumes(ps.getParameter<edm::InputTag>("muonCandidates"));
    }
    produces<std::vector<hlt::ScoutingTrackCovCholD>>();
    produces<std::vector<hlt::ScoutingIndex>>();
  }

  void produce(edm::StreamID, edm::Event& ev, const edm::EventSetup&) const override {
    auto cov = std::make_unique<std::vector<hlt::ScoutingTrackCovCholD>>();
    auto index = std::make_unique<std::vector<hlt::ScoutingIndex>>();
    auto tracks = ev.getHandle(tracks_);
    const size_t nTracks = tracks.isValid() ? tracks->size() : 0;
    std::vector<bool> keep(nTracks, not select_);
    if (select_ and nTracks) {
      const auto tv = trackVertex(tracks, ev.getHandle(vertices_));
      for (size_t it = 0; it < nTracks; ++it)
        keep[it] = (tv.vertex[it] >= 0 and tv.vertex[it] < firstVertices_) or
                   (highPtTracks_ > 0 and (*tracks)[it].pt() > highPtTracks_);
      auto cands = ev.getHandle(cands_);
      if (cands.isValid())
        for (auto const& c : *cands) {
          const int index = std::abs(c.pdgId()) == 13 ? ngtScouting::pfCandidateTrackIndex(c, tracks.id()) : -1;
          if (index >= 0 and index < static_cast<int>(nTracks))
            keep[index] = true;
        }
    }
    unsigned int notPosDef = 0;
    for (size_t it = 0; it < nTracks; ++it) {
      if (not keep[it])
        continue;
      double sigma[5], L[5][5];
      if (not hlt::correlationCholesky((*tracks)[it], sigma, L))
        ++notPosDef;
      cov->push_back(hlt::packCovariance(sigma, L, packing_));
      hlt::ScoutingIndex i;
      i.index = it;
      index->push_back(i);
    }
    if (notPosDef)
      edm::LogWarning("HLTScoutingTrackCovarianceProducer")
          << notPosDef << " tracks have a covariance matrix that is not positive-definite: stored without correlations";
    ev.put(std::move(cov));
    ev.put(std::move(index));
  }

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
    edm::ParameterSetDescription desc;
    desc.add<edm::InputTag>("src", edm::InputTag("hltGeneralTracks"));
    hlt::CovariancePacking::fillDescription(desc);
    desc.add<bool>("select", false)
        ->setComment(
            "false: all the tracks. true: only the tracks of the first vertices, those above highPtTracks and those of "
            "the muon candidates");
    desc.add<edm::InputTag>("vertices", edm::InputTag("hltOfflinePrimaryVertices"))
        ->setComment("vertices made from the tracks of src; used if select is true");
    desc.add<int>("firstVertices", 5)
        ->setComment("number of vertices, from the first, whose tracks are kept; used if select is true");
    desc.add<double>("highPtTracks", 0.)
        ->setComment(
            "the tracks with a pt above this are kept, whatever their vertex (displaced decays); 0: none; used if "
            "select "
            "is true");
    desc.add<edm::InputTag>("muonCandidates", edm::InputTag("hltParticleFlowTmp"))
        ->setComment("PF candidates: the tracks of src used by a muon candidate are kept; used if select is true");
    descriptions.addWithDefaultLabel(desc);
  }

private:
  const edm::EDGetTokenT<std::vector<reco::Track>> tracks_;
  const hlt::CovariancePacking packing_;
  const bool select_;
  const int firstVertices_;
  const double highPtTracks_;
  edm::EDGetTokenT<std::vector<reco::Vertex>> vertices_;
  edm::EDGetTokenT<reco::PFCandidateCollection> cands_;
};

DEFINE_FWK_MODULE(HLTScoutingTrackVertexLinkProducer);
DEFINE_FWK_MODULE(HLTScoutingTrackCovarianceProducer);
