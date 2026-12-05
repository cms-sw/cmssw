// Producer of the lean EDM V0 objects: mirrors HLTV0TableProducer (HLTrigger/NGTScouting),
// i.e. the hltKshort and hltLambda tables of HLT-NANO. Same input, same quantities, same
// types and the same mantissa reduction: the computation below is the one of the table
// producer, so that the values are bit-identical (checked by hltScoutingNanoCheck.py after the
// conversion back to tables).

#include "DataFormats/BeamSpot/interface/BeamSpot.h"
#include "DataFormats/Candidate/interface/VertexCompositeCandidate.h"
#include "DataFormats/Math/interface/libminifloat.h"
#include "DataFormats/RecoCandidate/interface/RecoChargedCandidate.h"
#include "DataFormats/HLTScouting/interface/ScoutingV0.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "DataFormats/VertexReco/interface/Vertex.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Framework/interface/global/EDProducer.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "RecoVertex/VertexPrimitives/interface/ConvertToFromReco.h"
#include "RecoVertex/VertexPrimitives/interface/VertexState.h"
#include "RecoVertex/VertexTools/interface/VertexDistance3D.h"
#include "RecoVertex/VertexTools/interface/VertexDistanceXY.h"

#include <cmath>
#include <limits>
#include <memory>
#include <vector>

class HLTScoutingV0Producer : public edm::global::EDProducer<> {
public:
  explicit HLTScoutingV0Producer(const edm::ParameterSet& ps)
      : v0s_(consumes(ps.getParameter<edm::InputTag>("src"))),
        beamSpot_(consumes(ps.getParameter<edm::InputTag>("beamSpot"))),
        vertices_(consumes(ps.getParameter<edm::InputTag>("primaryVertices"))) {
    produces<std::vector<hlt::ScoutingV0>>();
  }

  void produce(edm::StreamID, edm::Event& ev, const edm::EventSetup&) const override {
    auto out = std::make_unique<std::vector<hlt::ScoutingV0>>();
    // a missing input gives an empty collection, as the table does with skipNonExistingSrc
    const auto v0s = ev.getHandle(v0s_);
    const auto bsHandle = ev.getHandle(beamSpot_);
    const reco::BeamSpot* bs = bsHandle.isValid() ? bsHandle.product() : nullptr;
    const auto pvHandle = ev.getHandle(vertices_);
    const reco::Vertex* pv0 = (pvHandle.isValid() and not pvHandle->empty()) ? &pvHandle->front() : nullptr;

    VertexDistanceXY vdistXY;
    VertexDistance3D vdist3D;
    if (v0s.isValid()) {
      out->reserve(v0s->size());
      for (auto const& v0 : *v0s) {
        hlt::ScoutingV0 o;  // the floats start as NaN, as the columns of the table
        o.pt = red(v0.pt(), 10);
        o.eta = red(v0.eta(), 12);
        o.phi = red(v0.phi(), 12);
        o.mass = red(v0.mass(), 14);
        o.pdgId = v0.pdgId();
        o.x = red(v0.vx(), 10);
        o.y = red(v0.vy(), 10);
        o.z = red(v0.vz(), 14);
        o.chi2 = red(v0.vertexNormalizedChi2(), 8);
        o.ndof = red(v0.vertexNdof(), 8);

        reco::Vertex::Error v0Cov;
        v0.fillVertexCovariance(v0Cov);
        const VertexState v0State(RecoVertex::convertPos(v0.vertex()), RecoVertex::convertError(v0Cov));

        // transverse displacement with respect to the beam spot, at the z of the V0
        if (bs != nullptr) {
          const reco::Vertex bsVertex(
              reco::Vertex::Point(bs->x(v0.vz()), bs->y(v0.vz()), v0.vz()), bs->rotatedCovariance3D(), 0., 0., 0);
          const Measurement1D dxy = vdistXY.distance(bsVertex, v0State);
          o.lxy = red(dxy.value(), 10);
          o.lxySig = red(dxy.significance(), 10);
          const double dx = v0.vx() - bsVertex.x();
          const double dy = v0.vy() - bsVertex.y();
          const double rxy = std::hypot(dx, dy);
          if (rxy > 0. and v0.pt() > 0.)
            o.cosThetaXY = red((dx * v0.px() + dy * v0.py()) / (rxy * v0.pt()), 12);
        }

        // 3D displacement with respect to the leading primary vertex
        if (pv0 != nullptr) {
          const Measurement1D d3d = vdist3D.distance(*pv0, v0State);
          o.l3d = red(d3d.value(), 10);
          o.l3dSig = red(d3d.significance(), 10);
          const double dx = v0.vx() - pv0->x();
          const double dy = v0.vy() - pv0->y();
          const double dz = v0.vz() - pv0->z();
          const double r3d = std::sqrt(dx * dx + dy * dy + dz * dz);
          if (r3d > 0. and v0.p() > 0.)
            o.cosTheta3D = red((dx * v0.px() + dy * v0.py() + dz * v0.pz()) / (r3d * v0.p()), 12);
        }

        // daughters: two oppositely charged tracks
        for (size_t id = 0; id < v0.numberOfDaughters(); ++id) {
          const reco::Candidate* dau = v0.daughter(id);
          if (dau == nullptr or dau->charge() == 0)
            continue;
          int16_t trkIdx = -1;
          uint8_t nPixelHits = 0, nStripHits = 0;
          float ipSigXY = kNaN;
          if (const auto* rcc = dynamic_cast<const reco::RecoChargedCandidate*>(dau);
              rcc and rcc->track().isNonnull()) {
            const auto& trk = rcc->track();
            trkIdx = static_cast<int16_t>(trk.key());
            nPixelHits = static_cast<uint8_t>(trk->hitPattern().numberOfValidPixelHits());
            nStripHits = static_cast<uint8_t>(trk->hitPattern().numberOfValidStripHits());
            if (bs != nullptr and trk->dxyError() > 0.)
              ipSigXY = std::abs(trk->dxy(bs->position(trk->vz()))) / trk->dxyError();
          }
          if (dau->charge() > 0) {
            o.posPt = red(dau->pt(), 10);
            o.posEta = red(dau->eta(), 12);
            o.posPhi = red(dau->phi(), 12);
            o.posTrkIdx = trkIdx;
            o.posNPixelHits = nPixelHits;
            o.posNStripHits = nStripHits;
            o.posIPSigXY = red(ipSigXY, 10);
          } else {
            o.negPt = red(dau->pt(), 10);
            o.negEta = red(dau->eta(), 12);
            o.negPhi = red(dau->phi(), 12);
            o.negTrkIdx = trkIdx;
            o.negNPixelHits = nPixelHits;
            o.negNStripHits = nStripHits;
            o.negIPSigXY = red(ipSigXY, 10);
          }
        }
        out->push_back(o);
      }
    }
    ev.put(std::move(out));
  }

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
    edm::ParameterSetDescription desc;
    desc.add<edm::InputTag>("src", edm::InputTag("hltGeneralV0Candidates", "Kshort"));
    desc.add<edm::InputTag>("beamSpot", edm::InputTag("hltOnlineBeamSpot"));
    desc.add<edm::InputTag>("primaryVertices", edm::InputTag("hltOfflinePrimaryVertices"));
    descriptions.addWithDefaultLabel(desc);
  }

private:
  static constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
  // same reduction as nanoaod::FlatTable::addColumn<float>(..., precision)
  static float red(float v, int bits) { return MiniFloatConverter::reduceMantissaToNbitsRounding(v, bits); }

  const edm::EDGetTokenT<reco::VertexCompositeCandidateCollection> v0s_;
  const edm::EDGetTokenT<reco::BeamSpot> beamSpot_;
  const edm::EDGetTokenT<reco::VertexCollection> vertices_;
};

DEFINE_FWK_MODULE(HLTScoutingV0Producer);
