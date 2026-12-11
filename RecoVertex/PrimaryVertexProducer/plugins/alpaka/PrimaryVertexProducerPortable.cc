#include <algorithm>
#include <cmath>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "DataFormats/BeamSpot/interface/BeamSpot.h"
#include "DataFormats/BeamSpot/interface/BeamSpotHost.h"
#include "DataFormats/BeamSpot/interface/alpaka/BeamSpotDevice.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "DataFormats/TrackReco/interface/TrackFwd.h"
#include "DataFormats/VertexSoA/interface/TrackForVertexHostCollection.h"
#include "DataFormats/VertexSoA/interface/alpaka/TrackForVertexDeviceCollection.h"
#include "DataFormats/VertexSoA/interface/alpaka/VertexDeviceCollection.h"
#include "DataFormats/VertexSoA/interface/alpaka/VertexTrackDeviceCollection.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/ESGetToken.h"
#include "FWCore/Utilities/interface/ESInputTag.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/stream/EDProducer.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EDPutToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/ESGetToken.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/moveToDeviceAsync.h"
#include "TrackingTools/Records/interface/TransientTrackRecord.h"
#include "TrackingTools/TransientTrack/interface/TransientTrack.h"
#include "TrackingTools/TransientTrack/interface/TransientTrackBuilder.h"

#include "TracksForDAInBlocksAlgo.h"
#include "DAInBlocksClusterizerAlgo.h"
#include "WeightedVertexFitterAlgo.h"
#include "TransientTracksAndVertices.h"

//#define DEBUG_RECOVERTEX_PRIMARYVERTEXPRODUCER_ALPAKA_TRACKCONVERSION 0

namespace ALPAKA_ACCELERATOR_NAMESPACE {
  // Track selection, as in the standard producer; vertexSize and d0CutOff are used to compute the track weights
  struct TrackFilterParametersForVertexing {
    explicit TrackFilterParametersForVertexing(edm::ParameterSet const& pset)
        : maxSignificance(pset.getParameter<double>("maxD0Significance")),
          maxdxyError(pset.getParameter<double>("maxD0Error")),
          maxdzError(pset.getParameter<double>("maxDzError")),
          minpAtIP(pset.getParameter<double>("minPt")),
          maxetaAtIP(pset.getParameter<double>("maxEta")),
          maxchi2(pset.getParameter<double>("maxNormalizedChi2")),
          minpixelHits(pset.getParameter<int>("minPixelLayersWithHits")),
          mintrackerHits(pset.getParameter<int>("minSiliconLayersWithHits")),
          trackQuality(::reco::TrackBase::undefQuality),
          vertexSize(pset.getParameter<double>("vertexSize")),
          d0CutOff(pset.getParameter<double>("d0CutOff")) {
      std::string const qualityClass = pset.getParameter<std::string>("trackQuality");
      if (qualityClass != "any" && qualityClass != "Any" && qualityClass != "ANY" && !(qualityClass.empty()))
        trackQuality = ::reco::TrackBase::qualityByName(qualityClass);
    }

    double maxSignificance;
    double maxdxyError;
    double maxdzError;
    double minpAtIP;
    double maxetaAtIP;
    double maxchi2;
    int minpixelHits;
    int mintrackerHits;
    ::reco::TrackBase::TrackQuality trackQuality;
    double vertexSize;
    double d0CutOff;
  };

  /**
   * This class does vertexing by
   * - consuming a set of reco::Track and the reco::BeamSpot
   * - converting the selected tracks, sorted in z at the beam line, to the TrackForVertexSoA on the host
   *   (an internal buffer, not an event product) and moving it to the device
   * - clusterizing them into track clusters
   * - fitting cluster properties to vertex coordinates
   * - produces a device vertex product (Vertex)
   */
  class PrimaryVertexProducerPortable : public stream::EDProducer<> {
  public:
    PrimaryVertexProducerPortable(edm::ParameterSet const& config)
        : stream::EDProducer<>(config),
          theTTBToken_(esConsumes(edm::ESInputTag("", "TransientTrackBuilder"))),
          trackToken_(consumes(config.getParameter<edm::InputTag>("TrackLabel"))),
          beamSpotToken_(consumes(config.getParameter<edm::InputTag>("BeamSpotLabel"))),
          filterParams_(config.getParameter<edm::ParameterSet>("TkFilterParameters")) {
      devicePutToken_ = produces();
      tracksInBlocksPutToken_ = produces();
      vertexTracksPutToken_ = produces();
      blockSize_ = config.getParameter<int32_t>("blockSize");
      blockOverlap_ = config.getParameter<double>("blockOverlap");
      edm::ParameterSet tkClusConfig = config.getParameter<edm::ParameterSet>("TkClusParameters");
      clusterParams_ = {.Tmin = tkClusConfig.getParameter<double>("Tmin"),
                        .Tpurge = tkClusConfig.getParameter<double>("Tpurge"),
                        .Tstop = tkClusConfig.getParameter<double>("Tstop"),
                        .vertexSize = tkClusConfig.getParameter<double>("vertexSize"),
                        .coolingFactor = tkClusConfig.getParameter<double>("coolingFactor"),
                        .d0CutOff = tkClusConfig.getParameter<double>("d0CutOff"),
                        .dzCutOff = tkClusConfig.getParameter<double>("dzCutOff"),
                        .uniquetrkweight = tkClusConfig.getParameter<double>("uniquetrkweight"),
                        .uniquetrkminp = tkClusConfig.getParameter<double>("uniquetrkminp"),
                        .mintrkweight = tkClusConfig.getParameter<double>("mintrkweight"),
                        .zmerge = tkClusConfig.getParameter<double>("zmerge"),
                        .zrange = tkClusConfig.getParameter<double>("zrange"),
                        .convergence_mode = tkClusConfig.getParameter<int>("convergence_mode"),
                        .delta_lowT = tkClusConfig.getParameter<double>("delta_lowT"),
                        .delta_highT = tkClusConfig.getParameter<double>("delta_highT")};
      clusterParams_.uniquetrkminp = clusterParams_.uniquetrkminp * (1 - blockOverlap_);
      fitterParams_ = {
          .useBeamSpotConstraint =
              config.getParameter<edm::ParameterSet>("TkFitterParameters").getParameter<bool>("useBeamSpotConstraint"),
      };
    }

    void produce(device::Event& iEvent, device::EventSetup const& iSetup) override {
      // Convert the reco::Tracks on the host; the number of selected tracks is then known on the host without
      // reading it back from the device
      ::reco::TrackForVertexHostCollection hostTracks = convertTracks(iEvent, iSetup);
      BeamSpotHost hostBeamSpot = convertBeamSpot(iEvent);
      const int32_t nT = hostTracks.const_view().nT();
      // Asynchronous copy to the device; no copy at all on the CPU backends
      const reco::TrackForVertexDeviceCollection inputtracks =
          cms::alpakatools::moveToDeviceAsync(iEvent.queue(), std::move(hostTracks));
      const BeamSpotDevice& beamSpot = cms::alpakatools::moveToDeviceAsync(iEvent.queue(), std::move(hostBeamSpot));
      int32_t nBlocks = nT > blockSize_ ? int32_t((nT - 1) / ((1. - blockOverlap_) * blockSize_))
                                        : 1;  // If all fit within a block, no need to split
      // Now the device collections we still need
      reco::TrackForVertexDeviceCollection tracksInBlocks(iEvent.queue(), nBlocks * blockSize_);  // As high as needed
      reco::TransientTracksForVertexCollection transientTracks(iEvent.queue(), nBlocks * blockSize_);
      transientTracks.zeroInitialise(iEvent.queue());
      reco::VertexDeviceCollection deviceVertex(
          iEvent.queue(), 1024);  // Hard capped to 1024, though we might want to restrict it for low PU cases
      reco::TransientVertexCollection transientVertex(iEvent.queue(), 1024);
      transientVertex.zeroInitialise(iEvent.queue());

      reco::VertexTrackDeviceCollection vertexTracks(iEvent.queue(),
                                                     nBlocks * blockSize_);  // compact track for minimal output

      // run the algorithm
      //// First create the individual blocks
      TracksForDAInBlocksAlgo blockKernel_{};
      blockKernel_.createBlocks(iEvent.queue(), inputtracks, tracksInBlocks, blockSize_, blockOverlap_);
      // Need to have the blocks created before launching the next step
      //// Then run the clusterizer per blocks
      DAInBlocksClusterizerAlgo clusterizerKernel_{iEvent.queue(), blockSize_};
      clusterizerKernel_.clusterize(iEvent.queue(),
                                    tracksInBlocks,
                                    transientTracks,
                                    deviceVertex,
                                    transientVertex,
                                    clusterParams_,
                                    nBlocks,
                                    blockSize_);
      clusterizerKernel_.resplit_tracks(iEvent.queue(),
                                        tracksInBlocks,
                                        transientTracks,
                                        deviceVertex,
                                        transientVertex,
                                        clusterParams_,
                                        nBlocks,
                                        blockSize_);
      clusterizerKernel_.reject_outliers(iEvent.queue(),
                                         tracksInBlocks,
                                         transientTracks,
                                         deviceVertex,
                                         transientVertex,
                                         clusterParams_,
                                         nBlocks,
                                         blockSize_);
      // Need to have all vertex before arbitrating and deciding what we keep
      clusterizerKernel_.arbitrate(iEvent.queue(),
                                   tracksInBlocks,
                                   transientTracks,
                                   deviceVertex,
                                   transientVertex,
                                   clusterParams_,
                                   nBlocks,
                                   blockSize_);
      //// And then fit
      WeightedVertexFitterAlgo fitterKernel_{iEvent.queue()};
      fitterKernel_.fit(iEvent.queue(),
                        tracksInBlocks,
                        deviceVertex,
                        transientVertex,
                        vertexTracks,
                        beamSpot,
                        fitterParams_.useBeamSpotConstraint);
      // Put the vertices in the event as a portable collection
      iEvent.emplace(devicePutToken_, std::move(deviceVertex));
      iEvent.emplace(tracksInBlocksPutToken_, std::move(tracksInBlocks));
      iEvent.emplace(vertexTracksPutToken_, std::move(vertexTracks));
    }

    static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
      edm::ParameterSetDescription desc;
      desc.add<edm::InputTag>("TrackLabel");
      desc.add<edm::InputTag>("BeamSpotLabel");
      desc.add<edm::InputTag>("BeamSpotDeviceLabel");
      desc.add<double>("blockOverlap");
      desc.add<int32_t>("blockSize");
      edm::ParameterSetDescription psd0;
      psd0.add<double>("maxNormalizedChi2", 10.0);
      psd0.add<double>("minPt", 0.0);
      psd0.add<std::string>("algorithm", "filter");
      psd0.add<double>("maxEta", 2.4);
      psd0.add<double>("maxD0Significance", 4.0);
      psd0.add<double>("maxD0Error", 1.0);
      psd0.add<double>("maxDzError", 1.0);
      psd0.add<std::string>("trackQuality", "any");
      psd0.add<int>("minPixelLayersWithHits", 2);
      psd0.add<int>("minSiliconLayersWithHits", 5);
      psd0.add<double>("vertexSize", 0.006);
      psd0.add<double>("d0CutOff", 0.10);
      desc.add<edm::ParameterSetDescription>("TkFilterParameters", psd0);
      edm::ParameterSetDescription parf0;
      parf0.add<bool>("useBeamSpotConstraint", true);
      desc.add<edm::ParameterSetDescription>("TkFitterParameters", parf0);
      edm::ParameterSetDescription parc0;
      parc0.add<double>("d0CutOff", 3.0);
      parc0.add<double>("Tmin", 2.0);
      parc0.add<double>("delta_lowT", 0.001);
      parc0.add<double>("zmerge", 0.01);
      parc0.add<double>("dzCutOff", 3.0);
      parc0.add<double>("Tpurge", 2.0);
      parc0.add<int32_t>("convergence_mode", 0);
      parc0.add<double>("delta_highT", 0.01);
      parc0.add<double>("Tstop", 0.5);
      parc0.add<double>("coolingFactor", 0.6);
      parc0.add<double>("vertexSize", 0.006);
      parc0.add<double>("uniquetrkweight", 0.8);
      parc0.add<double>("uniquetrkminp", 0.0);
      parc0.add<double>("mintrkweight", 0.5);
      parc0.add<double>("zrange", 4.0);
      desc.add<edm::ParameterSetDescription>("TkClusParameters", parc0);
      descriptions.addWithDefaultLabel(desc);
    }

  private:
    BeamSpotHost convertBeamSpot(device::Event& iEvent) const;
    ::reco::TrackForVertexHostCollection convertTracks(device::Event& iEvent, device::EventSetup const& iSetup) const;

    double convertTrack(::reco::TrackForVertexHostCollection::View::element out,
                        const ::reco::TransientTrack& in,
                        const ::reco::BeamSpot& bs,
                        int32_t idx,
                        int32_t order) const;

    const edm::ESGetToken<TransientTrackBuilder, TransientTrackRecord> theTTBToken_;
    const edm::EDGetTokenT<::reco::TrackCollection> trackToken_;
    const edm::EDGetTokenT<::reco::BeamSpot> beamSpotToken_;
    const TrackFilterParametersForVertexing filterParams_;
    device::EDPutToken<reco::VertexDeviceCollection> devicePutToken_;
    device::EDPutToken<reco::TrackForVertexDeviceCollection> tracksInBlocksPutToken_;
    device::EDPutToken<reco::VertexTrackDeviceCollection> vertexTracksPutToken_;
    int32_t blockSize_;
    double blockOverlap_;
    FitterParameters fitterParams_;
    DAInBlocksClusterParameters clusterParams_;
  };

  BeamSpotHost PrimaryVertexProducerPortable::convertBeamSpot(device::Event& iEvent) const {
    // Based on RecoVertex/BeamSpotProducer/plugins/alpaka/BeamSpotDeviceProducer.cc
    const ::reco::BeamSpot& beamSpot = iEvent.get(beamSpotToken_);
    BeamSpotHost hostBeamSpot{iEvent.queue()};
    hostBeamSpot->x = beamSpot.x0();
    hostBeamSpot->y = beamSpot.y0();
    hostBeamSpot->z = beamSpot.z0();
    hostBeamSpot->sigmaZ = beamSpot.sigmaZ();
    hostBeamSpot->beamWidthX = beamSpot.BeamWidthX();
    hostBeamSpot->beamWidthY = beamSpot.BeamWidthY();
    hostBeamSpot->dxdz = beamSpot.dxdz();
    hostBeamSpot->dydz = beamSpot.dydz();
    hostBeamSpot->emittanceX = beamSpot.emittanceX();
    hostBeamSpot->emittanceY = beamSpot.emittanceY();
    hostBeamSpot->betaStar = beamSpot.betaStar();
    return hostBeamSpot;
  }

  ::reco::TrackForVertexHostCollection PrimaryVertexProducerPortable::convertTracks(
      device::Event& iEvent, device::EventSetup const& iSetup) const {
    auto tracks = iEvent.getHandle(trackToken_);
    const ::reco::BeamSpot& beamSpot = iEvent.get(beamSpotToken_);
    const int32_t tsize = tracks->size();

    // Queue-ordered host allocation, as required for the asynchronous copy to the device
    ::reco::TrackForVertexHostCollection hostTracks(iEvent.queue(), tsize);
    auto& tview = hostTracks.view();
    tview.totweight() = 0;
    tview.nT() = 0;

    // Build transient tracks
    const auto& theB = iSetup.getData(theTTBToken_);
    std::vector<::reco::TransientTrack> t_tks = theB.build(tracks, beamSpot);

    // Sort by z at the beam line. stateAtBeamLine() returns by value, so evaluate z once per track rather than
    // twice per comparison. The index into the reco::Track collection travels along, to later redo the
    // conversion back to reco::Vertex.
    using ZType = std::decay_t<decltype(t_tks.front().stateAtBeamLine().trackStateAtPCA().position().z())>;
    std::vector<std::pair<ZType, int32_t>> sortedZAndIndex;
    sortedZAndIndex.reserve(tsize);
    for (int32_t idx = 0; idx < tsize; idx++) {
      sortedZAndIndex.emplace_back(t_tks[idx].stateAtBeamLine().trackStateAtPCA().position().z(), idx);
    }
    std::sort(
        sortedZAndIndex.begin(), sortedZAndIndex.end(), [](auto const& a, auto const& b) { return a.first < b.first; });
    // Only the tracks that pass the selection are kept
    int32_t nTrueTracks = 0;
    for (int32_t idx = 0; idx < tsize; idx++) {
      // Fill up the Track SoA, weight doubles up as an isGood flag, as we compute it only for good tracks
      const int32_t trackIdx = sortedZAndIndex[idx].second;
      double weight = convertTrack(tview[nTrueTracks], t_tks[trackIdx], beamSpot, trackIdx, nTrueTracks);
      if (weight > 0) {
#ifdef DEBUG_RECOVERTEX_PRIMARYVERTEXPRODUCER_ALPAKA_TRACKCONVERSION
        printf("[PrimaryVertexProducerPortable::convertTracks()] Add track at z=%1.5f \n", sortedZAndIndex[idx].first);
#endif
        nTrueTracks += 1;
        tview.nT() += 1;
        tview.totweight() += weight;
      }
    }
#ifdef DEBUG_RECOVERTEX_PRIMARYVERTEXPRODUCER_ALPAKA_TRACKCONVERSION
    printf("[PrimaryVertexProducerPortable::convertTracks()] From %i tracks, %i pass filters\n", tsize, nTrueTracks);
#endif
    return hostTracks;
  }

  double PrimaryVertexProducerPortable::convertTrack(::reco::TrackForVertexHostCollection::View::element out,
                                                     const ::reco::TransientTrack& in,
                                                     const ::reco::BeamSpot& bs,
                                                     int32_t idx,
                                                     int32_t order) const {
    double weight = -1;
    // stateAtBeamLine() returns by value, and so do the quantities derived from it: evaluate each of them once
    const auto stateAtBeamLine = in.stateAtBeamLine();
    const auto transverseIP = stateAtBeamLine.transverseImpactParameter();
    // First check if it passes filters
    if ((transverseIP.significance() < filterParams_.maxSignificance) &&
        (transverseIP.error() < filterParams_.maxdxyError) && (in.track().dzError() < filterParams_.maxdzError) &&
        (in.impactPointState().globalMomentum().transverse() > filterParams_.minpAtIP) &&
        (std::fabs(in.impactPointState().globalMomentum().eta()) < filterParams_.maxetaAtIP) &&
        (in.normalizedChi2() < filterParams_.maxchi2) &&
        (in.hitPattern().pixelLayersWithMeasurement() >= filterParams_.minpixelHits) &&
        (in.hitPattern().trackerLayersWithMeasurement() >= filterParams_.mintrackerHits) &&
        (in.track().quality(filterParams_.trackQuality) ||
         (filterParams_.trackQuality == ::reco::TrackBase::undefQuality))) {
      weight = 1.;
      if (filterParams_.d0CutOff > 0) {
        // significance is measured in the transverse plane
        double significance = transverseIP.value() / transverseIP.error();
        // weight is based on transverse displacement of the track
        weight = 1. / (1. + exp(std::pow(significance, 2) - std::pow(filterParams_.d0CutOff, 2)));
      }
      const auto& trackStateAtPCA = stateAtBeamLine.trackStateAtPCA();
      const auto position = trackStateAtPCA.position();
      const auto momentum = trackStateAtPCA.momentum();
      // Just fill up variables
      out.x() = position.x();
      out.y() = position.y();
      out.z() = position.z();
      out.px() = momentum.x();
      out.py() = momentum.y();
      out.pz() = momentum.z();
      out.weight() = weight;
      // The original index in the reco::Track collection so we can go back to it eventually
      out.ttIndex() = idx;
      out.dz2() = std::pow(in.track().dzError(), 2);
      // Modified dz2 to account correlations and vertex size for clusterizer
      // dz^2 + (bs*pt)^2*pz^2/pt^2 + vertexSize^2
      double oneoverdz2 = (out.dz2()) +
                          ((std::pow(bs.BeamWidthX() * out.px(), 2)) + (std::pow(bs.BeamWidthY() * out.py(), 2))) *
                              std::pow(out.pz(), 2) / std::pow(momentum.perp2(), 2) +
                          std::pow(filterParams_.vertexSize, 2);
      oneoverdz2 = 1. / oneoverdz2;
      out.oneoverdz2() = oneoverdz2;
      out.dxy2AtIP() = std::pow(in.track().dxyError(), 2);
      out.dxy2() = std::pow(transverseIP.error(), 2);
      out.order() = order;
      out.isGood() = true;  // if we are here, we are to keep this track
    }
    return weight;
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

#include "HeterogeneousCore/AlpakaCore/interface/alpaka/MakerMacros.h"
DEFINE_FWK_ALPAKA_MODULE(PrimaryVertexProducerPortable);
