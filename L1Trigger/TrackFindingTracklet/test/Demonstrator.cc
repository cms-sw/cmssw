#include "FWCore/Framework/interface/one/EDAnalyzer.h"
#include "FWCore/Framework/interface/Run.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/EventSetup.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/Utilities/interface/EDGetToken.h"
#include "FWCore/Utilities/interface/ESGetToken.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "DataFormats/Common/interface/Handle.h"

#include "L1Trigger/TrackerTFP/interface/Demonstrator.h"
#include "L1Trigger/TrackFindingTracklet/interface/Setup.h"

#include <sstream>
#include <utility>
#include <numeric>

namespace trklet {

  /*! \class  trklet::Demonstrator
   *  \brief  calls questasim to simulate the f/w and compares the results with clock-and-bit-accurate emulation.
   *          At the end the number of passing events (not a single bit error) are reported.
   *  \author Thomas Schuh
   *  \date   2022, March
   */
  class Demonstrator : public edm::one::EDAnalyzer<edm::one::WatchRuns> {
  public:
    Demonstrator(const edm::ParameterSet& iConfig);
    void beginJob() override {}
    void beginRun(const edm::Run& iEvent, const edm::EventSetup& iSetup) override;
    void analyze(const edm::Event& iEvent, const edm::EventSetup& iSetup) override;
    void endRun(const edm::Run& iEvent, const edm::EventSetup& iSetup) override {}
    void endJob() override {}

  private:
    //
    void convert(const edm::Event& iEvent,
                 const edm::EDGetTokenT<tt::StreamsTrack>& tokenTracks,
                 const edm::EDGetTokenT<tt::StreamsStub>& tokenStubs,
                 std::vector<std::vector<tt::Frame>>& bits) const;
    //
    template <typename T>
    void convert(const T& collection, std::vector<std::vector<tt::Frame>>& bits) const;
    // ED input token of Tracks
    edm::EDGetTokenT<tt::StreamsStub> edGetTokenStubsIn_;
    edm::EDGetTokenT<tt::StreamsStub> edGetTokenStubsOut_;
    // ED input token of Stubs
    edm::EDGetTokenT<tt::StreamsTrack> edGetTokenTracksIn_;
    edm::EDGetTokenT<tt::StreamsTrack> edGetTokenTracksOut_;
    // Setup token
    edm::ESGetToken<Setup, trackerDTC::SetupRcd> esGetTokenSetup_;
    // Demonstrator token
    edm::ESGetToken<trackerTFP::Demonstrator, trackerDTC::SetupRcd> esGetTokenDemonstrator_;
    //
    const Setup* setup_ = nullptr;
    //
    trackerTFP::Demonstrator::Config iConfig_;
    //
    trackerTFP::Demonstrator demonstrator_;
    //
    int nEvents_ = 0;
  };

  Demonstrator::Demonstrator(const edm::ParameterSet& iConfig) {
    iConfig_.dirIPBB_ = iConfig.getParameter<std::string>("DirIPBB");
    iConfig_.runTime_ = iConfig.getParameter<double>("RunTime");
    iConfig_.linkMappingIn_ = iConfig.getParameter<std::vector<int>>("LinkMappingIn");
    iConfig_.linkMappingOut_ = iConfig.getParameter<std::vector<int>>("LinkMappingOut");
    // book in- and output ED products
    const std::string& labelIn = iConfig.getParameter<std::string>("LabelIn");
    const std::string& labelOut = iConfig.getParameter<std::string>("LabelOut");
    const std::string& branchStubs = iConfig.getParameter<std::string>("BranchStubs");
    const std::string& branchTracks = iConfig.getParameter<std::string>("BranchTracks");
    if (labelIn != "ProducerTQ" && labelIn != "ProducerTFP")
      edGetTokenStubsIn_ = consumes<tt::StreamsStub>(edm::InputTag(labelIn, branchStubs));
    if (labelOut != "ProducerTQ" && labelOut != "ProducerTFP")
      edGetTokenStubsOut_ = consumes<tt::StreamsStub>(edm::InputTag(labelOut, branchStubs));
    if (labelIn != "ProducerPP")
      edGetTokenTracksIn_ = consumes<tt::StreamsTrack>(edm::InputTag(labelIn, branchTracks));
    if (labelOut != "ProducerPP")
      edGetTokenTracksOut_ = consumes<tt::StreamsTrack>(edm::InputTag(labelOut, branchTracks));
    // book ES products
    esGetTokenSetup_ = esConsumes<edm::TransitionAction::BeginRun>();
    esGetTokenDemonstrator_ = esConsumes<edm::TransitionAction::BeginRun>();
  }

  void Demonstrator::beginRun(const edm::Run& iEvent, const edm::EventSetup& iSetup) {
    //
    setup_ = &iSetup.getData(esGetTokenSetup_);
    //
    demonstrator_ = trackerTFP::Demonstrator(iConfig_, setup_->dtc());
  }

  void Demonstrator::analyze(const edm::Event& iEvent, const edm::EventSetup& iSetup) {
    nEvents_++;
    std::vector<std::vector<tt::Frame>> input;
    std::vector<std::vector<tt::Frame>> output;
    convert(iEvent, edGetTokenTracksIn_, edGetTokenStubsIn_, input);
    convert(iEvent, edGetTokenTracksOut_, edGetTokenStubsOut_, output);
    if (!demonstrator_.analyze(input, output))
      throw cms::Exception("BitError.");
  }

  //
  void Demonstrator::convert(const edm::Event& iEvent,
                             const edm::EDGetTokenT<tt::StreamsTrack>& tokenTracks,
                             const edm::EDGetTokenT<tt::StreamsStub>& tokenStubs,
                             std::vector<std::vector<tt::Frame>>& bits) const {
    const bool tracks = !tokenTracks.isUninitialized();
    const bool stubs = !tokenStubs.isUninitialized();
    edm::Handle<tt::StreamsStub> handleStubs;
    edm::Handle<tt::StreamsTrack> handleTracks;
    int numChannelStubs(0);
    if (stubs) {
      iEvent.getByToken<tt::StreamsStub>(tokenStubs, handleStubs);
      numChannelStubs = handleStubs->size();
    }
    int numChannelTracks(0);
    if (tracks) {
      iEvent.getByToken<tt::StreamsTrack>(tokenTracks, handleTracks);
      numChannelTracks = handleTracks->size();
    }
    numChannelTracks /= setup_->sysNumRegion();
    numChannelStubs /= (setup_->sysNumRegion() * (tracks ? numChannelTracks : 1));
    bits.reserve(numChannelTracks + numChannelStubs);
    for (int region = 0; region < setup_->sysNumRegion(); region++) {
      if (tracks) {
        const int offsetTracks = region * numChannelTracks;
        for (int channelTracks = 0; channelTracks < numChannelTracks; channelTracks++) {
          int offsetStubs = (region * numChannelTracks + channelTracks) * numChannelStubs;
          if (tracks)
            convert(handleTracks->at(offsetTracks + channelTracks), bits);
          if (stubs) {
            for (int channelStubs = 0; channelStubs < numChannelStubs; channelStubs++)
              convert(handleStubs->at(offsetStubs + channelStubs), bits);
          }
        }
      } else {
        const int offsetStubs = region * numChannelStubs;
        for (int channelStubs = 0; channelStubs < numChannelStubs; channelStubs++)
          convert(handleStubs->at(offsetStubs + channelStubs), bits);
      }
    }
  }

  //
  template <typename T>
  void Demonstrator::convert(const T& collection, std::vector<std::vector<tt::Frame>>& bits) const {
    bits.emplace_back();
    std::vector<tt::Frame>& bvs = bits.back();
    bvs.reserve(collection.size());
    transform(collection.begin(), collection.end(), back_inserter(bvs), [](const auto& frame) { return frame.second; });
  }

}  // namespace trklet

DEFINE_FWK_MODULE(trklet::Demonstrator);
