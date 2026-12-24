// Runs TICLCandidateValidator on the event of TICLCandidateValidatorTestProducer and checks the entries of the
// monitor elements that the test event fills.

#include <string>
#include <vector>

#include "DQMServices/Core/interface/DQMGlobalEDAnalyzer.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "Validation/HGCalValidation/interface/TICLCandidateValidator.h"

class TICLCandidateValidatorTestAnalyzer : public DQMGlobalEDAnalyzer<TICLCandidateValidatorHistograms> {
public:
  explicit TICLCandidateValidatorTestAnalyzer(edm::ParameterSet const& config)
      : simTrackstersCPToken_(consumes(config.getParameter<edm::InputTag>("simTrackstersCP"))),
        validator_(consumes<std::vector<TICLCandidate>>(config.getParameter<edm::InputTag>("candidates")),
                   consumes<std::vector<TICLCandidate>>(config.getParameter<edm::InputTag>("simCandidates")),
                   consumes<std::vector<reco::Track>>(config.getParameter<edm::InputTag>("recoTracks")),
                   consumes<std::vector<ticl::Trackster>>(config.getParameter<edm::InputTag>("tracksters")),
                   consumes<ticl::TracksterToTracksterMap>(config.getParameter<edm::InputTag>("recoToSim")),
                   consumes<ticl::TracksterToTracksterMap>(config.getParameter<edm::InputTag>("simToReco"))),
        cutTk_(config.getParameter<std::string>("cutTk")) {}

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
    edm::ParameterSetDescription desc;
    desc.add<edm::InputTag>("candidates", edm::InputTag("testEvent"));
    desc.add<edm::InputTag>("simCandidates", edm::InputTag("testEvent", "sim"));
    desc.add<edm::InputTag>("recoTracks", edm::InputTag("testEvent"));
    desc.add<edm::InputTag>("tracksters", edm::InputTag("testEvent"));
    desc.add<edm::InputTag>("simTrackstersCP", edm::InputTag("testEvent", "simFromCPs"));
    desc.add<edm::InputTag>("recoToSim", edm::InputTag("testEvent", "recoToSim"));
    desc.add<edm::InputTag>("simToReco", edm::InputTag("testEvent", "simToReco"));
    desc.add<std::string>("cutTk", "pt > 1.");
    descriptions.addWithDefaultLabel(desc);
  }

private:
  void bookHistograms(DQMStore::IBooker& ibook,
                      edm::Run const&,
                      edm::EventSetup const&,
                      TICLCandidateValidatorHistograms& histograms) const override {
    ibook.setCurrentFolder("TICLCandidateValidatorTest");
    validator_.bookCandidatesHistos(ibook, histograms, "TICLCandidateValidatorTest");
  }

  void dqmAnalyze(edm::Event const& event,
                  edm::EventSetup const&,
                  TICLCandidateValidatorHistograms const& histograms) const override {
    validator_.fillCandidateHistos(event, histograms, event.getHandle(simTrackstersCPToken_), cutTk_);

    // The test event has one charged pion and one photon, each matched to its sim candidate, and one charged pion
    // whose trackster is in the second product. Index 2 is the charged hadron, index 0 the photon.
    check("candidates with trackster not validated", histograms.h_candidate_raw_energy_notValidated, 1);
    check("charged hadron fake denominator", histograms.h_den_fake_chg_energy_candidate[2], 1);
    check("charged hadron track numerator", histograms.h_num_chg_energy_candidate_track[2], 1);
    check("charged hadron energy numerator", histograms.h_num_chg_energy_candidate_energy[2], 1);
    check("charged hadron track fake", histograms.h_num_fake_chg_energy_candidate_track[2], 0);
    check("photon fake denominator", histograms.h_den_fake_neut_energy_candidate[0], 1);
    check("photon PID numerator", histograms.h_num_neut_energy_candidate_pdgId[0], 1);
  }

  void check(std::string const& name, dqm::reco::MonitorElement const* me, int expected) const {
    if (me->getEntries() != expected)
      throw cms::Exception("TestFailure") << name << ": " << me->getEntries() << " entries, expected " << expected;
  }

  const edm::EDGetTokenT<ticl::TracksterCollection> simTrackstersCPToken_;
  const TICLCandidateValidator validator_;
  const StringCutObjectSelector<reco::Track> cutTk_;
};

DEFINE_FWK_MODULE(TICLCandidateValidatorTestAnalyzer);
