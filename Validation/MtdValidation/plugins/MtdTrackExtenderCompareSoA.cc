// MtdTrackExtenderCompareSoA: compares the results of TrackExtenderWithMTDPortable on two backends (the
// accelerator and the serial CPU backend, alpakaValidationMTD), track by track:
// - the number of input tracks;
// - whether the track has an MTD time on each backend (2x2 table);
// - for the tracks with a time on both: whether the same BTL and ETL hits were chosen, and the differences
//   (accelerator - serial) of the time, path length, TOF, t0, beta and chi2 values.

#include <array>
#include <string>
#include <string_view>

#include "DQMServices/Core/interface/DQMEDAnalyzer.h"
#include "DQMServices/Core/interface/DQMStore.h"
#include "DataFormats/MtdTrackExtenderSoA/interface/MtdTrackExtenderHostCollection.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/EDGetToken.h"
#include "FWCore/Utilities/interface/InputTag.h"

class MtdTrackExtenderCompareSoA : public DQMEDAnalyzer {
public:
  explicit MtdTrackExtenderCompareSoA(edm::ParameterSet const& config);

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);

private:
  void bookHistograms(DQMStore::IBooker& booker, edm::Run const& run, edm::EventSetup const& setup) override;
  void analyze(edm::Event const& event, edm::EventSetup const& setup) override;

  using ConstView = reco::MtdTrackExtenderHostCollection::ConstView;
  using Getter = float (*)(ConstView const&, int32_t);

  // a compared float column: name in the DQM folder, axis title, half-range of the difference histogram
  struct Quantity {
    std::string_view name;
    std::string_view title;
    float range;
    Getter value;
  };
  static constexpr int kNumQuantities = 15;
  static std::array<Quantity, kNumQuantities> const kQuantities;
  static constexpr int kNumDifferenceBins = 100;
  // the hit comparisons: BTL, inner ETL, outer ETL
  static constexpr int kNumHits = 3;

  edm::EDGetTokenT<reco::MtdTrackExtenderHostCollection> const deviceToken_;
  edm::EDGetTokenT<reco::MtdTrackExtenderHostCollection> const serialToken_;
  std::string const folder_;

  MonitorElement* numTracksDifference_ = nullptr;
  MonitorElement* timed_ = nullptr;
  MonitorElement* sameHit_ = nullptr;
  std::array<MonitorElement*, kNumQuantities> differences_{};
};

std::array<MtdTrackExtenderCompareSoA::Quantity,
           MtdTrackExtenderCompareSoA::kNumQuantities> const MtdTrackExtenderCompareSoA::kQuantities = {{
    {"tmtd", "#Delta t_{MTD} [ns]", 1e-4f, [](ConstView const& view, int32_t i) { return view[i].tmtd(); }},
    {"sigmatmtd",
     "#Delta #sigma(t_{MTD}) [ns]",
     1e-4f,
     [](ConstView const& view, int32_t i) { return view[i].sigmatmtd(); }},
    {"pathLength",
     "#Delta path length [cm]",
     1e-2f,
     [](ConstView const& view, int32_t i) { return view[i].pathLength(); }},
    {"tofPi", "#Delta TOF(#pi) [ns]", 1e-4f, [](ConstView const& view, int32_t i) { return view[i].tofPi(); }},
    {"tofK", "#Delta TOF(K) [ns]", 1e-4f, [](ConstView const& view, int32_t i) { return view[i].tofK(); }},
    {"tofP", "#Delta TOF(p) [ns]", 1e-4f, [](ConstView const& view, int32_t i) { return view[i].tofP(); }},
    {"sigmaTofP",
     "#Delta #sigma(TOF(p)) [ns]",
     1e-4f,
     [](ConstView const& view, int32_t i) { return view[i].sigmaTofP(); }},
    {"t0", "#Delta t_{0} [ns]", 1e-4f, [](ConstView const& view, int32_t i) { return view[i].t0(); }},
    {"sigmat0", "#Delta #sigma(t_{0}) [ns]", 1e-4f, [](ConstView const& view, int32_t i) { return view[i].sigmat0(); }},
    {"beta", "#Delta #beta", 1e-5f, [](ConstView const& view, int32_t i) { return view[i].beta(); }},
    {"mtdPosZ", "#Delta z_{MTD} [cm]", 1e-3f, [](ConstView const& view, int32_t i) { return view[i].mtdPosZ(); }},
    {"btlChi2", "#Delta BTL #chi^{2}", 1e-2f, [](ConstView const& view, int32_t i) { return view[i].btlChi2(); }},
    {"btlTimeChi2",
     "#Delta BTL time #chi^{2}",
     1e-2f,
     [](ConstView const& view, int32_t i) { return view[i].btlTimeChi2(); }},
    {"etlChi2", "#Delta ETL #chi^{2}", 1e-2f, [](ConstView const& view, int32_t i) { return view[i].etlChi2(); }},
    {"etlTimeChi2",
     "#Delta ETL time #chi^{2}",
     1e-2f,
     [](ConstView const& view, int32_t i) { return view[i].etlTimeChi2(); }},
}};

MtdTrackExtenderCompareSoA::MtdTrackExtenderCompareSoA(edm::ParameterSet const& config)
    : deviceToken_(consumes(config.getParameter<edm::InputTag>("src"))),
      serialToken_(consumes(config.getParameter<edm::InputTag>("srcSerial"))),
      folder_(config.getParameter<std::string>("topFolderName")) {}

void MtdTrackExtenderCompareSoA::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  desc.add<edm::InputTag>("src", edm::InputTag("trackExtenderWithMTDSoA"));
  desc.add<edm::InputTag>("srcSerial", edm::InputTag("trackExtenderWithMTDSoASerialSync"));
  desc.add<std::string>("topFolderName", "MTD/TrackExtenderPortable/DeviceVsSerial");
  descriptions.addWithDefaultLabel(desc);
}

void MtdTrackExtenderCompareSoA::bookHistograms(DQMStore::IBooker& booker, edm::Run const&, edm::EventSetup const&) {
  booker.cd();
  booker.setCurrentFolder(folder_);
  numTracksDifference_ = booker.book1D(
      "NumTracksDifference", "Number of tracks, accelerator - serial;#Delta N_{tracks};events", 11, -5.5, 5.5);
  timed_ = booker.book2D("Timed",
                         "Track with an MTD time;serial backend (0: no, 1: yes);accelerator (0: no, 1: yes)",
                         2,
                         -0.5,
                         1.5,
                         2,
                         -0.5,
                         1.5);
  sameHit_ = booker.book2D("SameHit",
                           "Chosen MTD hit, tracks with a time on both backends;;same hit (0: no, 1: yes)",
                           kNumHits,
                           -0.5,
                           kNumHits - 0.5,
                           2,
                           -0.5,
                           1.5);
  sameHit_->setBinLabel(1, "BTL", 1);
  sameHit_->setBinLabel(2, "ETL inner", 1);
  sameHit_->setBinLabel(3, "ETL outer", 1);
  for (int iquantity = 0; iquantity < kNumQuantities; ++iquantity) {
    auto const& quantity = kQuantities[iquantity];
    std::string const name(quantity.name);
    differences_[iquantity] = booker.book1D(
        name + "Difference",
        name + ", accelerator - serial, tracks with a time on both;" + std::string(quantity.title) + ";tracks",
        kNumDifferenceBins,
        -quantity.range,
        quantity.range);
  }
}

void MtdTrackExtenderCompareSoA::analyze(edm::Event const& event, edm::EventSetup const&) {
  auto const device = event.get(deviceToken_).const_view();
  auto const serial = event.get(serialToken_).const_view();
  int32_t const numDevice = device.metadata().size();
  int32_t const numSerial = serial.metadata().size();
  numTracksDifference_->Fill(numDevice - numSerial);
  if (numDevice != numSerial)
    return;
  for (int32_t itrack = 0; itrack < numDevice; ++itrack) {
    bool const timedDevice = device[itrack].timed();
    bool const timedSerial = serial[itrack].timed();
    timed_->Fill(timedSerial ? 1 : 0, timedDevice ? 1 : 0);
    if (!(timedDevice && timedSerial))
      continue;
    std::array<bool, kNumHits> const same = {{device[itrack].btlHit() == serial[itrack].btlHit(),
                                              device[itrack].etlHit1() == serial[itrack].etlHit1(),
                                              device[itrack].etlHit2() == serial[itrack].etlHit2()}};
    for (int ihit = 0; ihit < kNumHits; ++ihit)
      sameHit_->Fill(ihit, same[ihit] ? 1 : 0);
    for (int iquantity = 0; iquantity < kNumQuantities; ++iquantity) {
      auto const& quantity = kQuantities[iquantity];
      differences_[iquantity]->Fill(quantity.value(device, itrack) - quantity.value(serial, itrack));
    }
  }
}

DEFINE_FWK_MODULE(MtdTrackExtenderCompareSoA);
