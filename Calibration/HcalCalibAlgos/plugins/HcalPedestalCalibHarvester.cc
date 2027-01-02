#include "Calibration/HcalCalibAlgos/plugins/HcalPedestalCalibHarvester.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <regex>
#include <utility>

#include "DQMServices/Core/interface/DQMStore.h"

#include "DataFormats/HcalDetId/interface/HcalDetId.h"

#include "FWCore/ServiceRegistry/interface/Service.h"
#include "CondCore/DBOutputService/interface/PoolDBOutputService.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"

#include "TProfile.h"

namespace {
  constexpr int kCapIds = 4;

  HcalSubdetector subdetFromName(std::string const& s) {
    if (s == "HB")
      return HcalBarrel;
    if (s == "HE")
      return HcalEndcap;
    if (s == "HF")
      return HcalForward;
    if (s == "HO")
      return HcalOuter;
    return HcalOther;
  }

  struct ChannelStats {
    HcalDetId did;
    std::array<float, kCapIds> mean{};
    std::array<float, kCapIds> rms{};
    std::array<bool, kCapIds> measured{};  // from the data of this channel
    std::array<bool, kCapIds> filled{};    // mean and rms are usable (measured or interpolated)
  };

  // Charge [fC] and local slope [fC/ADC] at a (fractional) ADC value, same linearisation as HcalDbService.
  std::pair<float, float> chargeAndSlope(HcalDbService const& dbService, DetId id, float adc, unsigned capId) {
    HcalQIECoder const* coder = dbService.getHcalCoder(id);
    HcalQIEShape const* shape = dbService.getHcalShape(coder);
    unsigned const x1 = static_cast<unsigned>(std::max(0.f, std::floor(adc)));
    float const y1 = coder->charge(*shape, x1, capId);
    float const slope = coder->charge(*shape, x1 + 1, capId) - y1;
    return {slope * (adc - x1) + y1, slope};
  }

  bool allFinite(std::array<float, kCapIds> const& values) {
    return std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); });
  }

  // Current pedestals of one channel, converted to fC if needed. False if the channel is not in the payload, or if
  // its values cannot be converted.
  bool referencePedestal(HcalPedestals const& reference,
                         HcalDbService const& dbService,
                         DetId id,
                         std::array<float, kCapIds>& values) {
    HcalPedestal const* item = reference.getValues(id, false);
    if (item == nullptr)
      return false;
    for (int capId = 0; capId < kCapIds; ++capId) {
      float const value = item->getValue(capId);
      values[capId] = reference.isADC() ? chargeAndSlope(dbService, id, value, capId).first : value;
    }
    return allFinite(values);
  }

  // Same for the widths. The pedestal (in ADC) is needed to know where to evaluate the ADC to fC slope.
  bool referenceWidth(HcalPedestalWidths const& reference,
                      HcalPedestals const& referencePedestals,
                      HcalDbService const& dbService,
                      DetId id,
                      std::array<float, kCapIds>& values) {
    HcalPedestalWidth const* item = reference.getValues(id, false);
    if (item == nullptr)
      return false;
    HcalPedestal const* pedestal = nullptr;
    if (reference.isADC()) {
      pedestal = referencePedestals.getValues(id, false);
      if (pedestal == nullptr || !referencePedestals.isADC())
        return false;
    }
    for (int capId = 0; capId < kCapIds; ++capId) {
      float const value = item->getWidth(capId);
      values[capId] = pedestal ? value * chargeAndSlope(dbService, id, pedestal->getValue(capId), capId).second : value;
    }
    return allFinite(values);
  }

  HcalPedestal makePedestal(DetId id, std::array<float, kCapIds> const& values) {
    return HcalPedestal(id.rawId(), values[0], values[1], values[2], values[3]);
  }

  // HcalPedestalWidth stores a full 4x4 capId covariance matrix; we only
  // measured per-capId variance (no cross-capId correlation), so only the
  // diagonal is filled - matches what the original standalone script wrote
  // to DPGfileWidth (zeros off-diagonal).
  HcalPedestalWidth makeWidth(DetId id, std::array<float, kCapIds> const& values) {
    HcalPedestalWidth item(id.rawId());
    for (int capId = 0; capId < kCapIds; ++capId)
      item.setSigma(capId, capId, values[capId] * values[capId]);  // getWidth() returns sqrt(sigma_ii)
    return item;
  }
}  // namespace

HcalPedestalCalibHarvester::HcalPedestalCalibHarvester(const edm::ParameterSet& iConfig)
    : DQMEDHarvester(iConfig),
      minEntriesPerCapId_(iConfig.getUntrackedParameter<double>("minEntriesPerCapId")),
      minMeasuredFraction_(iConfig.getUntrackedParameter<double>("minMeasuredFraction")),
      dqmDir_(iConfig.getUntrackedParameter<std::string>("dqmDir")),
      tokenTopology_(esConsumes<edm::TransitionAction::EndRun>()),
      tokenDbService_(esConsumes<edm::TransitionAction::EndRun>()),
      tokenRefPedestals_(esConsumes<edm::TransitionAction::EndRun>(
          edm::ESInputTag("", iConfig.getUntrackedParameter<std::string>("referenceLabel")))),
      tokenRefWidths_(esConsumes<edm::TransitionAction::EndRun>(
          edm::ESInputTag("", iConfig.getUntrackedParameter<std::string>("referenceLabel")))) {}

void HcalPedestalCalibHarvester::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  DQMEDHarvester::fillDescription(desc);
  desc.addUntracked<double>("minEntriesPerCapId", 10.);
  desc.addUntracked<double>("minMeasuredFraction", 0.3)
      ->setComment(
          "no payload is written if fewer than this fraction of the capIds of the booked channels is measured");
  desc.addUntracked<std::string>("dqmDir", "AlCaReco/HcalPedestalsPCL");
  desc.addUntracked<std::string>("referenceLabel", "withTopoEff")
      ->setComment(
          "EventSetup label of the current conditions, used for the channels without a measurement. What is measured "
          "here "
          "includes the SiPM dark current, i.e. these are effective pedestals ('withTopoEff'), not the plain ones "
          "('withTopo')");
  descriptions.add("hcalPedestalCalibHarvester", desc);
}

void HcalPedestalCalibHarvester::dqmEndRun(DQMStore::IBooker& iBooker,
                                           DQMStore::IGetter& iGetter,
                                           edm::Run const& iRun,
                                           edm::EventSetup const& iSetup) {
  std::map<uint32_t, ChannelStats> stats;
  unsigned int nMeasured = 0;
  unsigned int nAveraged = 0;

  static const std::regex nameRe(R"(pedestal_(HB|HE|HF|HO)_ieta(-?\d+)_iphi(\d+)_depth(\d+))");

  for (std::string const sub : {"HB", "HE", "HF", "HO"}) {
    for (MonitorElement* me : iGetter.getAllContents(dqmDir_ + "/" + sub)) {
      std::smatch m;
      std::string const& name = me->getName();
      if (!std::regex_match(name, m, nameRe))
        continue;

      ChannelStats cs;
      cs.did = HcalDetId(subdetFromName(m[1]), std::stoi(m[2]), std::stoi(m[3]), std::stoi(m[4]));

      TProfile const* profile = me->getTProfile();
      double sumEntries = 0.;
      double sumMean = 0.;
      double sumMean2 = 0.;
      for (int capId = 0; capId < kCapIds; ++capId) {
        int const bin = capId + 1;  // bin 1 == capId 0, given axis range (-0.5, 3.5) with 4 bins
        double const entries = profile->GetBinEntries(bin);
        if (entries >= minEntriesPerCapId_) {
          cs.mean[capId] = profile->GetBinContent(bin);
          cs.rms[capId] = profile->GetBinError(bin);  // booked with option "s": this is the spread
          cs.measured[capId] = true;
          cs.filled[capId] = true;
          ++nMeasured;
          sumEntries += entries;
          sumMean += entries * cs.mean[capId];
          sumMean2 += entries * (cs.rms[capId] * cs.rms[capId] + cs.mean[capId] * cs.mean[capId]);
        }
      }
      // HF reads three time samples at a fixed phase with respect to the orbit, so that one capId is never seen:
      // use all the entries of the other ones, as the original standalone script.
      if (sumEntries > 0.) {
        double const mean = sumMean / sumEntries;
        double const rms = std::sqrt(std::max(0., sumMean2 / sumEntries - mean * mean));
        for (int capId = 0; capId < kCapIds; ++capId) {
          if (!cs.measured[capId]) {
            cs.mean[capId] = mean;
            cs.rms[capId] = rms;
            cs.measured[capId] = true;
            cs.filled[capId] = true;
            ++nAveraged;
          }
        }
      }
      stats[cs.did.rawId()] = cs;
    }
  }

  // Typically a run without HCAL pedestal events: do not produce a payload made only of old conditions.
  if (stats.empty() || nMeasured < minMeasuredFraction_ * kCapIds * stats.size()) {
    edm::LogWarning("HcalPedestalCalibHarvester") << "Only " << nMeasured << " capIds measured for " << stats.size()
                                                  << " channels in run " << iRun.run() << ": payload not written";
    return;
  }

  // Interpolate the channels missing enough statistics from eta/phi neighbours (+/-1),
  // same fallback as the original standalone pedestal-extraction script.
  unsigned int nInterpolated = 0;
  for (auto& [rawId, cs] : stats) {
    for (int capId = 0; capId < kCapIds; ++capId) {
      if (cs.measured[capId])
        continue;
      double sumMean = 0.;
      double sumRms = 0.;
      int n = 0;
      for (int deta = -1; deta <= 1; ++deta) {
        for (int dphi = -1; dphi <= 1; ++dphi) {
          if (deta == 0 && dphi == 0)
            continue;
          int neta = cs.did.ieta() + deta;
          int nphi = cs.did.iphi() + dphi;
          if (neta == 0)
            neta = (cs.did.ieta() > 0) ? -1 : 1;
          if (nphi == 0)
            nphi = 72;
          if (nphi == 73)
            nphi = 1;
          HcalDetId neighbor(cs.did.subdet(), neta, nphi, cs.did.depth());
          auto it = stats.find(neighbor.rawId());
          if (it != stats.end() && it->second.measured[capId]) {
            sumMean += it->second.mean[capId];
            sumRms += it->second.rms[capId];
            ++n;
          }
        }
      }
      if (n > 0) {
        cs.mean[capId] = sumMean / n;
        cs.rms[capId] = sumRms / n;
        cs.filled[capId] = true;
        ++nInterpolated;
        edm::LogInfo("HcalPedestalCalibHarvester")
            << "Interpolated capId " << capId << " for channel " << cs.did << " from " << n << " neighbours";
      }
    }
  }

  HcalTopology const& topology = iSetup.getData(tokenTopology_);
  HcalDbService const& dbService = iSetup.getData(tokenDbService_);
  HcalPedestals const& refPedestals = iSetup.getData(tokenRefPedestals_);
  HcalPedestalWidths const& refWidths = iSetup.getData(tokenRefWidths_);

  HcalPedestals pedestals(&topology, false);  // false: values are in fC
  HcalPedestalWidths widths(&topology, false);

  // Start from the current conditions, so that the payload is complete also for what is never
  // measured here (e.g. ZDC and calibration channels) ...
  std::array<float, kCapIds> values;
  for (DetId const& id : refPedestals.getAllChannels()) {
    if (referencePedestal(refPedestals, dbService, id, values))
      pedestals.addValues(makePedestal(id, values));
  }
  for (DetId const& id : refWidths.getAllChannels()) {
    if (referenceWidth(refWidths, refPedestals, dbService, id, values))
      widths.addValues(makeWidth(id, values));
  }

  // ... and overwrite the channels for which there is new information.
  unsigned int nReference = 0;
  for (auto& [rawId, cs] : stats) {
    unsigned int const nMissing = std::count(cs.filled.begin(), cs.filled.end(), false);
    if (nMissing > 0) {
      nReference += nMissing;
      std::array<float, kCapIds> oldMean, oldRms;
      if (!referencePedestal(refPedestals, dbService, cs.did, oldMean) ||
          !referenceWidth(refWidths, refPedestals, dbService, cs.did, oldRms)) {
        // never write a made-up value: the channel keeps whatever the current conditions have
        edm::LogWarning("HcalPedestalCalibHarvester")
            << "No statistics, no neighbours and no current conditions for channel " << cs.did;
        continue;
      }
      for (int capId = 0; capId < kCapIds; ++capId) {
        if (!cs.filled[capId]) {
          cs.mean[capId] = oldMean[capId];
          cs.rms[capId] = oldRms[capId];
        }
      }
    }
    pedestals.addValues(makePedestal(cs.did, cs.mean));
    widths.addValues(makeWidth(cs.did, cs.rms));
  }

  edm::LogPrint("HcalPedestalCalibHarvester")
      << "Run " << iRun.run() << ": " << stats.size() << " channels, capIds measured: " << nMeasured
      << ", from the other capIds of the channel: " << nAveraged << ", interpolated from neighbours: " << nInterpolated
      << ", without new information: " << nReference;

  edm::Service<cond::service::PoolDBOutputService> dbOutput;
  if (dbOutput.isAvailable()) {
    dbOutput->writeOneIOV(pedestals, iRun.run(), "HcalPedestalsRcd");
    dbOutput->writeOneIOV(widths, iRun.run(), "HcalPedestalWidthsRcd");
  } else {
    edm::LogError("HcalPedestalCalibHarvester") << "PoolDBOutputService not available - payload not written";
  }
}

DEFINE_FWK_MODULE(HcalPedestalCalibHarvester);
