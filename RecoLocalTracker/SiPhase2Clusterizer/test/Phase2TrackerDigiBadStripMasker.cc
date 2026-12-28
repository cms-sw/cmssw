/*
 * Validation helper: removes the outer tracker digis that sit on bad strips.
 *
 * With the bad strip simulation enabled (KillModules and DeadModules_DB), the Phase-2
 * digitizer zeroes the signal of every channel listed in SiPhase2OuterTrackerBadStripRcd
 * as the last step before the threshold, without drawing random numbers. Dropping those
 * digis from an unmasked collection with the same payload therefore gives exactly the
 * masked digis, while the unmasked collection stays available as a reference.
 */

#include "CondFormats/DataRecord/interface/SiPhase2OuterTrackerCondDataRecords.h"
#include "CondFormats/SiStripObjects/interface/SiStripBadStrip.h"
#include "DataFormats/Common/interface/DetSetVector.h"
#include "DataFormats/Phase2TrackerDigi/interface/Phase2TrackerDigi.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/EventSetup.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Framework/interface/global/EDProducer.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/InputTag.h"

#include <algorithm>
#include <utility>
#include <vector>

class Phase2TrackerDigiBadStripMasker : public edm::global::EDProducer<> {
public:
  explicit Phase2TrackerDigiBadStripMasker(const edm::ParameterSet& conf);
  void produce(edm::StreamID, edm::Event& event, const edm::EventSetup& eventSetup) const override;
  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);

private:
  using DigiDetSet = edm::DetSet<Phase2TrackerDigi>;

  const edm::EDGetTokenT<edm::DetSetVector<Phase2TrackerDigi>> digiToken_;
  const edm::ESGetToken<SiStripBadStrip, SiPhase2OuterTrackerBadStripRcd> badStripToken_;
  const edm::EDPutTokenT<edm::DetSetVector<Phase2TrackerDigi>> putToken_;
};

Phase2TrackerDigiBadStripMasker::Phase2TrackerDigiBadStripMasker(const edm::ParameterSet& conf)
    : digiToken_(consumes(conf.getParameter<edm::InputTag>("src"))),
      badStripToken_(esConsumes()),
      putToken_(produces()) {}

void Phase2TrackerDigiBadStripMasker::produce(edm::StreamID,
                                              edm::Event& event,
                                              const edm::EventSetup& eventSetup) const {
  const auto& digis = event.get(digiToken_);
  const auto& badStrips = eventSetup.getData(badStripToken_);

  std::vector<DigiDetSet> output;
  output.reserve(digis.size());
  unsigned int nIn = 0, nOut = 0;

  for (const auto& detSet : digis) {
    nIn += detSet.size();
    const SiStripBadStrip::Range range = badStrips.getRange(detSet.detId());

    // No bad strips on this module (inner tracker, PS macro-pixels, clean strip sensors)
    if (range.first == range.second) {
      output.push_back(detSet);
      nOut += detSet.size();
      continue;
    }

    // Bad strip blocks as half-open packed channel intervals [first, first + range),
    // ordered by first channel since a DB payload need not be
    std::vector<std::pair<unsigned int, unsigned int>> masked;
    masked.reserve(range.second - range.first);
    for (auto it = range.first; it != range.second; ++it) {
      const auto decoded = badStrips.decodePhase2(*it);
      masked.emplace_back(decoded.firstStrip, decoded.firstStrip + decoded.range);
    }
    std::sort(masked.begin(), masked.end());

    // The single pass below needs the digis ordered by channel too. The digitizer fills
    // them that way; fall back to an ordered copy otherwise.
    const auto byChannel = [](const Phase2TrackerDigi& one, const Phase2TrackerDigi& other) {
      return one.channel() < other.channel();
    };
    std::vector<Phase2TrackerDigi> orderedCopy;
    const std::vector<Phase2TrackerDigi>* input = &detSet.data;
    if (!std::is_sorted(detSet.begin(), detSet.end(), byChannel)) {
      orderedCopy = detSet.data;
      std::sort(orderedCopy.begin(), orderedCopy.end(), byChannel);
      input = &orderedCopy;
    }

    DigiDetSet& outDetSet = output.emplace_back(detSet.detId());
    outDetSet.reserve(input->size());

    auto block = masked.cbegin();
    for (const auto& digi : *input) {
      // channel() strips the over threshold bit, leaving the packed row | column << 10
      const unsigned int channel = digi.channel();
      while (block != masked.cend() && block->second <= channel)
        ++block;
      if (block != masked.cend() && channel >= block->first)
        continue;  // on a bad strip
      outDetSet.push_back(digi);
    }
    nOut += outDetSet.size();
  }

  edm::LogInfo("Phase2TrackerDigiBadStripMasker") << "kept " << nOut << " of " << nIn << " digis";

  // The input is already ordered by detId, so the output is too
  event.emplace(putToken_, output, true);
}

void Phase2TrackerDigiBadStripMasker::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  desc.add<edm::InputTag>("src", edm::InputTag("mix", "Tracker"));
  descriptions.add("phase2TrackerDigiBadStripMasker", desc);
}

DEFINE_FWK_MODULE(Phase2TrackerDigiBadStripMasker);
