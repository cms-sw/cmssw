// -*- C++ -*-
// Package:    Validation/SiTrackerPhase2V
// Class:      Phase2ITValidateSLink
// Description: Validate the per-slink occupancy DQM
//
// Author: Lacey Dishman, Sihyun Jeon (Boston University)
// Written: August 2026

#include <string>
#include <vector>

#include "CondFormats/DataRecord/interface/TrackerDetToDTCELinkCablingMapRcd.h"
#include "CondFormats/SiPhase2TrackerObjects/interface/TrackerDetToDTCELinkCablingMap.h"
#include "DataFormats/Common/interface/Handle.h"
#include "DataFormats/FEDRawData/interface/RawDataBuffer.h"
#include "DQM/SiTrackerPhase2/interface/TrackerPhase2DQMUtil.h"
#include "DQMServices/Core/interface/DQMEDAnalyzer.h"
#include "DQMServices/Core/interface/DQMStore.h"
#include "DQMServices/Core/interface/MonitorElement.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/EventSetup.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/ESGetToken.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "FWCore/Utilities/interface/TransitionAction.h"

class Phase2ITValidateSLink : public DQMEDAnalyzer {
public:
  explicit Phase2ITValidateSLink(const edm::ParameterSet& iConfig);
  ~Phase2ITValidateSLink() override = default;
  void dqmBeginRun(const edm::Run& iRun, const edm::EventSetup& iSetup) override;
  void analyze(const edm::Event& iEvent, const edm::EventSetup& iSetup) override;
  void bookHistograms(DQMStore::IBooker& ibooker, edm::Run const& iRun, edm::EventSetup const& iSetup) override;
  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);

private:
  struct DTCMEs {
    MonitorElement* occupancy = nullptr;  // 1 bin per SLink, <occupancy> with across-event RMS error bars
    MonitorElement* spectrumOccupancy = nullptr;
    MonitorElement* dataSize = nullptr;  // per event, summed over the 16 SLinks of the DTC
  };

  void bookDTCHistos(DQMStore::IBooker& ibooker, double occMax);

  const edm::ParameterSet config_;
  const edm::EDGetTokenT<RawDataBuffer> rawDataToken_;
  const edm::ESGetToken<TrackerDetToDTCELinkCablingMap, TrackerDetToDTCELinkCablingMapRcd> cablingMapToken_;

  const double trigger_rate_;
  const double slink_bandwidth_;
  const std::string topFolder_;

  const TrackerDetToDTCELinkCablingMap* cablingMap_ = nullptr;

  // dtcIds_ / nDTCs_ are populated from the cabling map in dqmBeginRun
  int nDTCs_ = 36;
  static constexpr int nslinksPerDTC_ = 16;
  std::vector<int> dtcIds_;

  MonitorElement* me_nEvents_ = nullptr;  // event counter, used by the harvester for normalization
  MonitorElement* me_slinkOccupancy_ = nullptr;

  // Cross-DTC overview + 2D heatmap
  MonitorElement* me_slinkOccupancyByDTC_ = nullptr;
  MonitorElement* me_slinkOccupancyMap_ = nullptr;

  // Full spectrum occupancy per DTC
  MonitorElement* me_slinkOccupancyVsDTC_ = nullptr;

  std::vector<DTCMEs> dtcMEs_;
};

Phase2ITValidateSLink::Phase2ITValidateSLink(const edm::ParameterSet& iConfig)
    : config_(iConfig),
      rawDataToken_(consumes<RawDataBuffer>(iConfig.getParameter<edm::InputTag>("src"))),
      cablingMapToken_(esConsumes<TrackerDetToDTCELinkCablingMap,
                                  TrackerDetToDTCELinkCablingMapRcd,
                                  edm::TransitionAction::BeginRun>()),
      trigger_rate_(iConfig.getUntrackedParameter<double>("trigger_rate", 750.0e3)),
      slink_bandwidth_(iConfig.getUntrackedParameter<double>("slink_bandwidth", 25.0e9)),
      topFolder_(iConfig.getParameter<std::string>("TopFolderName")) {
  edm::LogInfo("Phase2ITValidateSLink") << ">>> Construct Phase2ITValidateSLink";
}

void Phase2ITValidateSLink::dqmBeginRun(const edm::Run&, const edm::EventSetup& iSetup) {
  cablingMap_ = &iSetup.getData(cablingMapToken_);

  auto known = cablingMap_->getKnownDTCIdsWithIndex();
  dtcIds_.assign(known.size(), 0);
  for (const auto& [idx, dtcId] : known)
    dtcIds_[idx] = dtcId;
  nDTCs_ = dtcIds_.size();
}

void Phase2ITValidateSLink::bookHistograms(DQMStore::IBooker& ibooker, edm::Run const&, edm::EventSetup const&) {
  ibooker.cd();
  ibooker.setCurrentFolder(topFolder_);

  me_nEvents_ = phase2tkutil::book1DFromPSet(config_.getParameter<edm::ParameterSet>("nEvents"), ibooker);

  const edm::ParameterSet occupancyParams = config_.getParameter<edm::ParameterSet>("slinkOccupancy");
  const double occMin = occupancyParams.getParameter<double>("xmin");
  const double occMax = occupancyParams.getParameter<double>("xmax");
  me_slinkOccupancy_ = phase2tkutil::book1DFromPSet(occupancyParams, ibooker);

  // Cross-DTC overviews, 1 bin per DTC
  edm::ParameterSet byDTCParams = config_.getParameter<edm::ParameterSet>("slinkOccupancyByDTC");
  edm::ParameterSet mapParams = config_.getParameter<edm::ParameterSet>("slinkOccupancyMap");
  edm::ParameterSet vsDTCParams = config_.getParameter<edm::ParameterSet>("slinkOccupancyVsDTC");
  for (edm::ParameterSet* params : {&byDTCParams, &mapParams, &vsDTCParams}) {
    params->addParameter<int32_t>("NxBins", nDTCs_);
    params->addParameter<double>("xmax", nDTCs_ - 0.5);
  }
  me_slinkOccupancyByDTC_ = phase2tkutil::bookProfile1DFromPSet(byDTCParams, ibooker);
  me_slinkOccupancyMap_ = phase2tkutil::bookProfile2DFromPSet(mapParams, ibooker, "", occMin, occMax);
  me_slinkOccupancyVsDTC_ = phase2tkutil::book2DFromPSet(vsDTCParams, ibooker);

  for (MonitorElement* me : {me_slinkOccupancyByDTC_, me_slinkOccupancyMap_}) {
    if (me) {
      me->getTH1()->SetMinimum(0);
      me->getTH1()->SetMaximum(occMax);
    }
  }
  for (MonitorElement* me : {me_slinkOccupancyMap_, me_slinkOccupancyVsDTC_}) {
    if (me) {
      me->getTH1()->SetStats(false);
      me->getTH1()->SetOption("COLZ");
    }
  }
  // Label DTC axes with the real DTC numbers (11-19, 21-29, ...) instead of index
  for (int i = 0; i < nDTCs_; ++i) {
    for (MonitorElement* me : {me_slinkOccupancyByDTC_, me_slinkOccupancyMap_, me_slinkOccupancyVsDTC_}) {
      if (me)
        me->setBinLabel(i + 1, std::to_string(dtcIds_[i]), 1);
    }
  }

  bookDTCHistos(ibooker, occMax);
}

void Phase2ITValidateSLink::bookDTCHistos(DQMStore::IBooker& ibooker, double occMax) {
  edm::ParameterSet occupancyParams = config_.getParameter<edm::ParameterSet>("slinkOccupancyPerDTC");
  edm::ParameterSet spectrumParams = config_.getParameter<edm::ParameterSet>("slinkSpectrumOccupancyPerDTC");
  edm::ParameterSet dataSizeParams = config_.getParameter<edm::ParameterSet>("dataSizePerDTC");

  dtcMEs_.clear();
  for (int dtcId : dtcIds_) {
    const std::string dtc = std::to_string(dtcId);
    occupancyParams.addParameter<std::string>("name", "slinkOccupancyPerDTC_" + dtc);
    spectrumParams.addParameter<std::string>("name", "slinkSpectrumOccupancyPerDTC_" + dtc);
    dataSizeParams.addParameter<std::string>("name", "dataSizePerDTC_" + dtc);

    DTCMEs local_mes;
    local_mes.occupancy = phase2tkutil::bookProfile1DFromPSet(occupancyParams, ibooker, dtc);
    if (local_mes.occupancy) {
      local_mes.occupancy->getTH1()->SetMinimum(0);
      local_mes.occupancy->getTH1()->SetMaximum(occMax);
    }
    local_mes.spectrumOccupancy = phase2tkutil::book1DFromPSet(spectrumParams, ibooker, dtc);
    local_mes.dataSize = phase2tkutil::book1DFromPSet(dataSizeParams, ibooker, dtc);
    dtcMEs_.push_back(local_mes);
  }
}

void Phase2ITValidateSLink::analyze(const edm::Event& iEvent, const edm::EventSetup&) {
  edm::Handle<RawDataBuffer> raw;
  iEvent.getByToken(rawDataToken_, raw);
  if (!raw.isValid())
    return;

  if (me_nEvents_)
    me_nEvents_->Fill(0.5);

  // Data size of this event per DTC, accumulated over its SLinks
  std::vector<double> dtcBits(nDTCs_, 0.);

  // fedId = dtcIndex * SLINKS_PER_DTC + slinkId.
  for (auto it = raw->map().cbegin(); it != raw->map().cend(); ++it) {
    const int fid = static_cast<int>(it->first);

    const int dtcIdx = fid / nslinksPerDTC_;
    const int slinkId = fid % nslinksPerDTC_;
    if (dtcIdx >= nDTCs_)
      continue;

    const double fragBits = static_cast<double>(raw->fragmentData(it).size()) * 8.0;
    const double occupancy = (fragBits * trigger_rate_) / slink_bandwidth_;

    const DTCMEs& local_mes = dtcMEs_[dtcIdx];
    if (me_slinkOccupancy_)
      me_slinkOccupancy_->Fill(occupancy);
    if (local_mes.occupancy)
      local_mes.occupancy->Fill(slinkId, occupancy);
    if (local_mes.spectrumOccupancy)
      local_mes.spectrumOccupancy->Fill(occupancy);
    if (me_slinkOccupancyByDTC_)
      me_slinkOccupancyByDTC_->Fill(dtcIdx, occupancy);
    if (me_slinkOccupancyMap_)
      me_slinkOccupancyMap_->Fill(dtcIdx, slinkId, occupancy);
    if (me_slinkOccupancyVsDTC_)
      me_slinkOccupancyVsDTC_->Fill(dtcIdx, occupancy);
    dtcBits[dtcIdx] += fragBits;
  }

  for (int i = 0; i < nDTCs_; ++i) {
    if (dtcBits[i] > 0. && dtcMEs_[i].dataSize)
      dtcMEs_[i].dataSize->Fill(dtcBits[i] / 1000.);  // bits -> kb
  }
}

void Phase2ITValidateSLink::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  desc.add<edm::InputTag>("src", edm::InputTag("BitStreamToRawProducer"));
  desc.addUntracked<double>("trigger_rate", 750.0e3);
  desc.addUntracked<double>("slink_bandwidth", 25.0e9);
  desc.add<std::string>("TopFolderName", "InnerTrackerV/SLink");
  phase2tkutil::add1DDesc(desc, "nEvents", "nEvents", "Processed events", "", "Events", 1, 0., 1.);
  phase2tkutil::add1DDesc(desc,
                          "slinkOccupancy",
                          "slinkOccupancy",
                          "Full Spectrum SLink Occupancy",
                          "Occupancy",
                          "Per-event SLink entries",
                          80,
                          0.,
                          1.6);
  phase2tkutil::add1DDesc(desc,
                          "slinkSpectrumOccupancyPerDTC",
                          "slinkSpectrumOccupancyPerDTC",
                          "Full Spectrum SLink Occupancy, DTC {}",
                          "Occupancy",
                          "Per-event SLink entries",
                          80,
                          0.,
                          1.6);
  phase2tkutil::add1DDesc(desc,
                          "dataSizePerDTC",
                          "dataSizePerDTC",
                          "Data Size per Event, DTC {}",
                          "data size [kb]",
                          "Events",
                          100,
                          0.,
                          800.);

  // DTC axes are replaced at booking stage with the DTCs of the cabling map
  phase2tkutil::add2DDesc(desc,
                          "slinkOccupancyMap",
                          "slinkOccupancyMap",
                          "Mean SLink Occupancy",
                          "DTC",
                          "SLink Index;<Occupancy>",
                          1,
                          -0.5,
                          0.5,
                          nslinksPerDTC_,
                          -0.5,
                          nslinksPerDTC_ - 0.5);
  phase2tkutil::add2DDesc(desc,
                          "slinkOccupancyVsDTC",
                          "slinkOccupancyVsDTC",
                          "Full Spectrum SLink Occupancy",
                          "DTC",
                          "Occupancy",
                          1,
                          -0.5,
                          0.5,
                          80,
                          0.,
                          1.6);

  // 1DProfiles - 2D desc with NyBins = 0
  phase2tkutil::add2DDesc(desc,
                          "slinkOccupancyByDTC",
                          "slinkOccupancyByDTC",
                          "Mean SLink Occupancy Averaged Over DTCs",
                          "DTC",
                          "<Occupancy>",
                          1,
                          -0.5,
                          0.5,
                          0,
                          0.,
                          1.6);
  phase2tkutil::add2DDesc(desc,
                          "slinkOccupancyPerDTC",
                          "slinkOccupancyPerDTC",
                          "Mean SLink Occupancy, DTC {}",
                          "SLink Index",
                          "<Occupancy>",
                          nslinksPerDTC_,
                          -0.5,
                          nslinksPerDTC_ - 0.5,
                          0,
                          0.,
                          1.6);
  descriptions.add("Phase2ITValidateSLink", desc);
}

DEFINE_FWK_MODULE(Phase2ITValidateSLink);
