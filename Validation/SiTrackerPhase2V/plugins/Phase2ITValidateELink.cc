// -*- C++ -*-
// Package:    Validation/SiTrackerPhase2V
// Class:      Phase2ITValidateELink
// Description: Validate the per-elink occupancy DQM
//
// Author: Lacey Dishman, Sihyun Jeon (Boston University)
// Written: August 2026

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "CondFormats/DataRecord/interface/TrackerDetToDTCELinkCablingMapRcd.h"
#include "CondFormats/SiPhase2TrackerObjects/interface/TrackerDetToDTCELinkCablingMap.h"
#include "DataFormats/Common/interface/DetSetVectorNew.h"
#include "DataFormats/Common/interface/Handle.h"
#include "DataFormats/DetId/interface/DetId.h"
#include "DataFormats/Phase2TrackerDigi/interface/Phase2ITAuroraBitStream.h"
#include "DataFormats/TrackerCommon/interface/TrackerTopology.h"
#include "DQM/SiTrackerPhase2/interface/TrackerPhase2DQMUtil.h"
#include "DQMServices/Core/interface/DQMEDAnalyzer.h"
#include "DQMServices/Core/interface/DQMStore.h"
#include "DQMServices/Core/interface/MonitorElement.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/EventSetup.h"
#include "FWCore/Framework/interface/Frameworkfwd.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/ESGetToken.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "FWCore/Utilities/interface/TransitionAction.h"
#include "Geometry/Records/interface/TrackerDigiGeometryRecord.h"
#include "Geometry/Records/interface/TrackerTopologyRcd.h"
#include "Geometry/TrackerGeometryBuilder/interface/TrackerGeometry.h"

namespace {
  using Section = TrackerDetToDTCELinkCablingMap::Section;

  // Barrel layers and endcap rings, in the order of the section axes
  const std::vector<std::string> kSectionLabels = {"TBPX_L1",
                                                   "TBPX_L2",
                                                   "TBPX_L3",
                                                   "TBPX_L4",
                                                   "TFPX_R1",
                                                   "TFPX_R2",
                                                   "TFPX_R3",
                                                   "TFPX_R4",
                                                   "TEPX_R1",
                                                   "TEPX_R2",
                                                   "TEPX_R3",
                                                   "TEPX_R4",
                                                   "TEPX_R5"};

  // Index in kSectionLabels, -1 if the module is in none of them
  int sectionIndexOf(const TrackerDetToDTCELinkCablingMap::ModuleInfo& info) {
    std::string label;
    switch (static_cast<Section>(info.section)) {
      case Section::TBPX:
        label = "TBPX_L" + std::to_string(info.layer);
        break;
      case Section::TFPX:
        label = "TFPX_R" + std::to_string(info.ring);
        break;
      case Section::TEPX:
        label = "TEPX_R" + std::to_string(info.ring);
        break;
      default:
        return -1;
    }
    const auto it = std::find(kSectionLabels.begin(), kSectionLabels.end(), label);
    return it != kSectionLabels.end() ? std::distance(kSectionLabels.begin(), it) : -1;
  }
}  // namespace

class Phase2ITValidateELink : public DQMEDAnalyzer {
public:
  explicit Phase2ITValidateELink(const edm::ParameterSet& iConfig);
  ~Phase2ITValidateELink() override = default;
  void dqmBeginRun(const edm::Run& iRun, const edm::EventSetup& iSetup) override;
  void analyze(const edm::Event& iEvent, const edm::EventSetup& iSetup) override;
  void bookHistograms(DQMStore::IBooker& ibooker, edm::Run const& iRun, edm::EventSetup const& iSetup) override;
  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);

private:
  // Booked per region of the detector
  struct ELinkMEs {
    MonitorElement* occupancy = nullptr;
    MonitorElement* occupancyMap = nullptr;  // Only for a whole barrel layer or endcap ring
  };

  // Where the ELinks of one module are filled
  struct ModuleSlot {
    double scale = 1.;
    int index = 0;            // X in the module map
    int quadrant = 0;         // index in quadrants_
    int indexInQuadrant = 0;  // X in the module map of the quadrant
    int subType = 0;          // index in subTypes_
    int section = -1;         // index in kSectionLabels
    int firstELink = 0;       // X of the first ELink in the map of the section
    int nELinks = 0;
    std::vector<const ELinkMEs*> regionMEs;  // from the whole tracker down to the layer or ring
  };

  void bookLayerHistos(DQMStore::IBooker& ibooker, uint32_t det_id, ModuleSlot& slot);

  const edm::ParameterSet config_;
  const edm::EDGetTokenT<edmNew::DetSetVector<Phase2ITAuroraBitStream>> auroraToken_;
  const edm::ESGetToken<TrackerDetToDTCELinkCablingMap, TrackerDetToDTCELinkCablingMapRcd> cablingMapToken_;
  const edm::ESGetToken<TrackerGeometry, TrackerDigiGeometryRecord> geomToken_;
  const edm::ESGetToken<TrackerTopology, TrackerTopologyRcd> topoToken_;

  const double scaleTBPX_;
  const double scaleTFPX_;
  const double scaleTEPX_;
  const double trigger_rate_;
  const double elink_bandwidth_;
  const std::string topFolder_;

  const TrackerDetToDTCELinkCablingMap* cablingMap_ = nullptr;
  const TrackerGeometry* tkGeom_ = nullptr;
  const TrackerTopology* tTopo_ = nullptr;

  std::map<uint32_t, ModuleSlot> moduleSlots_;  // by detId
  std::vector<int> quadrants_;                  // DTC 11..19 -> 1, 21..29 -> 2, 31..39 -> 3, 41..49 -> 4
  std::vector<int> subTypes_;
  std::vector<int> nModulesPerQuadrant_;
  std::vector<std::vector<int>> nELinksPerSection_;  // [section][quadrant]

  std::map<int, ELinkMEs> layerMEs_;    // by phase2tkutil::getNumericHistoId
  std::map<int, ELinkMEs> sectionMEs_;  // by section

  // One entry per NE stream group (one Aurora frame), NOT PER EVENT
  MonitorElement* me_nStreamGroups_ = nullptr;

  // Module index vs ELink index, the index running over all modules or within the quadrant
  MonitorElement* me_elinkOccupancyMap_ = nullptr;
  std::vector<MonitorElement*> mes_elinkOccupancyMapQuad_;

  // Cross-region overviews
  MonitorElement* me_elinkOccupancyBySection_ = nullptr;
  MonitorElement* me_elinkOccupancyVsSection_ = nullptr;
  MonitorElement* me_elinkOccupancyBySubType_ = nullptr;
  MonitorElement* me_elinkOccupancyVsSubType_ = nullptr;
  std::vector<MonitorElement*> mes_elinkOccupancyPerSubType_;
};

Phase2ITValidateELink::Phase2ITValidateELink(const edm::ParameterSet& iConfig)
    : config_(iConfig),
      auroraToken_(consumes<edmNew::DetSetVector<Phase2ITAuroraBitStream>>(
          iConfig.getParameter<edm::InputTag>("auroraBitStream"))),
      cablingMapToken_(esConsumes<TrackerDetToDTCELinkCablingMap,
                                  TrackerDetToDTCELinkCablingMapRcd,
                                  edm::TransitionAction::BeginRun>()),
      geomToken_(esConsumes<TrackerGeometry, TrackerDigiGeometryRecord, edm::TransitionAction::BeginRun>()),
      topoToken_(esConsumes<TrackerTopology, TrackerTopologyRcd, edm::TransitionAction::BeginRun>()),
      scaleTBPX_(iConfig.getUntrackedParameter<double>("scaleTBPX", 1)),
      scaleTFPX_(iConfig.getUntrackedParameter<double>("scaleTFPX", 1)),
      scaleTEPX_(iConfig.getUntrackedParameter<double>("scaleTEPX", 1)),
      trigger_rate_(iConfig.getUntrackedParameter<double>("trigger_rate", 750.0e3)),
      elink_bandwidth_(iConfig.getUntrackedParameter<double>("elink_bandwidth", 1.28e9)),
      topFolder_(iConfig.getParameter<std::string>("TopFolderName")) {
  edm::LogInfo("Phase2ITValidateELink") << ">>> Construct Phase2ITValidateELink";
}

void Phase2ITValidateELink::dqmBeginRun(const edm::Run&, const edm::EventSetup& iSetup) {
  cablingMap_ = &iSetup.getData(cablingMapToken_);
  tkGeom_ = &iSetup.getData(geomToken_);
  tTopo_ = &iSetup.getData(topoToken_);

  auto quadrantOf = [this](uint32_t detId) -> int {
    return cablingMap_->detIdToDTCELinkId(detId).first->second.dtc_id() / 10;
  };

  std::set<uint32_t> detIds;
  std::set<int> quadrants, subTypes;
  for (uint32_t detId : cablingMap_->getKnownDetIds()) {
    if (!cablingMap_->hasModuleInfo(detId))
      continue;
    detIds.insert(detId);
    quadrants.insert(quadrantOf(detId));
    subTypes.insert(cablingMap_->getModuleInfo(detId).subtype);
  }
  quadrants_.assign(quadrants.begin(), quadrants.end());
  subTypes_.assign(subTypes.begin(), subTypes.end());

  moduleSlots_.clear();
  nModulesPerQuadrant_.assign(quadrants_.size(), 0);
  nELinksPerSection_.assign(kSectionLabels.size(), std::vector<int>(quadrants_.size(), 0));
  for (uint32_t detId : detIds) {
    const auto& info = cablingMap_->getModuleInfo(detId);
    const auto section = static_cast<Section>(info.section);

    ModuleSlot slot;
    slot.scale = (section == Section::TBPX)   ? scaleTBPX_
                 : (section == Section::TFPX) ? scaleTFPX_
                 : (section == Section::TEPX) ? scaleTEPX_
                                              : 1.0;
    slot.index = moduleSlots_.size();
    slot.quadrant = std::distance(quadrants.begin(), quadrants.find(quadrantOf(detId)));
    slot.indexInQuadrant = nModulesPerQuadrant_[slot.quadrant]++;
    slot.subType = std::distance(subTypes.begin(), subTypes.find(info.subtype));
    slot.section = sectionIndexOf(info);
    if (slot.section >= 0) {
      int& nELinks = nELinksPerSection_[slot.section][slot.quadrant];
      slot.firstELink = nELinks;
      slot.nELinks = std::max<int>(1, info.nElinks);
      nELinks += slot.nELinks;
    }
    moduleSlots_.emplace(detId, slot);
  }
}

void Phase2ITValidateELink::bookHistograms(DQMStore::IBooker& ibooker, edm::Run const&, edm::EventSetup const&) {
  ibooker.cd();
  ibooker.setCurrentFolder(topFolder_);

  me_nStreamGroups_ = phase2tkutil::book1DFromPSet(config_.getParameter<edm::ParameterSet>("nStreamGroups"), ibooker);

  // Module maps, 1 bin per module
  edm::ParameterSet mapParams = config_.getParameter<edm::ParameterSet>("eLinkOccupancyMap");
  mapParams.addParameter<int32_t>("NxBins", moduleSlots_.size());
  mapParams.addParameter<double>("xmax", moduleSlots_.size() - 0.5);
  me_elinkOccupancyMap_ = phase2tkutil::bookProfile2DFromPSet(mapParams, ibooker);
  if (me_elinkOccupancyMap_)
    me_elinkOccupancyMap_->getTH1()->SetStats(false);

  mes_elinkOccupancyMapQuad_.assign(quadrants_.size(), nullptr);
  for (size_t i = 0; i < quadrants_.size(); ++i) {
    const std::string q = "Q" + std::to_string(quadrants_[i]);
    mapParams.addParameter<std::string>("name", "eLinkOccupancyMap_" + q);
    mapParams.addParameter<std::string>(
        "title", "Mean ELink Occupancy, " + q + ";Module Index in " + q + ";ELink Index;<Occupancy>");
    mapParams.addParameter<int32_t>("NxBins", nModulesPerQuadrant_[i]);
    mapParams.addParameter<double>("xmax", nModulesPerQuadrant_[i] - 0.5);
    mes_elinkOccupancyMapQuad_[i] = phase2tkutil::bookProfile2DFromPSet(mapParams, ibooker);
    if (mes_elinkOccupancyMapQuad_[i])
      mes_elinkOccupancyMapQuad_[i]->getTH1()->SetStats(false);
  }

  // Overviews, 1 bin per section or subtype
  edm::ParameterSet bySubTypeParams = config_.getParameter<edm::ParameterSet>("eLinkOccupancyBySubType");
  edm::ParameterSet vsSubTypeParams = config_.getParameter<edm::ParameterSet>("eLinkOccupancyVsSubType");
  for (edm::ParameterSet* params : {&bySubTypeParams, &vsSubTypeParams}) {
    params->addParameter<int32_t>("NxBins", subTypes_.size());
    params->addParameter<double>("xmax", subTypes_.size() - 0.5);
  }
  me_elinkOccupancyBySection_ =
      phase2tkutil::bookProfile1DFromPSet(config_.getParameter<edm::ParameterSet>("eLinkOccupancyBySection"), ibooker);
  me_elinkOccupancyVsSection_ =
      phase2tkutil::book2DFromPSet(config_.getParameter<edm::ParameterSet>("eLinkOccupancyVsSection"), ibooker);
  me_elinkOccupancyBySubType_ = phase2tkutil::bookProfile1DFromPSet(bySubTypeParams, ibooker);
  me_elinkOccupancyVsSubType_ = phase2tkutil::book2DFromPSet(vsSubTypeParams, ibooker);

  // <occupancy> with across-event RMS error bars
  const double occMax = config_.getParameter<edm::ParameterSet>("eLinkOccupancy").getParameter<double>("xmax");
  for (MonitorElement* me : {me_elinkOccupancyBySection_, me_elinkOccupancyBySubType_}) {
    if (me) {
      me->getTH1()->SetMinimum(0);
      me->getTH1()->SetMaximum(occMax);
    }
  }
  for (MonitorElement* me : {me_elinkOccupancyVsSection_, me_elinkOccupancyVsSubType_}) {
    if (me) {
      me->getTH1()->SetStats(false);
      me->getTH1()->SetOption("COLZ");
    }
  }

  // Label section axes (TBPX_L1.., TFPX_R1.., TEPX_R1..) and subtype axes (subtype IDs)
  for (size_t i = 0; i < kSectionLabels.size(); ++i) {
    for (MonitorElement* me : {me_elinkOccupancyBySection_, me_elinkOccupancyVsSection_}) {
      if (me)
        me->setBinLabel(i + 1, kSectionLabels[i], 1);
    }
  }
  for (size_t i = 0; i < subTypes_.size(); ++i) {
    for (MonitorElement* me : {me_elinkOccupancyBySubType_, me_elinkOccupancyVsSubType_}) {
      if (me)
        me->setBinLabel(i + 1, std::to_string(subTypes_[i]), 1);
    }
  }

  edm::LogInfo("Phase2ITValidateELink") << "subtypes found: " << subTypes_.size();
  edm::ParameterSet subTypeParams = config_.getParameter<edm::ParameterSet>("eLinkOccupancyPerSubType");
  mes_elinkOccupancyPerSubType_.assign(subTypes_.size(), nullptr);
  for (size_t i = 0; i < subTypes_.size(); ++i) {
    const std::string subType = std::to_string(subTypes_[i]);
    subTypeParams.addParameter<std::string>("name", "eLinkOccupancyPerSubType_" + subType);
    mes_elinkOccupancyPerSubType_[i] = phase2tkutil::book1DFromPSet(subTypeParams, ibooker, subType);
  }

  // Now book layer wise histos
  layerMEs_.clear();
  sectionMEs_.clear();
  for (auto& [detId, slot] : moduleSlots_)
    bookLayerHistos(ibooker, detId, slot);
}

void Phase2ITValidateELink::bookLayerHistos(DQMStore::IBooker& ibooker, uint32_t det_id, ModuleSlot& slot) {
  const float phi = tkGeom_->idToDet(det_id)->surface().toGlobal(Local2DPoint(0, 0)).phi();
  const bool isBarrel = DetId(det_id).subdetId() == PixelSubdetector::PixelBarrel;

  for (int depth = phase2tkutil::WHOLE_TK; depth <= phase2tkutil::LAYER; depth++) {
    // Skip booking for barrel det_ids in endcap-only depths
    if (isBarrel && (depth == phase2tkutil::ENDCAP_RING || depth == phase2tkutil::ENDCAP_WHEEL))
      continue;

    auto [it, isNew] = layerMEs_.try_emplace(phase2tkutil::getNumericHistoId(det_id, tTopo_, phi, depth));
    if (isNew) {
      ibooker.setCurrentFolder(topFolder_ + "/" + phase2tkutil::getHistoId(det_id, tTopo_, phi, depth, false));
      it->second.occupancy = phase2tkutil::book1DFromPSet(config_.getParameter<edm::ParameterSet>("eLinkOccupancy"),
                                                          ibooker,
                                                          phase2tkutil::getHistoId(det_id, tTopo_, phi, depth, true));
    }
    slot.regionMEs.push_back(&it->second);
  }

  if (slot.section < 0)
    return;

  // Whole barrel layer or endcap ring, all shells together: in the SUBSTRUCTURE folder
  auto [it, isNew] = sectionMEs_.try_emplace(slot.section);
  if (isNew) {
    const auto& info = cablingMap_->getModuleInfo(det_id);
    const std::string layer = isBarrel ? "Layer" : "Ring";
    const std::string number = std::to_string(isBarrel ? info.layer : info.ring);
    const std::string prettyName =
        phase2tkutil::getHistoId(det_id, tTopo_, phi, phase2tkutil::SUBSTRUCTURE, true) + layer + number;
    ibooker.setCurrentFolder(topFolder_ + "/" +
                             phase2tkutil::getHistoId(det_id, tTopo_, phi, phase2tkutil::SUBSTRUCTURE, false));

    edm::ParameterSet occupancyParams = config_.getParameter<edm::ParameterSet>("eLinkOccupancy");
    occupancyParams.addParameter<std::string>("name", "eLinkOccupancy_" + layer + "_" + number);
    it->second.occupancy = phase2tkutil::book1DFromPSet(occupancyParams, ibooker, prettyName);

    // Y = quadrant, X = elinks of each module in the quadrant
    const std::vector<int>& nELinks = nELinksPerSection_[slot.section];
    const int nX = *std::max_element(nELinks.begin(), nELinks.end());
    edm::ParameterSet mapParams = config_.getParameter<edm::ParameterSet>("eLinkOccupancyMapPerSection");
    mapParams.addParameter<std::string>("name", "eLinkOccupancyMap_" + layer + "_" + number);
    mapParams.addParameter<int32_t>("NxBins", nX);
    mapParams.addParameter<double>("xmax", nX - 0.5);
    mapParams.addParameter<int32_t>("NyBins", quadrants_.size());
    mapParams.addParameter<double>("ymax", quadrants_.size() - 0.5);
    MonitorElement* map = phase2tkutil::bookProfile2DFromPSet(mapParams, ibooker, prettyName);
    if (map) {
      map->getTH1()->SetStats(false);
      map->getTH1()->SetOption("COLZ");
      map->getTH1()->SetMinimum(0);
      map->getTH1()->SetMaximum(occupancyParams.getParameter<double>("xmax"));
      for (size_t i = 0; i < quadrants_.size(); ++i)
        map->setBinLabel(i + 1, "Q" + std::to_string(quadrants_[i]), 2);
    }
    it->second.occupancyMap = map;
  }
  slot.regionMEs.push_back(&it->second);
}

void Phase2ITValidateELink::analyze(const edm::Event& iEvent, const edm::EventSetup&) {
  edm::Handle<edmNew::DetSetVector<Phase2ITAuroraBitStream>> handle;
  iEvent.getByToken(auroraToken_, handle);
  if (!handle.isValid() || handle->empty())
    return;

  if (me_nStreamGroups_)
    me_nStreamGroups_->Fill(0.5);

  for (const auto& detset : *handle) {
    const auto slotIt = moduleSlots_.find(detset.id());
    if (slotIt == moduleSlots_.end())
      continue;
    const ModuleSlot& slot = slotIt->second;

    for (const auto& aurora : detset) {  // aurora = one ELink
      const int elinkIdx = aurora.get_elinkId();
      const int ne = aurora.get_eventsPerStream();  // this is per-elink, not per-stream

      double elinkBits = 0.;
      for (const auto& stream : aurora.get_auroraStreams()) {
        const int bits = static_cast<int>(stream.size());
        elinkBits += bits;
      }

      const double elinkBitsPerEvent = (ne > 0) ? elinkBits / ne : elinkBits;
      const double occupancy = ((elinkBitsPerEvent * trigger_rate_) / (elink_bandwidth_)) * slot.scale;

      for (const ELinkMEs* mes : slot.regionMEs) {
        if (mes->occupancy)
          mes->occupancy->Fill(occupancy);
        if (mes->occupancyMap && elinkIdx >= 0 && elinkIdx < slot.nELinks)
          mes->occupancyMap->Fill(slot.firstELink + elinkIdx, slot.quadrant, occupancy);
      }

      if (me_elinkOccupancyMap_)
        me_elinkOccupancyMap_->Fill(slot.index, elinkIdx, occupancy);
      if (auto* me = mes_elinkOccupancyMapQuad_[slot.quadrant])
        me->Fill(slot.indexInQuadrant, elinkIdx, occupancy);

      if (slot.section >= 0) {
        if (me_elinkOccupancyBySection_)
          me_elinkOccupancyBySection_->Fill(slot.section, occupancy);
        if (me_elinkOccupancyVsSection_)
          me_elinkOccupancyVsSection_->Fill(slot.section, occupancy);
      }

      if (me_elinkOccupancyBySubType_)
        me_elinkOccupancyBySubType_->Fill(slot.subType, occupancy);
      if (me_elinkOccupancyVsSubType_)
        me_elinkOccupancyVsSubType_->Fill(slot.subType, occupancy);
      if (auto* me = mes_elinkOccupancyPerSubType_[slot.subType])
        me->Fill(occupancy);
    }
  }
}

void Phase2ITValidateELink::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  desc.add<edm::InputTag>("auroraBitStream", edm::InputTag("BitStreamToAuroraProducer"));
  desc.addUntracked<double>("scaleTBPX", 1);
  desc.addUntracked<double>("scaleTFPX", 1);
  desc.addUntracked<double>("scaleTEPX", 1);
  desc.addUntracked<double>("trigger_rate", 750.0e3);
  desc.addUntracked<double>("elink_bandwidth", 1.28e9);
  desc.add<std::string>("TopFolderName", "InnerTrackerV/ELink");
  phase2tkutil::add1DDesc(
      desc, "nStreamGroups", "nStreamGroups", "Processed NE stream groups", "", "Stream groups", 1, 0., 1.);

  // Per region histos
  phase2tkutil::add1DDesc(desc,
                          "eLinkOccupancy",
                          "eLinkOccupancy",
                          "Full Spectrum ELink Occupancy in {}",
                          "Occupancy",
                          "ELink entries per stream group",
                          80,
                          0.,
                          1.6);
  phase2tkutil::add1DDesc(desc,
                          "eLinkOccupancyPerSubType",
                          "eLinkOccupancyPerSubType",
                          "Full Spectrum ELink Occupancy, SubType {}",
                          "Occupancy",
                          "Per-event ELink entries",
                          80,
                          0.,
                          1.6);

  // Axes counting modules, ELinks, quadrants or subtypes are replaced at booking stage
  phase2tkutil::add2DDesc(desc,
                          "eLinkOccupancyMap",
                          "eLinkOccupancyMap",
                          "Mean ELink Occupancy",
                          "Module Index",
                          "ELink Index;<Occupancy>",
                          1,
                          -0.5,
                          0.5,
                          6,
                          -0.5,
                          5.5);
  phase2tkutil::add2DDesc(desc,
                          "eLinkOccupancyMapPerSection",
                          "eLinkOccupancyMap",
                          "Mean ELink Occupancy in {}",
                          "eLink Index",
                          "Quadrant;<Occupancy>",
                          1,
                          -0.5,
                          0.5,
                          1,
                          -0.5,
                          0.5);
  phase2tkutil::add2DDesc(desc,
                          "eLinkOccupancyVsSection",
                          "eLinkOccupancyVsSection",
                          "Full Spectrum ELink Occupancy",
                          "Section",
                          "Occupancy",
                          kSectionLabels.size(),
                          -0.5,
                          kSectionLabels.size() - 0.5,
                          80,
                          0.,
                          1.6);
  phase2tkutil::add2DDesc(desc,
                          "eLinkOccupancyVsSubType",
                          "eLinkOccupancyVsSubType",
                          "Full Spectrum ELink Occupancy",
                          "SubType",
                          "Occupancy",
                          1,
                          -0.5,
                          0.5,
                          80,
                          0.,
                          1.6);

  // 1DProfiles - 2D desc with NyBins = 0
  phase2tkutil::add2DDesc(desc,
                          "eLinkOccupancyBySection",
                          "eLinkOccupancyBySection",
                          "Mean ELink Occupancy Averaged Over Sections",
                          "Section",
                          "<Occupancy>",
                          kSectionLabels.size(),
                          -0.5,
                          kSectionLabels.size() - 0.5,
                          0,
                          0.,
                          0.);
  phase2tkutil::add2DDesc(desc,
                          "eLinkOccupancyBySubType",
                          "eLinkOccupancyBySubType",
                          "Mean ELink Occupancy Averaged Over SubTypes",
                          "SubType",
                          "<Occupancy>",
                          1,
                          -0.5,
                          0.5,
                          0,
                          0.,
                          0.);
  descriptions.add("Phase2ITValidateELink", desc);
}

DEFINE_FWK_MODULE(Phase2ITValidateELink);
