// sytem include files
#include <iostream>
#include <fstream>
#include <sstream>

// user include files
#include "CalibFormats/SiStripObjects/interface/SiStripDetCabling.h"
#include "CalibFormats/SiStripObjects/interface/SiStripFecCabling.h"
#include "CalibFormats/SiStripObjects/interface/SiStripRegionCabling.h"
#include "CalibTracker/Records/interface/SiStripDetCablingRcd.h"
#include "CalibTracker/Records/interface/SiStripFecCablingRcd.h"
#include "CalibTracker/Records/interface/SiStripRegionCablingRcd.h"
#include "CondCore/DBOutputService/interface/PoolDBOutputService.h"
#include "CondFormats/DataRecord/interface/SiStripFedCablingRcd.h"
#include "CondFormats/SiStripObjects/interface/SiStripFedCabling.h"
#include "FWCore/Framework/interface/ESHandle.h"
#include "FWCore/Framework/interface/Run.h"
#include "FWCore/Framework/interface/one/EDAnalyzer.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ServiceRegistry/interface/Service.h"
#include "FWCore/Utilities/interface/Exception.h"

class SiStripFedCablingBuilder : public edm::one::EDAnalyzer<edm::one::WatchRuns> {
public:
  SiStripFedCablingBuilder(const edm::ParameterSet& iConfig);

  ~SiStripFedCablingBuilder() override = default;

  void beginRun(const edm::Run&, const edm::EventSetup&) override;
  void analyze(const edm::Event&, const edm::EventSetup&) override {}
  void endRun(const edm::Run&, const edm::EventSetup&) override {}

private:
  const bool printFecCabling_;
  const bool printDetCabling_;
  const bool printRegionCabling_;
  const edm::ESGetToken<SiStripFedCabling, SiStripFedCablingRcd> fedCablingToken_;
  const edm::ESGetToken<SiStripFecCabling, SiStripFecCablingRcd> fecCablingToken_;
  const edm::ESGetToken<SiStripDetCabling, SiStripDetCablingRcd> detCablingToken_;
  const edm::ESGetToken<SiStripRegionCabling, SiStripRegionCablingRcd> regionCablingToken_;
  const edm::ESGetToken<TrackerTopology, TrackerTopologyRcd> tTopoToken_;
};

// -----------------------------------------------------------------------------
//
SiStripFedCablingBuilder::SiStripFedCablingBuilder(const edm::ParameterSet& pset)
    : printFecCabling_(pset.getUntrackedParameter<bool>("PrintFecCabling", false)),
      printDetCabling_(pset.getUntrackedParameter<bool>("PrintDetCabling", false)),
      printRegionCabling_(pset.getUntrackedParameter<bool>("PrintRegionCabling", false)),
      fedCablingToken_(esConsumes<edm::TransitionAction::BeginRun>()),
      fecCablingToken_(esConsumes<edm::TransitionAction::BeginRun>()),
      detCablingToken_(esConsumes<edm::TransitionAction::BeginRun>()),
      regionCablingToken_(esConsumes<edm::TransitionAction::BeginRun>()),
      tTopoToken_(esConsumes<edm::TransitionAction::BeginRun>()) {}

// -----------------------------------------------------------------------------
//
void SiStripFedCablingBuilder::beginRun(const edm::Run& run, const edm::EventSetup& setup) {
  edm::LogInfo("SiStripFedCablingBuilder")
      << "... creating dummy SiStripFedCabling Data for Run " << run.run() << "\n " << std::endl;

  edm::LogVerbatim("SiStripFedCablingBuilder") << "[SiStripFedCablingBuilder::" << __func__ << "]"
                                               << " Retrieving FED cabling...";
  auto fed = setup.getHandle(fedCablingToken_);

  edm::LogVerbatim("SiStripFedCablingBuilder") << "[SiStripFedCablingBuilder::" << __func__ << "]"
                                               << " Retrieving FEC cabling...";
  auto fec = setup.getHandle(fecCablingToken_);

  edm::LogVerbatim("SiStripFedCablingBuilder") << "[SiStripFedCablingBuilder::" << __func__ << "]"
                                               << " Retrieving DET cabling...";
  auto det = setup.getHandle(detCablingToken_);

  edm::LogVerbatim("SiStripFedCablingBuilder") << "[SiStripFedCablingBuilder::" << __func__ << "]"
                                               << " Retrieving REGION cabling...";
  auto region = setup.getHandle(regionCablingToken_);

  if (!fed.isValid()) {
    edm::LogError("SiStripFedCablingBuilder") << " Invalid handle to FED cabling object: ";
    return;
  }

  const auto tTopo = &setup.getData(tTopoToken_);
  {
    std::stringstream ss;
    ss << "[SiStripFedCablingBuilder::" << __func__ << "]"
       << " VERBOSE DEBUG" << std::endl;
    fed->print(ss, tTopo);
    ss << std::endl;
    if (printFecCabling_ && fec.isValid()) {
      fec->print(ss);
    }
    ss << std::endl;
    if (printDetCabling_ && det.isValid()) {
      det->print(ss);
    }
    ss << std::endl;
    if (printRegionCabling_ && region.isValid()) {
      region->print(ss);
    }
    ss << std::endl;
    edm::LogVerbatim("SiStripFedCablingBuilder") << ss.str();
  }

  {
    std::stringstream ss;
    ss << "[SiStripFedCablingBuilder::" << __func__ << "]"
       << " TERSE DEBUG" << std::endl;
    fed->terse(ss);
    ss << std::endl;
    edm::LogVerbatim("SiStripFedCablingBuilder") << ss.str();
  }

  {
    std::stringstream ss;
    ss << "[SiStripFedCablingBuilder::" << __func__ << "]"
       << " SUMMARY DEBUG" << std::endl;
    fed->summary(ss, tTopo);
    ss << std::endl;
    edm::LogVerbatim("SiStripFedCablingBuilder") << ss.str();
  }

  edm::LogVerbatim("SiStripFedCablingBuilder") << "[SiStripFedCablingBuilder::" << __func__ << "]"
                                               << " Copying FED cabling...";
  SiStripFedCabling obj(*(fed.product()));

  //End now write sistripnoises data in DB
  edm::Service<cond::service::PoolDBOutputService> mydbservice;

  if (mydbservice.isAvailable()) {
    if (mydbservice->isNewTagRequest("SiStripFedCablingRcd")) {
      mydbservice->createOneIOV<SiStripFedCabling>(obj, mydbservice->beginOfTime(), "SiStripFedCablingRcd");
    } else {
      mydbservice->appendOneIOV<SiStripFedCabling>(obj, mydbservice->currentTime(), "SiStripFedCablingRcd");
    }
  } else {
    edm::LogError("SiStripFedCablingBuilder") << "Service is unavailable" << std::endl;
  }
}

#include "FWCore/PluginManager/interface/ModuleDef.h"
#include "FWCore/Framework/interface/MakerMacros.h"

DEFINE_FWK_MODULE(SiStripFedCablingBuilder);
