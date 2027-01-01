#ifndef Validation_MuonRPCDigis_IRPCDigiValid_h
#define Validation_MuonRPCDigis_IRPCDigiValid_h

#include "DQMServices/Core/interface/DQMEDAnalyzer.h"
#include "DQMServices/Core/interface/DQMStore.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/EventSetup.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"

#include <map>

#include "DataFormats/RPCDigi/interface/IRPCDigiCollection.h"
#include "FWCore/Utilities/interface/EDGetToken.h"
#include "SimDataFormats/TrackingHit/interface/PSimHitContainer.h"

#include "Geometry/RPCGeometry/interface/RPCGeometry.h"
#include "Geometry/Records/interface/MuonGeometryRecord.h"

class IRPCDigiValid : public DQMEDAnalyzer {
public:
  IRPCDigiValid(const edm::ParameterSet &ps);
  ~IRPCDigiValid() override = default;

  static void fillDescriptions(edm::ConfigurationDescriptions &descriptions);

protected:
  void analyze(const edm::Event &e, const edm::EventSetup &c) override;
  void bookHistograms(DQMStore::IBooker &, edm::Run const &, edm::EventSetup const &) override;

private:
  // XY views (SimHit based; iRPC is endcap only: RE3/1, RE4/1)
  std::map<int, MonitorElement *> hXY_Endcap_;
  // XY views of the digis: x from the strip, y from the LR-HR time difference
  std::map<int, MonitorElement *> hXY_Digi_Endcap_;

  // Strip profile
  MonitorElement *hStripProf_;

  // Bunch crossing distributions
  MonitorElement *hBxDist_;    // low radius FEB
  MonitorElement *hBxDistHR_;  // high radius FEB

  // TDC fields (iRPC specific): sub-BX (2.5 ns) and fine time (0.2 ns) of both FEBs
  MonitorElement *hSubBxLR_, *hSubBxHR_;
  MonitorElement *hFineTimeLR_, *hFineTimeHR_;

  // Timing information (iRPC specific)
  MonitorElement *hDigiTime_;
  MonitorElement *hDigiTimeLR_;
  MonitorElement *hDigiTimeHR_;
  MonitorElement *hDigiTimeDiff_;  // LR-HR time difference
  MonitorElement *hDigiTimeWide_;  // average LR+HR, all BX, for out-of-time digis

  // Coordinate Y from timing (iRPC specific)
  MonitorElement *hCoordinateY_;
  MonitorElement *hCoordinateYRes_;       // Y from timing - SimHit local y
  MonitorElement *hCoordinateYVsSimHit_;  // Y from timing vs SimHit local y

  // Multiplicity plots
  MonitorElement *hNSimHitPerRoll_, *hNDigiPerRoll_;

  // Residual plots
  MonitorElement *hRes_;
  MonitorElement *hResStrip_;
  std::map<int, MonitorElement *> hResEndcapDisks_;

  // Tokens
  edm::EDGetTokenT<edm::PSimHitContainer> simHitToken_;
  edm::EDGetTokenT<IRPCDigiCollection> irpcDigiToken_;

  edm::ESGetToken<RPCGeometry, MuonGeometryRecord> rpcGeomToken_;
};

#endif
