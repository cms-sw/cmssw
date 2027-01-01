#include "Validation/MuonRPCDigis/interface/IRPCDigiValid.h"

#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/InputTag.h"

#include "DataFormats/GeometryCommonDetAlgo/interface/MeasurementPoint.h"
#include "DataFormats/GeometryVector/interface/GlobalPoint.h"
#include "DataFormats/GeometryVector/interface/LocalPoint.h"
#include "DataFormats/MuonDetId/interface/RPCDetId.h"
#include "DataFormats/RPCDigi/interface/IRPCDigiTime.h"
#include "Geometry/CommonTopologies/interface/StripTopology.h"

#include "CLHEP/Units/PhysicalConstants.h"
#include "CLHEP/Units/SystemOfUnits.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>
#include <fmt/format.h>

namespace {
  // iRPC TDC time = 25 ns * BX + 2.5 ns * SBX + 0.2 ns * fine (see IRPCDigiTime):
  // LR/HR times are multiples of 0.1 ns, their average of 0.05 ns
  constexpr double kTdcGrid = 0.1;
  // Signal speed used in IRPCDigiTime::coordinateY (0.66 c), in cm/ns
  const double kSignalSpeed = 0.66 * CLHEP::c_light * CLHEP::ns / CLHEP::cm;
  // Y = v * (tLR - tHR) / 2: multiples of about 0.99 cm
  const double kCoordinateYGrid = kSignalSpeed * kTdcGrid / 2.;
  constexpr int kMaxMultiplicity = 20;
  // In-time digis are in BX -1 and 0; with pileup they spread over several BX
  constexpr int kMaxBx = 10;
  constexpr int kWideBx = 6;  // range of the wide time histogram: BX -6 ... +6
  // TDC fields: 25 ns / 2.5 ns = 10 sub-BX per BX, 2.5 ns / 0.2 ns -> fine time 0 ... 12
  constexpr int kNSubBx = 10;
  constexpr int kNFineTime = 13;
}  // namespace

IRPCDigiValid::IRPCDigiValid(const edm::ParameterSet &ps) {
  simHitToken_ = consumes<edm::PSimHitContainer>(ps.getUntrackedParameter<edm::InputTag>("simHitTag"));
  irpcDigiToken_ = consumes<IRPCDigiCollection>(ps.getUntrackedParameter<edm::InputTag>("irpcDigiTag"));

  rpcGeomToken_ = esConsumes();
}

void IRPCDigiValid::fillDescriptions(edm::ConfigurationDescriptions &descriptions) {
  edm::ParameterSetDescription desc;
  desc.addUntracked<edm::InputTag>("irpcDigiTag", edm::InputTag("simMuonIRPCDigis"));
  desc.addUntracked<edm::InputTag>("simHitTag", edm::InputTag("g4SimHits", "MuonRPCHits"));
  descriptions.addWithDefaultLabel(desc);
}

void IRPCDigiValid::analyze(const edm::Event &event, const edm::EventSetup &eventSetup) {
  // Get the RPC Geometry
  auto rpcGeom = eventSetup.getHandle(rpcGeomToken_);

  const auto &simHits = event.get(simHitToken_);
  const auto &irpcDigis = event.get(irpcDigiToken_);

  // Loop over SimHits - only iRPC rolls (RE3/1, RE4/1)
  std::map<const RPCRoll *, std::vector<LocalPoint>> detToSimHitsMap;
  for (auto simIt = simHits.begin(); simIt != simHits.end(); ++simIt) {
    const RPCDetId rsid = simIt->detUnitId();
    const RPCRoll *roll = dynamic_cast<const RPCRoll *>(rpcGeom->roll(rsid));
    if (!roll)
      continue;

    // Only process iRPC rolls
    if (!roll->isIRPC())
      continue;

    detToSimHitsMap[roll].push_back(simIt->localPosition());

    const int region = rsid.region();
    const int disk = region * rsid.station();
    const GlobalPoint gp = roll->toGlobal(simIt->localPosition());

    auto match = hXY_Endcap_.find(disk);
    if (match != hXY_Endcap_.end())
      match->second->Fill(gp.x(), gp.y());
  }
  for (const auto &detToSimHits : detToSimHitsMap) {
    hNSimHitPerRoll_->Fill(std::min<int>(detToSimHits.second.size(), kMaxMultiplicity));
  }

  // Loop over IRPCDigis
  std::map<const RPCRoll *, std::vector<IRPCDigi>> detToDigisMap;
  for (auto detUnitIt = irpcDigis.begin(); detUnitIt != irpcDigis.end(); ++detUnitIt) {
    const RPCDetId rsid = (*detUnitIt).first;
    const RPCRoll *roll = dynamic_cast<const RPCRoll *>(rpcGeom->roll(rsid));
    if (!roll)
      continue;

    const int disk = rsid.region() * rsid.station();
    auto matchXY = hXY_Digi_Endcap_.find(disk);
    const StripTopology &topology = roll->specificTopology();

    const IRPCDigiCollection::Range &range = (*detUnitIt).second;

    for (auto digiIt = range.first; digiIt != range.second; ++digiIt) {
      // Strip profile
      hStripProf_->Fill(digiIt->strip());

      // Bunch crossing of the low and high radius FEB
      hBxDist_->Fill(digiIt->bxLR());
      hBxDistHR_->Fill(digiIt->bxHR());

      // TDC fields
      hSubBxLR_->Fill(digiIt->sbxLR());
      hSubBxHR_->Fill(digiIt->sbxHR());
      hFineTimeLR_->Fill(digiIt->fineLR());
      hFineTimeHR_->Fill(digiIt->fineHR());

      // iRPC timing
      IRPCDigiTime digiTime(*digiIt);
      hDigiTime_->Fill(digiTime.time());
      hDigiTimeWide_->Fill(digiTime.time());
      hDigiTimeLR_->Fill(digiTime.timeLR());
      hDigiTimeHR_->Fill(digiTime.timeHR());
      hDigiTimeDiff_->Fill(digiTime.timeLR() - digiTime.timeHR());

      // Coordinate Y from signal propagation
      const double digiY = digiTime.coordinateY();
      hCoordinateY_->Fill(digiY);

      // Digi position: strip centre at the y from timing
      if (matchXY != hXY_Digi_Endcap_.end()) {
        const MeasurementPoint mp(digiIt->strip() - 0.5, digiY / topology.stripLength());
        const GlobalPoint gp = roll->toGlobal(topology.localPosition(mp));
        matchXY->second->Fill(gp.x(), gp.y());
      }

      detToDigisMap[roll].push_back(*digiIt);
    }
  }
  for (const auto &detToDigis : detToDigisMap) {
    const auto &digis = detToDigis.second;
    const int nDigi = digis.size();
    hNDigiPerRoll_->Fill(std::min(nDigi, kMaxMultiplicity));

    // SimHit comparisons, only for nSimHit==1
    const auto roll = detToDigis.first;
    const auto detId = roll->id();
    auto simMatch = detToSimHitsMap.find(roll);
    if (simMatch == detToSimHitsMap.end())
      continue;

    const auto &rollSimHits = simMatch->second;
    if (rollSimHits.size() != 1)
      continue;
    const LocalPoint &simLp = rollSimHits[0];

    // Y from timing: all strips of one cluster share the same TDC values,
    // so one entry per roll
    IRPCDigiTime firstDigiTime(digis.front());
    const double digiY = firstDigiTime.coordinateY();
    hCoordinateYRes_->Fill(digiY - simLp.y());
    hCoordinateYVsSimHit_->Fill(simLp.y(), digiY);

    // Residual of x-position, only for nDigi==1.
    // Compare at the SimHit local y: iRPC strips are long and trapezoidal.
    if (nDigi != 1)
      continue;
    const double dStrip = (digis.front().strip() - 0.5) - roll->strip(simLp);
    const double dx = dStrip * roll->localPitch(simLp);
    hResStrip_->Fill(dStrip);
    hRes_->Fill(dx);

    const int disk = detId.region() * detId.station();
    auto matchDisk = hResEndcapDisks_.find(disk);
    if (matchDisk != hResEndcapDisks_.end())
      matchDisk->second->Fill(dx);
  }
}

void IRPCDigiValid::bookHistograms(DQMStore::IBooker &booker, edm::Run const &, edm::EventSetup const &) {
  booker.setCurrentFolder("RPCDigisV/IRPCDigis");

  // iRPC chambers are at R < 350 cm
  const double maxXY = 400;
  const int nbinsXY = 160;  // bin width: 5cm

  // XY plots - iRPC is in RE3 and RE4 only
  for (int disk : {-4, -3, 3, 4}) {
    const std::string meName = fmt::format("XY_Endcap_{}{:1d}", disk > 0 ? "p" : "m", std::abs(disk));
    const std::string meTitle = fmt::format("X-Y view of iRPC Endcap{:+1d};X (cm);Y (cm)", disk);
    hXY_Endcap_[disk] = booker.book2D(meName, meTitle, nbinsXY, -maxXY, maxXY, nbinsXY, -maxXY, maxXY);
    hXY_Endcap_[disk]->setOption("colz");

    const std::string meNameDigi = fmt::format("XY_Digi_Endcap_{}{:1d}", disk > 0 ? "p" : "m", std::abs(disk));
    const std::string meTitleDigi = fmt::format("X-Y view of iRPC digis Endcap{:+1d};X (cm);Y (cm)", disk);
    hXY_Digi_Endcap_[disk] = booker.book2D(meNameDigi, meTitleDigi, nbinsXY, -maxXY, maxXY, nbinsXY, -maxXY, maxXY);
    hXY_Digi_Endcap_[disk]->setOption("colz");
  }

  // Strip profile: one bin per strip, centred on the strip number
  hStripProf_ = booker.book1D("Strip_Profile", "iRPC Strip Profile;Strip Number", 100, 0.5, 100.5);

  // Bunch crossing: one bin per BX
  const int nbinsBx = 2 * kMaxBx + 1;
  hBxDist_ = booker.book1D(
      "Bunch_Crossing", "iRPC Bunch Crossing (low radius FEB);Bunch crossing", nbinsBx, -kMaxBx - 0.5, kMaxBx + 0.5);
  hBxDistHR_ = booker.book1D(
      "Bunch_Crossing_HR", "iRPC Bunch Crossing (high radius FEB);Bunch crossing", nbinsBx, -kMaxBx - 0.5, kMaxBx + 0.5);

  // TDC fields: one bin per value
  hSubBxLR_ = booker.book1D("SubBx_LR", "iRPC Sub-BX Low Radius;Sub-BX (2.5 ns)", kNSubBx, -0.5, kNSubBx - 0.5);
  hSubBxHR_ = booker.book1D("SubBx_HR", "iRPC Sub-BX High Radius;Sub-BX (2.5 ns)", kNSubBx, -0.5, kNSubBx - 0.5);
  hFineTimeLR_ =
      booker.book1D("FineTime_LR", "iRPC fine time Low Radius;Fine time (0.2 ns)", kNFineTime, -0.5, kNFineTime - 0.5);
  hFineTimeHR_ =
      booker.book1D("FineTime_HR", "iRPC fine time High Radius;Fine time (0.2 ns)", kNFineTime, -0.5, kNFineTime - 0.5);

  // iRPC timing and Y: bin width = integer number of TDC grid steps,
  // bin edges half-way between two possible values
  auto bookGrid = [&booker](const std::string &name, const std::string &title, double grid, int steps, int nbins) {
    const double width = steps * grid;
    const double low = -0.5 * nbins * width - 0.5 * grid;
    return booker.book1D(name, title, nbins, low, low + nbins * width);
  };
  // LR/HR: 1 ns bins (10 steps of 0.1 ns), -15 ... +15 ns
  hDigiTimeLR_ = bookGrid("DigiTimeLR", "iRPC Digi time Low Radius;Digi time (ns)", kTdcGrid, 10, 30);
  hDigiTimeHR_ = bookGrid("DigiTimeHR", "iRPC Digi time High Radius;Digi time (ns)", kTdcGrid, 10, 30);
  // LR+HR average: 0.5 ns bins (10 steps of 0.05 ns), -15 ... +15 ns
  hDigiTime_ = bookGrid("DigiTime", "iRPC Digi time (average LR+HR);Digi time (ns)", kTdcGrid / 2., 10, 60);
  // LR-HR: 1 ns bins (10 steps of 0.1 ns), -10 ... +10 ns
  hDigiTimeDiff_ = bookGrid("DigiTimeDiff", "iRPC time difference (LR-HR);#Delta t (ns)", kTdcGrid, 10, 20);
  // LR+HR average, all BX: 5 ns bins, bin edges half a grid step below the BX boundaries
  hDigiTimeWide_ = booker.book1D("DigiTime_Wide",
                                 "iRPC Digi time (average LR+HR), all BX;Digi time (ns)",
                                 5 * (2 * kWideBx + 1),
                                 -25. * kWideBx - kTdcGrid / 4.,
                                 25. * (kWideBx + 1) - kTdcGrid / 4.);

  // Coordinate Y: about 1.98 cm bins (2 steps of 0.99 cm), about -99 ... +99 cm
  hCoordinateY_ = bookGrid("CoordinateY", "iRPC Y coordinate from timing;Y (cm)", kCoordinateYGrid, 2, 100);
  hCoordinateYRes_ = booker.book1D(
      "CoordinateY_SimHit_Difference", "iRPC Y from timing - SimHit local y;#Delta y (cm)", 40, -10., 10.);
  // Y from timing vs SimHit local y: 2 cm bins in SimHit y, the CoordinateY binning in y from timing
  {
    const int nbinsY = 100;
    const double widthY = 2 * kCoordinateYGrid;
    const double lowY = -0.5 * nbinsY * widthY - 0.5 * kCoordinateYGrid;
    hCoordinateYVsSimHit_ = booker.book2D("CoordinateY_vs_SimHit",
                                          "iRPC Y from timing vs SimHit local y;SimHit local y (cm);Y from timing (cm)",
                                          100,
                                          -100.,
                                          100.,
                                          nbinsY,
                                          lowY,
                                          lowY + nbinsY * widthY);
    hCoordinateYVsSimHit_->setOption("colz");
  }

  // Multiplicity (last bin includes overflow)
  const int nbinsMult = kMaxMultiplicity + 1;
  hNSimHitPerRoll_ = booker.book1D(
      "NSimHitPerRoll", "SimHit multiplicity per Roll;Multiplicity", nbinsMult, -0.5, kMaxMultiplicity + 0.5);
  hNDigiPerRoll_ =
      booker.book1D("NDigiPerRoll", "Digi multiplicity per Roll;Multiplicity", nbinsMult, -0.5, kMaxMultiplicity + 0.5);

  // Residual of x-position, evaluated at the SimHit local y.
  // At most half a strip pitch for a single-strip digi (iRPC pitch: about 0.6 to 1.2 cm).
  const double maxRes = 1;
  const int nbinsRes = 50;  // bin width: 0.4mm
  hRes_ = booker.book1D("Digi_SimHit_Difference", "Digi-SimHit difference;dx (cm)", nbinsRes, -maxRes, maxRes);
  hResStrip_ =
      booker.book1D("Digi_SimHit_StripDifference", "Digi-SimHit difference in strip units;#Delta strip", 80, -2, 2);

  // iRPC only in RE3 and RE4
  for (int disk : {-4, -3, 3, 4}) {
    const std::string meName = fmt::format("Residual_Endcap_Disk_{}{:1d}", disk > 0 ? "p" : "m", std::abs(disk));
    const std::string meTitle = fmt::format("Residual of iRPC Endcap Disk{:+1d};dx (cm)", disk);
    hResEndcapDisks_[disk] = booker.book1D(meName, meTitle, nbinsRes, -maxRes, maxRes);
  }
}

DEFINE_FWK_MODULE(IRPCDigiValid);
