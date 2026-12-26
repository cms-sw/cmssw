#include "L1Trigger/Phase2L1GMT/interface/L1TPhase2GMTBarrelStubProcessor.h"
#include <cmath>
#include <iostream>
#include <string>
#include <sstream>
#include <iomanip>
#include <ap_int.h>

L1TPhase2GMTBarrelStubProcessor::L1TPhase2GMTBarrelStubProcessor() : minPhiQuality_(0), minBX_(-3), maxBX_(3) {}

L1TPhase2GMTBarrelStubProcessor::L1TPhase2GMTBarrelStubProcessor(const edm::ParameterSet& iConfig)
    : minPhiQuality_(iConfig.getParameter<int>("minPhiQuality")),
      minBX_(iConfig.getParameter<int>("minBX")),
      maxBX_(iConfig.getParameter<int>("maxBX")),
      eta1_(iConfig.getParameter<std::vector<int> >("eta_1")),
      eta2_(iConfig.getParameter<std::vector<int> >("eta_2")),
      eta3_(iConfig.getParameter<std::vector<int> >("eta_3")),
      coarseEta1_(iConfig.getParameter<std::vector<int> >("coarseEta_1")),
      coarseEta2_(iConfig.getParameter<std::vector<int> >("coarseEta_2")),
      coarseEta3_(iConfig.getParameter<std::vector<int> >("coarseEta_3")),
      coarseEta4_(iConfig.getParameter<std::vector<int> >("coarseEta_4")),
      phiOffset_(iConfig.getParameter<std::vector<int> >("phiOffset")),
      phiBFactor_(iConfig.getParameter<int>("phiBDivider")),
      verbose_(iConfig.getParameter<int>("verbose")),
      phiLSB_(iConfig.getParameter<double>("phiLSB")),
      etaLSB_(iConfig.getParameter<double>("etaLSB")) {}

L1TPhase2GMTBarrelStubProcessor::~L1TPhase2GMTBarrelStubProcessor() {}

l1t::MuonStub L1TPhase2GMTBarrelStubProcessor::buildStub(const L1Phase2MuDTPhDigi& phiS,
                                                         const L1MuDTChambThDigi* etaS) {
  l1t::MuonStub stub = buildStubNoEta(phiS);

  //we do not yet have the full eta information in phase 2, so we will just use coarse eta for now
  /*
  //Now full eta
  int qeta1 = -16384;
  int qeta2 = -16384;
  int eta1 = -16384;
  int eta2 = -16384;

  bool hasEta = false;
  for (uint i = 0; i < 7; ++i) {
    if (etaS->position(i) == 0)
      continue;
    if (!hasEta) {
      hasEta = true;
      eta1 = calculateEta(i, etaS->whNum(), etaS->scNum(), etaS->stNum());

      if (etaS->quality(i) == 1)
        qeta1 = 2;
      else
        qeta1 = 1;
    } else {
      eta2 = calculateEta(i, etaS->whNum(), etaS->scNum(), etaS->stNum());
      if (etaS->quality(i) == 1)
        qeta2 = 2;
      else
        qeta2 = 1;
    }
  }

  if (qeta2 > 0) {  //both stubs->average
    stub.setEta(eta1, eta2, 3);
    stub.setOfflineQuantities(stub.offline_coord1(), stub.offline_coord2(), eta1 * etaLSB_, eta2 * etaLSB_);

  } else if (qeta1 > 0) {  //Good single stub
    stub.setEta(eta1, 0, 1);
    stub.setOfflineQuantities(stub.offline_coord1(), stub.offline_coord2(), eta1 * etaLSB_, 0.0);
  }
  */
  return stub;
}

l1t::MuonStub L1TPhase2GMTBarrelStubProcessor::buildStubNoEta(const L1Phase2MuDTPhDigi& phiS) {
  int wheel = phiS.whNum();
  int abswheel = std::fabs(phiS.whNum());
  int sign = wheel > 0 ? 1 : -1;
  int sector = phiS.scNum();
  int station = phiS.stNum();

  ap_uint<18> normalization0 = sector * ap_uint<15>(21845);
  ap_int<18> normalization1 = ap_int<18>(ap_int<17>(phiS.phi()) * ap_ufixed<8, 0>(0.3183));
  ap_int<18> kmtf_phi = ap_int<18>(normalization0 + normalization1);
  int phi = int(kmtf_phi);
  float globalPhi = phi * M_PI / (1 << 17);

  //  double globalPhi = (sector * 30) + phiS.phi() * 30. / 65535.;
  int tag = phiS.index();

  int bx = phiS.bxNum() - 20;
  int quality = phiS.quality();
  uint tfLayer = phiS.stNum() - 1;
  int eta = -16384;
  if (station == 1) {
    eta = coarseEta1_[abswheel];
  } else if (station == 2) {
    eta = coarseEta2_[abswheel];
  } else if (station == 3) {
    eta = coarseEta3_[abswheel];
  } else if (station == 4) {
    eta = coarseEta4_[abswheel];
  }

  //override!!!
  //  eta=abswheel;

  //Now full eta

  eta = eta * sign;
  l1t::MuonStub stub(wheel, sector, station, tfLayer, phi, phiS.phiBend(), tag, bx, quality, eta, 0, 0, 1);

  stub.setOfflineQuantities(globalPhi, float(phiS.phiBend() * 0.49e-3), eta * etaLSB_, 0.0);
  return stub;
}

l1t::MuonStub L1TPhase2GMTBarrelStubProcessor::buildStubwithZandkSlope(const L1Phase2MuDTExtPhiThetaPair& pairs) {
  const auto& phiS = pairs.phiDigi();
  static constexpr int ZCenterDigitizedPositive[] = {11730, 23327};
  static constexpr int ZCenterDigitizedNegative[] = {-11697, -23290};
  static constexpr int ZCenterDigitizedZero[] = {22};
  static constexpr float RadiusStationPhys[] = {445., 526., 635., 730.};
  int wheel = phiS.whNum();
  int abswheel = std::fabs(phiS.whNum());
  int sector = phiS.scNum();
  int station = phiS.stNum();

  ap_uint<18> normalization0 = sector * ap_uint<15>(21845);
  ap_int<18> normalization1 = ap_int<18>(ap_int<17>(phiS.phi()) * ap_ufixed<8, 0>(0.3183));
  ap_int<18> kmtf_phi = ap_int<18>(normalization0 + normalization1);
  int phi = int(kmtf_phi);
  float globalPhi = phi * M_PI / (1 << 17);

  //  double globalPhi = (sector * 30) + phiS.phi() * 30. / 65535.;
  int tag = phiS.index();

  int bx = phiS.bxNum() - 20;
  int quality = phiS.quality();
  uint tfLayer = phiS.stNum() - 1;

  // instantiate stub with eta1=0, eta2=0, etaQuality=0 values which eventually get written over with stub.setEta below.
  l1t::MuonStub stub(wheel, sector, station, tfLayer, phi, phiS.phiBend(), tag, bx, quality, 0, 0, 0, 1);

  //defining z, k, zPhys, kPhys for case where theta digi exists
  ap_int<16> z = pairs.thetaDigi().z();
  ap_int<16> k = pairs.thetaDigi().k();
  float zPhys = z * (1500. / (1 << 16));
  float kPhys = k * (2. / (1 << 16));

  //slight asymmetry in wheels w.r.t. the origin calls for different z_center values for case where no theta digi was matched
  //defining z_center adn k_center for when theta digi does NOT exist!!
  int z_centerDigi;
  if (wheel > 0) {
    z_centerDigi = ZCenterDigitizedPositive[abswheel - 1];
  } else if (wheel < 0) {
    z_centerDigi = ZCenterDigitizedNegative[abswheel - 1];
  } else {
    z_centerDigi = ZCenterDigitizedZero[0];
  }
  float z_centerPhys = z_centerDigi * (1500. / (1 << 16));
  float R_centerPhys = RadiusStationPhys[station - 1];
  float k_centerPhys = z_centerPhys / R_centerPhys;
  int k_centerDigi = k_centerPhys * ((1 << 16) / 2.);
  //very important
  //clamp to a signed 16-bit range. upstream z and kSlope were declared with keyword int from phi-theta digi matched pair dataformat
  //. this triggers only in wheels 1/2 wher k can exceed +/-1.0 for case of no theta digi!!!!!!!!!!!!!
  //point back as close to the origin as we can. fixed range of kSlope binds the value
  if (k_centerDigi > (1 << 15) - 1) {
    k_centerDigi = (1 << 15) - 1;
  }
  if (k_centerDigi < -(1 << 15)) {
    k_centerDigi = -(1 << 15);
  }
  // check if theta digi exists with non-default constructor quality --> use z, k with etaQuality=3 from theta digi.
  // if theta digi has no real data, use z_center and slope which points to origin with etaQuality=0..
  // stub set to etaQuality==3 if theta digi exists, 0 if not.
  if (pairs.thetaDigi().quality() >= 0) {
    stub.setEta(z, k, 3);
    stub.setOfflineQuantities(globalPhi, float(phiS.phiBend() * 0.49e-3), zPhys, kPhys);
  } else {
    stub.setEta(z_centerDigi, k_centerDigi, 0);
    stub.setOfflineQuantities(globalPhi, float(phiS.phiBend() * 0.49e-3), z_centerPhys, k_centerPhys);
  }
  return stub;
}

l1t::MuonStubCollection L1TPhase2GMTBarrelStubProcessor::makeStubs(
    const L1Phase2MuDTExtPhiThetaPairContainer* pairContainer) {
  l1t::MuonStubCollection out;
  for (int bx = minBX_; bx <= maxBX_; bx++) {
    std::ostringstream os;
    if (verbose_ == 2)
      os << "PATTERN ";
    for (const auto& pair : pairContainer->getContainer()) {
      const auto& phiDigi = pair.phiDigi();
      if ((phiDigi.bxNum() - 20) != bx)
        continue;
      if (phiDigi.quality() < minPhiQuality_)
        continue;

      if (verbose_ == 2) {
        ap_uint<64> wphi = ap_uint<17>(phiDigi.phi());
        ap_uint<64> wphib = ap_uint<13>(phiDigi.phiBend());
        ap_uint<64> wr1 = ap_uint<21>(0);
        ap_uint<64> wq = ap_uint<4>(phiDigi.quality());
        ap_uint<64> wr2 = ap_uint<9>(0);
        ap_uint<64> sN = 0;
        sN = sN | wphi;
        sN = sN | (wphib << 17);
        sN = sN | (wr1 << 30);
        sN = sN | (wq << 51);
        sN = sN | (wr2 << 55);
        os << std::setw(0) << std::dec << phiDigi.scNum() << " " << phiDigi.whNum() << " " << phiDigi.stNum() << " ";
        os << std::uppercase << std::setfill('0') << std::setw(16) << std::hex << uint64_t(sN) << " ";
      }
      out.push_back(buildStubwithZandkSlope(pair));
    }
    if (verbose_ == 2)
      edm::LogInfo("BarrelStub") << os.str() << std::endl;
  }

  if (verbose_) {
    edm::LogInfo("BarrelStub") << "Barrel Stubs";
    for (const auto& stub : out)
      edm::LogInfo("BarrelStub") << "Barrel Stub bx=" << stub.bxNum() << " TF=" << stub.tfLayer()
                                 << " etaRegion=" << stub.etaRegion() << " phiRegion=" << stub.phiRegion()
                                 << " depthRegion=" << stub.depthRegion() << "  coord1=" << stub.offline_coord1() << ","
                                 << stub.coord1() << " coord2=" << stub.offline_coord2() << "," << stub.coord2()
                                 << " eta1=" << stub.offline_eta1() << "," << stub.eta1()
                                 << " eta2=" << stub.offline_eta2() << "," << stub.eta2()
                                 << " quality=" << stub.quality() << " etaQuality=" << stub.etaQuality();
  }

  return out;
}

int L1TPhase2GMTBarrelStubProcessor::calculateEta(uint i, int wheel, uint sector, uint station) {
  int eta = 0;
  if (wheel > 0) {
    eta = 7 * wheel + 3 - i;
  } else if (wheel < 0) {
    eta = 7 * wheel + i - 3;
  } else {
    if (sector == 0 || sector == 3 || sector == 4 || sector == 7 || sector == 8 || sector == 11)
      eta = i - 3;
    else
      eta = 3 - i;
  }

  if (station == 1)
    eta = eta1_[eta + 17];
  else if (station == 2)
    eta = eta2_[eta + 17];
  else
    eta = eta3_[eta + 17];

  return eta;
}
