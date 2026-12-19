///
/// \class l1t::Stage2Layer2EGAlgorithmFirmwareImp1
///
/// \author:
///
/// Description:

#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "L1Trigger/L1TCalorimeter/interface/Stage2Layer2DemuxEGAlgoFirmware.h"

#include "L1Trigger/L1TCalorimeter/interface/CaloParamsHelper.h"

#include <vector>
#include <algorithm>
#include "L1Trigger/L1TCalorimeter/interface/BitonicSort.h"

namespace {
  struct Greater {
    inline bool operator()(l1t::EGamma& a, l1t::EGamma& b) const {
      if (a.pt() == b.pt()) {
        if (a.hwPhi() == b.hwPhi()) {
          return a.hwEta() > b.hwEta();
        } else {
          return a.hwPhi() > b.hwPhi();
        }

      } else {
        return a.pt() > b.pt();
      }
    }
  };
}  // namespace

l1t::Stage2Layer2DemuxEGAlgoFirmwareImp1::Stage2Layer2DemuxEGAlgoFirmwareImp1(CaloParamsHelper const* params)
    : params_(params) {}

l1t::Stage2Layer2DemuxEGAlgoFirmwareImp1::~Stage2Layer2DemuxEGAlgoFirmwareImp1() {}

void l1t::Stage2Layer2DemuxEGAlgoFirmwareImp1::processEvent(const std::vector<l1t::EGamma>& inputEGammas,
                                                            std::vector<l1t::EGamma>& outputEGammas) {
  std::vector<std::pair<int, double> > etaGT;
  etaGT.reserve(115);
  for (int i = 0; i < 115; i++)
    etaGT.push_back(std::make_pair(i, i * (0.087 / 2.)));

  std::vector<std::pair<int, double> > phiGT;
  phiGT.reserve(145);
  for (int i = 0; i < 145; i++)
    phiGT.push_back(std::make_pair(i, i * (M_PI / 72.)));
  phiGT[144] = std::make_pair(0, 2 * M_PI);  //2pi = 0

  outputEGammas = inputEGammas;

  for (auto& egamma : outputEGammas) {
    double eta = egamma.eta();
    double phi = egamma.phi();
    if (phi < 0)
      phi += 2 * M_PI;

    double minDistance = 99999.;
    std::pair<int, double> closestPoint = std::make_pair(0, 0.);

    for (const auto& p : etaGT) {
      double distance = abs(abs(eta) - p.second);
      if (distance < minDistance) {
        closestPoint = p;
        minDistance = distance;
      }
    }

    int hwEta_GT = (eta > 0) ? closestPoint.first : -closestPoint.first;
    double eta_GT = (eta > 0) ? closestPoint.second : -closestPoint.second;

    minDistance = 99999.;
    closestPoint = std::make_pair(0, 0.);

    for (const auto& p : phiGT) {
      double distance = abs(phi - p.second);
      if (distance < minDistance) {
        closestPoint = p;
        minDistance = distance;
      }
    }

    int hwPhi_GT = closestPoint.first;
    double phi_GT = closestPoint.second;

    egamma.setHwEta(hwEta_GT);
    egamma.setHwPhi(hwPhi_GT);

    //9 bits threshold
    if (egamma.hwPt() > 511)
      egamma.setHwPt(511);

    math::PtEtaPhiMLorentzVector egammaP4(egamma.hwPt() * params_->egLsb(), eta_GT, phi_GT, 0.);
    egamma.setP4(egammaP4);
  }

  //sorting with descending pT
  std::vector<l1t::EGamma>::iterator start_ = outputEGammas.begin();
  std::vector<l1t::EGamma>::iterator end_ = outputEGammas.end();
  BitonicSort<l1t::EGamma, Greater>(down, start_, end_);
}
