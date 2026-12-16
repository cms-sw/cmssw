// -*- C++ -*-
//
// Package:    HGCalCellPartialCellTester
// Class:      HGCalCellPartialCellTester
//
/**\class HGCalCellPartialCellTester HGCalCellPartialCellTester.cc
 test/HGCalCellPartialCellTester.cc

 Description: <one line class summary>

 Implementation:
     <Notes on implementation>
*/
//
// Original Author:  Sunanda Banerjee, Pruthvi Suryadevara
//         Created:  Mon 2022/06/10
//
//

// system include files
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
#include <stdlib.h>
#include <cmath>
//#include <chrono>

// user include files
#include "FWCore/Framework/interface/Frameworkfwd.h"
#include "FWCore/Framework/interface/one/EDAnalyzer.h"

#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/EventSetup.h"
#include "FWCore/Framework/interface/MakerMacros.h"

#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "Geometry/HGCalCommonData/interface/HGCalDDDConstants.h"
#include "Geometry/HGCalCommonData/interface/HGCalParameters.h"
#include "Geometry/HGCalCommonData/interface/HGCalCellUV.h"
#include "Geometry/HGCalCommonData/interface/HGCalCell.h"
#include "Geometry/HGCalCommonData/interface/HGCalCellOffset.h"
#include "Geometry/HGCalCommonData/interface/HGCalWaferMask.h"

class HGCalCellOffsetTester : public edm::one::EDAnalyzer<> {
public:
  explicit HGCalCellOffsetTester(const edm::ParameterSet&);
  ~HGCalCellOffsetTester() override = default;
  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);

  void beginJob() override {}
  void analyze(edm::Event const& iEvent, edm::EventSetup const&) override;
  void endJob() override {}

private:
  const double waferSize_;
  const int waferType_;
  const int placeIndex_;
  const int partial_;
  const double mouseBiteCut_;
  const double guardRingOffset_;
  const double sizeOffset_;
  std::ofstream outputFile;
  std::ofstream cornerFile;
};

HGCalCellOffsetTester::HGCalCellOffsetTester(const edm::ParameterSet& iC)
    : waferSize_(iC.getParameter<double>("waferSize")),
      waferType_(iC.getParameter<int>("waferType")),
      placeIndex_(iC.getParameter<int>("cellPlacementIndex")),
      partial_(iC.getParameter<int>("cellType")),
      mouseBiteCut_(iC.getParameter<double>("mouseBiteCut")),
      guardRingOffset_(iC.getParameter<double>("guardRingOffset")),
      sizeOffset_(iC.getParameter<double>("sizeOffset")) {
  edm::LogVerbatim("HGCalGeom") << "Test positions for wafer of size " << waferSize_ << " Type " << waferType_
                                << " Placement Index " << placeIndex_ << " GuardRing offset " << guardRingOffset_
                                << " Mousebite cut " << mouseBiteCut_ << " SizeOffset " << sizeOffset_;

  outputFile.open("nand2.csv");
  if (!outputFile.is_open()) {
    edm::LogError("HGCalGeom") << "Could not open output file.";
  } else {
    outputFile << "x,y,u,v,\n";
  }
  cornerFile.open("corners.csv");
  if (!cornerFile.is_open()) {
    edm::LogError("HGCalGeom") << "Could not open corner output file.";
  } else {
    cornerFile << "u,v,cellType,cellPos,corner,x,y\n";
  }
}

void HGCalCellOffsetTester::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  desc.add<double>("waferSize", 167.4408);
  desc.add<int>("waferType", 1);
  desc.add<int>("cellPlacementIndex", 0);
  desc.add<int>("cellType", 0);
  desc.add<double>("mouseBiteCut", 5.834);
  desc.add<double>("guardRingOffset", 0.8985);
  desc.add<double>("sizeOffset", 0.87);
  descriptions.add("hgcalCellOffsetTester", desc);
}

// ------------ method called to produce the data  ------------
void HGCalCellOffsetTester::analyze(const edm::Event&, const edm::EventSetup&) {
  const int nFine(12), nCoarse(8);
  int nCells = (waferType_ == 0) ? nFine : nCoarse;
  HGCalCellUV wafer(waferSize_, 0.0, nFine, nCoarse);
  HGCalCell wafer2(waferSize_, nFine, nCoarse);
  HGCalCellOffset offset(waferSize_, nFine, nCoarse, guardRingOffset_, mouseBiteCut_, sizeOffset_);
  edm::LogVerbatim("HGCalGeom") << "\nHGCalPartialCellTester:: nCells " << nCells << " and placement index "
                                << placeIndex_ << "\n\n";
  for (int ui = 0; ui < 2 * nCells; ui++) {
    for (int vi = 0; vi < 2 * nCells; vi++) {
      if ((ui < 2 * nCells) && (vi < 2 * nCells) && ((vi - ui) < nCells) && ((ui - vi) <= nCells)) {
        //Only allowing (U, V) inside a wafer
        if (HGCalWaferMask::goodCell(ui, vi, partial_)) {
          auto cellType = HGCalCell::cellType(ui, vi, nCells, placeIndex_, partial_);
          std::pair<double, double> xy1 = wafer2.cellUV2XY2(ui, vi, placeIndex_, waferType_);
          // std::pair<double, double> xyOffset = offset.cellOffsetUV2XY1(ui, vi, placeIndex_, waferType_);
          std::pair<int32_t, int32_t> uv1 =
              wafer.cellUVFromXY1(xy1.first, xy1.second, placeIndex_, waferType_, true, false);
          // std::string comment =
          //     ((uv1.first != ui) || (uv1.second != vi)) ? " ***** ERROR (u, v) from the methods dosent match *****" : "";
          // edm::LogVerbatim("HGCalGeom") << "u = " << ui << " v = " << vi << " type = " << waferType_
          //                               << " placement index " << placeIndex_ << " u " << uv1.first << " v " << uv1.second
          //                               << " x " << xy1.first << " ,y " << xy1.second << " xoff " << xyOffset.first
          //                               << " ,yoff " << xyOffset.second << comment;

          auto corners = offset.cellCorners(ui, vi, placeIndex_, waferType_);
          for (size_t n = 0; n < corners.size(); ++n) {
            cornerFile << ui << "," << vi << "," << cellType.second << "," << cellType.first << "," << n << ","
                       << (xy1.first + corners[n].first) << "," << (xy1.second + corners[n].second) << "\n";
          }
          if (!corners.empty()) {
            std::ostringstream st;
            for (const auto& c : corners)
              st << " (" << (xy1.first + c.first) << ", " << (xy1.second + c.second) << ")";
            edm::LogVerbatim("HGCalGeom") << "u = " << ui << " v = " << vi << " corners:" << st.str();
          }

          std::pair<double, double> xyOffsetLD = offset.cellOffsetUV2XY1(ui, vi, placeIndex_, waferType_, partial_);
          auto area = offset.cellAreaUV(ui, vi, placeIndex_, waferType_, partial_, true);
          //	std::pair<double, double> xyOffsetHD = offset.cellOffsetUV2XY1HD(ui, vi, placeIndex_, waferType_);
          outputFile << xyOffsetLD.first + xy1.first << "," << xyOffsetLD.second + xy1.second << "," << uv1.first << ","
                     << uv1.second << "," << area << std::endl;

          std::string comment = ((uv1.first != ui) || (uv1.second != vi))
                                    ? " ***** ERROR (u, v) from the methods dosent match *****"
                                    : "";
          edm::LogVerbatim("HGCalGeom") << "u = " << ui << " v = " << vi << " type = " << waferType_
                                        << " placement index " << placeIndex_ << " u " << uv1.first << " v "
                                        << uv1.second << " x " << xy1.first << " ,y " << xy1.second << " xoff "
                                        << xyOffsetLD.first << " ,yoff " << xyOffsetLD.second << " , area " << area
                                        << "CellType:CellPos" << cellType.first << ":" << cellType.second << comment;
        }
      }
    }
  }
}

// define this as a plug-in
DEFINE_FWK_MODULE(HGCalCellOffsetTester);
