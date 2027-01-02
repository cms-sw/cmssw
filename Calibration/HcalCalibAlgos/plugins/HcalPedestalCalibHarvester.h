#ifndef Calibration_HcalCalibAlgos_HcalPedestalCalibHarvester_h
#define Calibration_HcalCalibAlgos_HcalPedestalCalibHarvester_h

#include <string>

#include "DQMServices/Core/interface/DQMEDHarvester.h"

#include "CalibFormats/HcalObjects/interface/HcalDbRecord.h"
#include "CalibFormats/HcalObjects/interface/HcalDbService.h"
#include "CondFormats/DataRecord/interface/HcalPedestalWidthsRcd.h"
#include "CondFormats/DataRecord/interface/HcalPedestalsRcd.h"
#include "CondFormats/HcalObjects/interface/HcalPedestalWidths.h"
#include "CondFormats/HcalObjects/interface/HcalPedestals.h"
#include "Geometry/CaloTopology/interface/HcalTopology.h"
#include "Geometry/Records/interface/HcalRecNumberingRecord.h"

#include "FWCore/Framework/interface/Run.h"
#include "FWCore/Framework/interface/EventSetup.h"
#include "FWCore/Utilities/interface/ESGetToken.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"

class HcalPedestalCalibHarvester : public DQMEDHarvester {
public:
  explicit HcalPedestalCalibHarvester(const edm::ParameterSet&);
  ~HcalPedestalCalibHarvester() override = default;

  static void fillDescriptions(edm::ConfigurationDescriptions&);

protected:
  void dqmEndRun(DQMStore::IBooker&, DQMStore::IGetter&, edm::Run const&, edm::EventSetup const&) override;
  void dqmEndJob(DQMStore::IBooker&, DQMStore::IGetter&) override {}

private:
  const double minEntriesPerCapId_;
  const double minMeasuredFraction_;
  const std::string dqmDir_;
  const edm::ESGetToken<HcalTopology, HcalRecNumberingRecord> tokenTopology_;
  const edm::ESGetToken<HcalDbService, HcalDbRecord> tokenDbService_;
  // conditions currently in use, for the channels which can not be measured in this run
  const edm::ESGetToken<HcalPedestals, HcalPedestalsRcd> tokenRefPedestals_;
  const edm::ESGetToken<HcalPedestalWidths, HcalPedestalWidthsRcd> tokenRefWidths_;
};

#endif
