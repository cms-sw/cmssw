#include "Eigen/Core"

// includes for CMSSW
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/FileInPath.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/Utilities/interface/Exception.h"

// includes for Alpaka
// Alpaka configuration MUST come first
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/host.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"

// Alpaka Core
#include "CondFormats/DataRecord/interface/HGCalModuleConfigurationRcd.h"
#include "CondFormats/HGCalObjects/interface/HGCalECONDZSParameterHost.h"
#include "CondFormats/HGCalObjects/interface/alpaka/HGCalECONDZSParameterDevice.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/ESGetToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/ESProducer.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/ModuleFactory.h"

// #include "CondFormats/DataRecord/interface/HGCalElectronicsMappingRcd.h"
// #include "CondFormats/HGCalObjects/interface/HGCalMappingModuleIndexer.h"
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>

#include "CondFormats/HGCalObjects/interface/HGCalCalibrationParameterHost.h"
#include "CondFormats/HGCalObjects/interface/HGCalConfiguration.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE {
  namespace hgcal {
    class HGCalECONDZSParameterESProducer : public ESProducer {
    public:
      HGCalECONDZSParameterESProducer(const edm::ParameterSet &iConfig)
          : ESProducer(iConfig),
            kNoise_(iConfig.getParameter<double>("kNoise")) {
        auto cc = setWhatProduced(this);
        calibToken_ = cc.consumes(iConfig.getParameter<edm::ESInputTag>("calibSource"));
      }

      static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
        edm::ParameterSetDescription desc;
        desc.add<edm::ESInputTag>("calibSource", edm::ESInputTag(""));
        desc.add<double>("kNoise", 3.0)
            ->setComment("Number of noise standard deviations for the "
                         "zero-suppression threshold");
        descriptions.addWithDefaultLabel(desc);
      }

      std::optional<::hgcal::HGCalECONDZSParameterHost> produce(const HGCalModuleConfigurationRcd& iRecord) {
        auto const& calibParam = iRecord.get(calibToken_);
        auto const& calibParam_view = calibParam.const_view();
        int32_t ncalibParam = calibParam_view.metadata().size();
        ::hgcal::HGCalECONDZSParameterHost ZSParam(cms::alpakatools::host(), ncalibParam);
        auto ZSParam_view = ZSParam.view();
        for (int32_t i = 0; i < ncalibParam; ++i) {
          ZSParam_view.adcThreshold()[i] = calibParam_view[i].ADC_ped() +
                                           kNoise_ * calibParam_view[i].Noise();
          ZSParam_view.adcm1Threshold()[i] =
              calibParam_view[i].ADC_ped() +
              kNoise_ *
                  calibParam_view[i]
                      .Noise(); // ADC and ADCm1 thtrdholds are same for now!!
        }
        return ZSParam;
      }

    private:
      edm::ESGetToken<hgcalrechit::HGCalCalibParamHost, HGCalModuleConfigurationRcd> calibToken_;
      double kNoise_;
    };

  }  // namespace hgcal
}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

DEFINE_FWK_EVENTSETUP_ALPAKA_MODULE(hgcal::HGCalECONDZSParameterESProducer);
