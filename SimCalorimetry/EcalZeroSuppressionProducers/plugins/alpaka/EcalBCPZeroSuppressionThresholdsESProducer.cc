#include "FWCore/ParameterSet/interface/ParameterSet.h"

#include "CondFormats/DataRecord/interface/EcalLiteDTUPedestalsRcd.h"
#include "CondFormats/EcalObjects/interface/EcalLiteDTUPedestals.h"

#include "CondFormats/EcalObjects/interface/alpaka/EcalBCPZeroSuppressionThresholdsDevice.h"
#include "CondFormats/EcalObjects/interface/EcalBCPZeroSuppressionThresholdsSoA.h"
#include "CondFormats/DataRecord/interface/EcalBCPZeroSuppressionThresholdsRcd.h"

#include "DataFormats/EcalDigi/interface/EcalConstants.h"

#include "HeterogeneousCore/AlpakaCore/interface/alpaka/ESGetToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/ESProducer.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/ModuleFactory.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/host.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"

#include <optional>

namespace ALPAKA_ACCELERATOR_NAMESPACE {

  class EcalBCPZeroSuppressionThresholdsESProducer : public ESProducer {
  public:
    EcalBCPZeroSuppressionThresholdsESProducer(edm::ParameterSet const& iConfig)
        : ESProducer(iConfig),
          zsThr(iConfig.getParameter<int>("zsThreshold")),
          addPedestals(iConfig.getParameter<bool>("addPedestals")) {
      auto cc = setWhatProduced(this);
      if (addPedestals) {
        pedToken_ = cc.consumes();
      }
    }

    static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
      edm::ParameterSetDescription desc;
      desc.add<int>("zsThreshold", -9999);
      desc.add<bool>("addPedestals", true);
      descriptions.addWithDefaultLabel(desc);
    }

    std::optional<EcalBCPZeroSuppressionThresholdsHost> produce(EcalBCPZeroSuppressionThresholdsRcd const& iRecord) {
      auto const& pedData = addPedestals ? iRecord.get(pedToken_) : EcalLiteDTUPedestalsMap();
      auto const& pedsEB = addPedestals ? pedData.barrelItems() : EcalLiteDTUPedestalsMap::Items();
      auto const barrelSize = addPedestals ? pedsEB.size() : ecalPh2::kEBChannels;

      EcalBCPZeroSuppressionThresholdsHost product(cms::alpakatools::host(), barrelSize);
      auto view = product.view();

      for (unsigned int i = 0; i < barrelSize; ++i) {
        view[i].zsthr() = zsThr;
        if (addPedestals) {
          view[i].zsthr() += static_cast<int>(pedsEB[i].mean(ecalPh2::gainId10));
        }
      }  // end Barrel loop

      return product;
    }

  private:
    int const zsThr;
    bool const addPedestals;
    edm::ESGetToken<EcalLiteDTUPedestalsMap, EcalLiteDTUPedestalsRcd> pedToken_;
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

DEFINE_FWK_EVENTSETUP_ALPAKA_MODULE(EcalBCPZeroSuppressionThresholdsESProducer);
