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
    EcalBCPZeroSuppressionThresholdsESProducer(edm::ParameterSet const& iConfig) : ESProducer(iConfig), zsThr(iConfig.getParameter<int>("zsThreshold")) {
      auto cc = setWhatProduced(this);
      pedToken_ = cc.consumes();
    }

    static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
      edm::ParameterSetDescription desc;
      desc.add<int>("zsThreshold", -9999);
      descriptions.addWithDefaultLabel(desc);
    }

    std::optional<EcalBCPZeroSuppressionThresholdsHost> produce(EcalBCPZeroSuppressionThresholdsRcd const& iRecord) {
      auto const& pedData = iRecord.get(pedToken_);

      // barrel conditions
      auto const& pedsEB = pedData.barrelItems();
      auto const barrelSize = pedsEB.size();

      EcalBCPZeroSuppressionThresholdsHost product(cms::alpakatools::host(), barrelSize);
      auto view = product.view();

      for (unsigned int i = 0; i < barrelSize; ++i) {
        view[i].zsthr_g10() = static_cast<int>(pedsEB[i].mean(ecalPh2::gainId10)) + zsThr;
      }  // end Barrel loop

      return product;
    }

  private:
    int const zsThr;
    edm::ESGetToken<EcalLiteDTUPedestalsMap, EcalLiteDTUPedestalsRcd> pedToken_;
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

DEFINE_FWK_EVENTSETUP_ALPAKA_MODULE(EcalBCPZeroSuppressionThresholdsESProducer);
