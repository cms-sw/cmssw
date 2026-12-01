#include "FWCore/ParameterSet/interface/ParameterSet.h"

#include "CondFormats/DataRecord/interface/EcalLiteDTUPedestalsRcd.h"
#include "CondFormats/EcalObjects/interface/EcalLiteDTUPedestals.h"

#include "CondFormats/EcalObjects/interface/alpaka/EcalLiteDTUPedestalsDevice.h"
#include "CondFormats/EcalObjects/interface/EcalLiteDTUPedestalsSoA.h"
#include "CondFormats/DataRecord/interface/EcalLiteDTUPedestalsSoARcd.h"

#include "DataFormats/EcalDigi/interface/EcalConstants.h"

#include "HeterogeneousCore/AlpakaCore/interface/alpaka/ESGetToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/ESProducer.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/ModuleFactory.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/host.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE {

  class EcalLiteDTUPedestalsSoAESProducer : public ESProducer {
  public:
    EcalLiteDTUPedestalsSoAESProducer(edm::ParameterSet const& iConfig) : ESProducer(iConfig) {
      auto cc = setWhatProduced(this);
      pedToken_ = cc.consumes();
    }

    static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
      edm::ParameterSetDescription desc;
      descriptions.addWithDefaultLabel(desc);
    }

    std::unique_ptr<EcalLiteDTUPedestalsHost> produce(EcalLiteDTUPedestalsSoARcd const& iRecord) {
      auto const& pedData = iRecord.get(pedToken_);

      const auto barrelSize = pedData.barrelItems().size();

      auto product = std::make_unique<EcalLiteDTUPedestalsHost>(cms::alpakatools::host(), barrelSize);
      auto view = product->view();

      // barrel conditions
      auto const& pedsEB = pedData.barrelItems();

      for (unsigned int i = 0; i < barrelSize; ++i) {
        auto vi = view[i];

        vi.mean_g10() = pedsEB[i].mean(ecalPh2::gainId10);
        vi.mean_g1() = pedsEB[i].mean(ecalPh2::gainId1);
        vi.rms_g10() = pedsEB[i].rms(ecalPh2::gainId10);
        vi.rms_g1() = pedsEB[i].rms(ecalPh2::gainId1);
      }  // end Barrel loop

      return product;
    }

  private:
    edm::ESGetToken<EcalLiteDTUPedestalsMap, EcalLiteDTUPedestalsRcd> pedToken_;
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

DEFINE_FWK_EVENTSETUP_ALPAKA_MODULE(EcalLiteDTUPedestalsSoAESProducer);
