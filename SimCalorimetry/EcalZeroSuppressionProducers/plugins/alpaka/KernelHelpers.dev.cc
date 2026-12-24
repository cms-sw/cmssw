#include "DataFormats/EcalDetId/interface/EBDetId.h"
#include "FWCore/Utilities/interface/HostDeviceConstant.h"

#include "KernelHelpers.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::ecal::simulation {

  namespace internal::barrel {

    ALPAKA_FN_ACC ALPAKA_FN_INLINE bool positiveZ(uint32_t id) { return id & 0x10000; }

    ALPAKA_FN_ACC ALPAKA_FN_INLINE uint32_t ietaAbs(uint32_t id) { return (id >> 9) & 0x7F; }

    ALPAKA_FN_ACC ALPAKA_FN_INLINE uint32_t iphi(uint32_t id) { return id & 0x1FF; }

  }  // namespace internal::barrel

  ALPAKA_FN_ACC uint32_t hashedIndexEB(uint32_t id) {
    using namespace internal::barrel;
    return (EBDetId::MAX_IETA + (positiveZ(id) ? ietaAbs(id) - 1 : -ietaAbs(id))) * EBDetId::MAX_IPHI + iphi(id) - 1;
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::ecal::simulation
