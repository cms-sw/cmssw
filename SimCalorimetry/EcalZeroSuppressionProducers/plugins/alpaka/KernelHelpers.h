#ifndef SimCalorimetry_EcalZeroSuppressionProducers_interface_alpaka_KernelHelpers_h
#define SimCalorimetry_EcalZeroSuppressionProducers_interface_alpaka_KernelHelpers_h

#include <alpaka/alpaka.hpp>
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::ecal::simulation {

  ALPAKA_FN_ACC uint32_t hashedIndexEB(uint32_t id);

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::ecal::simulation

#endif  // SimCalorimetry_EcalZeroSuppressionProducers_interface_alpaka_KernelHelpers_h
