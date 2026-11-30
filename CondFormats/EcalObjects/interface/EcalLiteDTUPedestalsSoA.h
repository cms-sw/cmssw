#ifndef CondFormats_EcalObjects_EcalLiteDTUPedestalsSoA_h
#define CondFormats_EcalObjects_EcalLiteDTUPedestalsSoA_h

#include "DataFormats/SoATemplate/interface/SoACommon.h"
#include "DataFormats/SoATemplate/interface/SoALayout.h"

GENERATE_SOA_LAYOUT(EcalLiteDTUPedestalsSoALayout,
                    SOA_COLUMN(uint32_t, rawid),
                    SOA_COLUMN(float, mean_g10),
                    SOA_COLUMN(float, mean_g1),
                    SOA_COLUMN(float, rms_g10),
                    SOA_COLUMN(float, rms_g1))

using EcalLiteDTUPedestalsSoA = EcalLiteDTUPedestalsSoALayout<>;

#endif
