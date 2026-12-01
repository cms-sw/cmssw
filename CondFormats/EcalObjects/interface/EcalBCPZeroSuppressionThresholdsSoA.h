#ifndef CondFormats_EcalObjects_EcalBCPZeroSuppressionThresholdsSoA_h
#define CondFormats_EcalObjects_EcalBCPZeroSuppressionThresholdsSoA_h

#include "DataFormats/SoATemplate/interface/SoACommon.h"
#include "DataFormats/SoATemplate/interface/SoALayout.h"

GENERATE_SOA_LAYOUT(EcalBCPZeroSuppressionThresholdsSoALayout, SOA_COLUMN(int32_t, zsthr_g10))

using EcalBCPZeroSuppressionThresholdsSoA = EcalBCPZeroSuppressionThresholdsSoALayout<>;

#endif
