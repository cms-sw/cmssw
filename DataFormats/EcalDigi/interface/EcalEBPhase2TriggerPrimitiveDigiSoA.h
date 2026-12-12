#ifndef DataFormats_EcalDigi_EcalEBPhase2TriggerPrimitiveDigiSoA_h
#define DataFormats_EcalDigi_EcalEBPhase2TriggerPrimitiveDigiSoA_h

#include "DataFormats/Common/interface/StdArray.h"
#include "DataFormats/EcalDigi/interface/EcalConstants.h"
#include "DataFormats/EcalDigi/interface/EcalEBPhase2TriggerPrimitiveDigi.h"
#include "DataFormats/EcalDigi/interface/EcalEBPhase2TriggerPrimitiveSample.h"
#include "DataFormats/SoATemplate/interface/SoALayout.h"

// due to a ROOT limitation the std::array needs to be wrapped
// https://github.com/root-project/root/issues/12007
using EcalTPSampleArrayPhase2 =
    edm::StdArray<EcalEBPhase2TriggerPrimitiveSample, EcalEBPhase2TriggerPrimitiveDigi::MAXSAMPLES>;

GENERATE_SOA_LAYOUT(EcalEBPhase2TriggerPrimitiveDigiSoALayout,
                    SOA_COLUMN(uint32_t, id),
                    SOA_COLUMN(EcalTPSampleArrayPhase2, data),
                    SOA_SCALAR(uint32_t, size))

using EcalEBPhase2TriggerPrimitiveDigiSoA = EcalEBPhase2TriggerPrimitiveDigiSoALayout<>;

#endif
