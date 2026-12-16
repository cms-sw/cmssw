#ifndef CondFormats_HcalObjects_interface_HcalPulseShapesHost_h
#define CondFormats_HcalObjects_interface_HcalPulseShapesHost_h

#include "CondFormats/HcalObjects/interface/HcalRecoParamWithPulseShapeSoA.h"
#include "DataFormats/Portable/interface/PortableHostCollection.h"

namespace hcal {
  using HcalPulseShapesHost = PortableHostCollection<HcalPulseShapeSoA>;
}
#endif
