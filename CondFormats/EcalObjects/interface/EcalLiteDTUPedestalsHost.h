#ifndef CondFormats_EcalObjects_interface_EcalLiteDTUPedestalsHost_h
#define CondFormats_EcalObjects_interface_EcalLiteDTUPedestalsHost_h

#include "CondFormats/EcalObjects/interface/EcalLiteDTUPedestalsSoA.h"
#include "DataFormats/Portable/interface/PortableHostCollection.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"

using EcalLiteDTUPedestalsHost = PortableHostCollection<EcalLiteDTUPedestalsSoA>;

#endif
