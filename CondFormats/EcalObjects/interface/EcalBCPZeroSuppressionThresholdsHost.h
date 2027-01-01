#ifndef CondFormats_EcalObjects_EcalBCPZeroSuppressionThresholdsHost_h
#define CondFormats_EcalObjects_EcalBCPZeroSuppressionThresholdsHost_h

#include "CondFormats/EcalObjects/interface/EcalBCPZeroSuppressionThresholdsSoA.h"
#include "DataFormats/Portable/interface/PortableHostCollection.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"

using EcalBCPZeroSuppressionThresholdsHost = PortableHostCollection<EcalBCPZeroSuppressionThresholdsSoA>;

#endif
