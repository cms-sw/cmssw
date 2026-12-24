#ifndef CondFormats_MTDObjects_interface_MTDNavigationHost_h
#define CondFormats_MTDObjects_interface_MTDNavigationHost_h

#include "CondFormats/MTDObjects/interface/MTDNavigationSoA.h"
#include "DataFormats/Portable/interface/PortableHostCollection.h"

// MTD navigation tables in host memory (block sizes: see MTDNavigationESProducer)
using MTDNavigationHost = PortableHostCollection<MTDNavigationSoA>;

#endif
