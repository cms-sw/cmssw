#ifndef CondFormats_DataRecord_EcalLiteDTUPedestalsSoARcd_h
#define CondFormats_DataRecord_EcalLiteDTUPedestalsSoARcd_h

#include "FWCore/Framework/interface/DependentRecordImplementation.h"

#include "CondFormats/DataRecord/interface/EcalLiteDTUPedestalsRcd.h"

class EcalLiteDTUPedestalsSoARcd
    : public edm::eventsetup::DependentRecordImplementation<EcalLiteDTUPedestalsSoARcd,
                                                            edm::mpl::Vector<EcalLiteDTUPedestalsRcd>> {};
#endif
