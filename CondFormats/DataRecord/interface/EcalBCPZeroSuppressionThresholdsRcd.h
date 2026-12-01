#ifndef CondFormats_DataRecord_EcalBCPZeroSuppressionThresholdsRcd_h
#define CondFormats_DataRecord_EcalBCPZeroSuppressionThresholdsRcd_h

#include "FWCore/Framework/interface/DependentRecordImplementation.h"

#include "CondFormats/DataRecord/interface/EcalLiteDTUPedestalsRcd.h"

class EcalBCPZeroSuppressionThresholdsRcd
    : public edm::eventsetup::DependentRecordImplementation<EcalBCPZeroSuppressionThresholdsRcd,
                                                            edm::mpl::Vector<EcalLiteDTUPedestalsRcd>> {};
#endif
