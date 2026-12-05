#ifndef DataFormats_FTLRecHit_interface_MTDBaseRecHitCollections_h
#define DataFormats_FTLRecHit_interface_MTDBaseRecHitCollections_h

#include "DataFormats/Common/interface/SortedCollection.h"

#include "DataFormats/FTLRecHit/interface/BTLBaseRecHit.h"
#include "DataFormats/FTLRecHit/interface/ETLBaseRecHit.h"

typedef edm::SortedCollection<btlrechit::BTLBaseRecHit> BTLBaseRecHitCollection;
typedef edm::SortedCollection<etlrechit::ETLBaseRecHit> ETLBaseRecHitCollection;

#endif  // DataFormats_FTLRecHit_interface_MTDBaseRecHitCollections_h
