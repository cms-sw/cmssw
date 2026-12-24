#ifndef DataFormats_FTLRecHit_interface_MTDRecHitCollections_h
#define DataFormats_FTLRecHit_interface_MTDRecHitCollections_h

#include "DataFormats/Common/interface/SortedCollection.h"

#include "DataFormats/FTLRecHit/interface/BTLRecHit.h"
#include "DataFormats/FTLRecHit/interface/ETLRecHit.h"

typedef edm::SortedCollection<btlrechit::BTLRecHit> BTLRecHitCollection;
typedef edm::SortedCollection<etlrechit::ETLRecHit> ETLRecHitCollection;

#endif  // DataFormats_FTLRecHit_interface_MTDRecHitCollections_h
