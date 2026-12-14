#ifndef DataFormats_Provenance_EntryDescriptionID_h
#define DataFormats_Provenance_EntryDescriptionID_h

#include "DataFormats/Framework/interface/HashedTypes.h"
#include "DataFormats/Framework/interface/Hash.h"

namespace edm {
  typedef Hash<EntryDescriptionType> EntryDescriptionID;
}

#endif
