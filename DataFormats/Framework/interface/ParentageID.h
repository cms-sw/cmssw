#ifndef DataFormats_Framework_ParentageID_h
#define DataFormats_Framework_ParentageID_h

#include "DataFormats/Framework/interface/HashedTypes.h"
#include "DataFormats/Framework/interface/CompactHash.h"
#include "DataFormats/Framework/interface/Hash.h"

namespace edm {
  using ParentageID = CompactHash<ParentageType>;

  using StoredParentageID = Hash<ParentageType>;
}  // namespace edm

#endif
