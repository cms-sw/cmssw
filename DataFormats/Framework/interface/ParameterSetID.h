#ifndef DataFormats_Framework_ParameterSetID_h
#define DataFormats_Framework_ParameterSetID_h

/*----------------------------------------------------------------------
  
ParameterSetID: A globally unique identifier for each collection of
tracked parameters. Two ParameterSet objects will have equal
ParameterSetIDs if they contain the same set of tracked parameters.

We calculate the ParameterSetID from the names and values of the
tracked parameters within a ParameterSet, currently using the MD5
algorithm.


----------------------------------------------------------------------*/

#include "DataFormats/Framework/interface/Hash.h"
#include "DataFormats/Framework/interface/HashedTypes.h"

namespace edm {
  typedef Hash<ParameterSetType> ParameterSetID;

}
#endif
