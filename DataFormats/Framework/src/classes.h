#include "DataFormats/Framework/interface/BranchID.h"
#include "DataFormats/Framework/interface/ElementID.h"
#include "DataFormats/Framework/interface/Hash.h"
#include "DataFormats/Framework/interface/HashedTypes.h"
#include "DataFormats/Framework/interface/ParameterSetID.h"
#include "DataFormats/Framework/interface/ParentageID.h"
#include "DataFormats/Framework/interface/ProcessConfiguration.h"
#include "DataFormats/Framework/interface/ProcessConfigurationID.h"
#include "DataFormats/Framework/interface/ProcessHistoryID.h"
#include "DataFormats/Framework/interface/ProductID.h"
#include "FWCore/Utilities/interface/typedefs.h"
#include "FWCore/Utilities/interface/VecArray.h"
#include <map>
#include <set>
#include <vector>
#include <utility>

// These below are for backward compatibility only
// Note: ModuleDescription is still used, but is no longer persistent
#include "DataFormats/Framework/interface/ModuleDescription.h"

namespace edm {
  typedef Hash<ModuleDescriptionType> ModuleDescriptionID;
}
