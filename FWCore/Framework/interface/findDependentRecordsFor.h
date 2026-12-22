#ifndef FWCore_Framework_findDependentRecordsFor_h
#define FWCore_Framework_findDependentRecordsFor_h
// -*- C++ -*-
//
// Package:     FWCore/Framework
// Class  :     findDependentRecordsFor
//
/**\function findDependentRecordsFor findDependentRecordsFor.h "findDependentRecordsFor.h"

 Description: [one line class summary]

 Usage:
    <usage>

*/
//
// Original Author:  Chris Jones
//         Created:  Thu, 26 Apr 2018 14:13:06 GMT
//

// system include files
#include <set>
#include <type_traits>

// user include files
#include "FWCore/Framework/interface/EventSetupRecordKey.h"
#include "FWCore/Framework/interface/DependentRecordTag.h"
#include "FWCore/Utilities/interface/mplVector.h"

// forward declarations
namespace edm {
  namespace eventsetup {

    template <typename T>
    std::set<EventSetupRecordKey> findDependentRecordsFor() {
      std::set<EventSetupRecordKey> returnValue;
      if constexpr (std::is_base_of_v<edm::eventsetup::DependentRecordTag, T>) {
        [&returnValue]<typename... Records>(edm::mpl::Vector<Records...>) {
          (returnValue.insert(EventSetupRecordKey::makeKey<Records>()), ...);
        }(typename T::list_type{});
      }
      return returnValue;
    }
  }  // namespace eventsetup
}  // namespace edm

#endif
