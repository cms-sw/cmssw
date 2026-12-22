#ifndef FWCore_Framework_print_eventsetup_record_dependencies_h
#define FWCore_Framework_print_eventsetup_record_dependencies_h
// -*- C++ -*-
//
// Package:     Framework
// Class  :     print_eventsetup_record_dependencies
//
/**\class print_eventsetup_record_dependencies print_eventsetup_record_dependencies.h FWCore/Framework/interface/print_eventsetup_record_dependencies.h

 Description: <one line class summary>

 Usage:
    <usage>

*/
//
// Original Author:  Chris Jones
//         Created:  Mon Apr 27 13:40:06 CDT 2009
//

// user include files
#include "FWCore/Framework/interface/EventSetupRecordKey.h"
#include "FWCore/Framework/interface/DependentRecordTag.h"
#include "FWCore/Utilities/interface/mplVector.h"

// system include files

#include <iostream>
#include <string>

// forward declarations

namespace edm {
  namespace eventsetup {
    struct DependentRecordTag;
  }
  template <typename RecordT>
  void print_eventsetup_record_dependencies(std::ostream& oStream, std::string const& iIndent = std::string());

  template <typename RecordT>
  void print_eventsetup_record_dependencies(std::ostream& oStream, std::string const& iIndent) {
    oStream << iIndent << edm::eventsetup::EventSetupRecordKey::makeKey<RecordT>().name() << std::endl;

    if constexpr (std::is_base_of_v<edm::eventsetup::DependentRecordTag, RecordT>) {
      std::string indent = iIndent;
      edm::mpl::forEach(typename RecordT::list_type{}, [&oStream, &indent]<typename Dependency>() {
        indent += " ";
        print_eventsetup_record_dependencies<Dependency>(oStream, indent);
      });
    }
  }
}  // namespace edm

#endif
