#ifndef FWCore_Framework_InputProcessBlockForOutput_h
#define FWCore_Framework_InputProcessBlockForOutput_h

// -*- C++ -*-
//
// Package:     Framework
// Class  :     InputProcessBlockForOutput
//
/**\class edm::InputProcessBlockForOutput

Description: This is the primary interface for output modules
writing InputProcessBlock products

\author W. David Dagenhart, created 29 October 2020

*/

#include "DataFormats/Provenance/interface/ProvenanceFwd.h"
#include "FWCore/Framework/interface/OccurrenceForOutput.h"
#include "FWCore/ServiceRegistry/interface/ServiceRegistryfwd.h"

#include <string>

namespace edm {
  class ProcessBlockPrincipal;

  class InputProcessBlockForOutput : public OccurrenceForOutput {
  public:
    InputProcessBlockForOutput(ProcessBlockPrincipal const&,
                               ModuleDescription const&,
                               ModuleCallingContext const*,
                               bool isAtEnd);
    ~InputProcessBlockForOutput() override;

    std::string const& processName() const { return *processName_; }

  private:
    std::string const* processName_;
  };
}  // namespace edm
#endif
