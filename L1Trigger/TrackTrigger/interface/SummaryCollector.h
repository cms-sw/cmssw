#ifndef L1Trigger_TrackFindingTracklet_interface_SummaryCollector_h
#define L1Trigger_TrackFindingTracklet_interface_SummaryCollector_h

#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ServiceRegistry/interface/ActivityRegistry.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"

#include "FWCore/ServiceRegistry/interface/Service.h"
#include "FWCore/Utilities/interface/Exception.h"

#include <string>
#include <vector>
#include <map>
#include <mutex>

// Utility for collecting together & then printing the summary printouts
// of multiple EDAnalyzer::endJob().
//
// It consists of class SummaryCollector used via edm::Service
// and a utility function callSummaryCollector, which EDAnalyzer::endJob() can
// call with the text they want to print.

namespace tt {

  class SummaryCollector {
  public:
    SummaryCollector(edm::ParameterSet const& iConfig, edm::ActivityRegistry& iReg)
        : order_(iConfig.getParameter<std::vector<std::string>>("order")) {
      iReg.watchPostEndJob(this, &SummaryCollector::postEndJob);
    }

    // EDAnalyzer calls this with its module label & text to be printed
    void add(std::string const& label, std::string text) {
      std::scoped_lock lock(mutex_);
      texts_[label] = std::move(text);
    }

  private:
    void postEndJob() {
      edm::LogVerbatim("SummaryCollector") << "\n %%%%%%%%%%%%%%% performance summaries %%%%%%%%%%%%%%%\n";
      for (auto const& label : order_) {  // Requested EDAnalyzer print order
        if (auto it = texts_.find(label); it != texts_.end()) {
          edm::LogVerbatim("SummaryCollector") << it->second;
          texts_.erase(it);
        }
      }
      for (auto const& [label, text] : texts_) {  // Forgotten EDAnalyzers not mentioned in order
        edm::LogWarning("SummaryCollector") << "Module " << label << " not declared in SummaryCollector cfg";
        edm::LogVerbatim("SummaryCollector") << text;
      }
    }

    std::vector<std::string> order_;
    std::map<std::string, std::string> texts_;
    std::mutex mutex_;
  };

  inline void callSummaryCollector(std::string const& label, std::string text) {
    edm::Service<SummaryCollector> sc;
    if (sc.isAvailable()) {
      sc->add(label, text);
    } else {
      throw cms::Exception("BadConfig") << __FILE__ << " " << __LINE__
                                        << " ERROR: cms.Service(tt::SummaryCollector) missing from python cfg";
    }
  }

}  // namespace tt

#endif
