#include "FWCore/ServiceRegistry/interface/ServiceMaker.h"
#include "L1Trigger/TrackTrigger/interface/SummaryCollector.h"

// Utility for collecting together & then printing the summary printouts
// of multiple EDAnalyzers.

DEFINE_FWK_SERVICE(tt::SummaryCollector);
