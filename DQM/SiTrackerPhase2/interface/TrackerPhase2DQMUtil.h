#ifndef _DQM_SiTrackerPhase2_Phase2TrackerValidationUtil_h
#define _DQM_SiTrackerPhase2_Phase2TrackerValidationUtil_h
#include "DataFormats/TrackerCommon/interface/TrackerTopology.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "DQMServices/Core/interface/MonitorElement.h"
#include "DQMServices/Core/interface/DQMStore.h"
#include <string>
#include <sstream>

namespace phase2tkutil {

  enum Depths { WHOLE_TK = 1, SUBSTRUCTURE, SHELL, ENDCAP_RING, ENDCAP_WHEEL, LAYER };

  std::string getITShell(uint32_t det_id, const TrackerTopology* tTopo, float phi);
  int getITSignedModule(uint32_t det_id, const TrackerTopology* tTopo, float phi);
  int getITSignedLadder(uint32_t det_id, const TrackerTopology* tTopo, float phi);
  int getITSignedWheel(uint32_t det_id, const TrackerTopology* tTopo);
  int getOTTEDDRing(uint32_t det_id, const TrackerTopology* tTopo);
  std::string getHistoId(uint32_t det_id, const TrackerTopology* tTopo, float phi, int LEVEL, bool pretty);
  int getNumericHistoId(uint32_t det_id, const TrackerTopology* tTopo, float phi, int LEVEL);

  typedef dqm::reco::MonitorElement MonitorElement;
  typedef dqm::reco::DQMStore DQMStore;

  MonitorElement* book1DFromPSet(const edm::ParameterSet& hpars,
                                 DQMStore::IBooker& ibooker,
                                 std::string titleString = "",
                                 int scale = 1);
  MonitorElement* book2DFromPSet(const edm::ParameterSet& hpars,
                                 DQMStore::IBooker& ibooker,
                                 std::string titleString = "");
  MonitorElement* bookProfile1DFromPSet(const edm::ParameterSet& hpars,
                                        DQMStore::IBooker& ibooker,
                                        std::string titleString = "");
  MonitorElement* bookProfile2DFromPSet(const edm::ParameterSet& hpars,
                                        DQMStore::IBooker& ibooker,
                                        std::string titleString = "",
                                        double zmin = 0.,
                                        double zmax = 0.);

  void add1DDesc(edm::ParameterSetDescription& desc,
                 const std::string& psetKey,
                 const std::string& histName,
                 const std::string& histTitle,
                 const std::string& xlabel,
                 const std::string& ylabel,
                 int nbins,
                 double xmin,
                 double xmax);

  void add2DDesc(edm::ParameterSetDescription& desc,
                 const std::string& psetKey,
                 const std::string& histName,
                 const std::string& histTitle,
                 const std::string& xlabel,
                 const std::string& ylabel,
                 int nbx,
                 double xmin,
                 double xmax,
                 int nby,
                 double ymin,
                 double ymax);

  void getTemplatePSets(edm::ParameterSetDescription& desc);

}  // namespace phase2tkutil
#endif
