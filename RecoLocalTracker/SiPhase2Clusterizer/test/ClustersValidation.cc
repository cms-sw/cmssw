// system includes
#include <array>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include <algorithm>

// user includes
#include "CommonTools/UtilAlgos/interface/TFileService.h"
#include "CommonTools/Utils/interface/TFileDirectory.h"
#include "DataFormats/Common/interface/DetSetVector.h"
#include "DataFormats/Common/interface/DetSetVectorNew.h"
#include "DataFormats/Common/interface/Handle.h"
#include "DataFormats/DetId/interface/DetId.h"
#include "DataFormats/Phase2TrackerCluster/interface/Phase2TrackerCluster1D.h"
#include "DataFormats/Phase2TrackerDigi/interface/Phase2TrackerDigi.h"
#include "DataFormats/SiPixelDetId/interface/PixelSubdetector.h"
#include "DataFormats/SiPixelDigi/interface/PixelDigi.h"
#include "DataFormats/TrackerCommon/interface/TrackerTopology.h"
#include "FWCore/Framework/interface/ConsumesCollector.h"
#include "FWCore/Framework/interface/one/EDAnalyzer.h"
#include "FWCore/Framework/interface/ESHandle.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/Frameworkfwd.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "FWCore/ServiceRegistry/interface/Service.h"
#include "FWCore/ServiceRegistry/interface/Service.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "Geometry/CommonTopologies/interface/GeomDet.h"
#include "Geometry/CommonTopologies/interface/PixelGeomDetUnit.h"
#include "Geometry/Records/interface/TrackerDigiGeometryRecord.h"
#include "Geometry/TrackerGeometryBuilder/interface/TrackerGeometry.h"
#include "SimDataFormats/Track/interface/SimTrackContainer.h"
#include "SimDataFormats/TrackerDigiSimLink/interface/PixelDigiSimLink.h"
#include "SimDataFormats/TrackingHit/interface/PSimHitContainer.h"
#include "SimDataFormats/Vertex/interface/SimVertexContainer.h"

// ROOT includes
#include <TH2F.h>
#include <TH1F.h>
#include <THStack.h>

struct ClusterHistos {
  // use TH1D instead of TH1F to avoid stauration at 2^31
  // above this increments with +1 don't work for float, need double

  TH1D* numberClusters[3];
  TH1D* clusterSize[3];

  TH2F* globalPos[3];  // barrel: (z, r), endcap: (x, y)
  TH2F* localPosXY[3];

  TH1F* deltaX[3];
  TH1F* deltaY[3];
  TH1F* deltaX_P[3];
  TH1F* deltaY_P[3];

  TH1D* primaryClusters[3];
  TH1D* otherClusters[3];
};

class Phase2TrackerClusterizerValidation : public edm::one::EDAnalyzer<edm::one::SharedResources> {
public:
  typedef std::map<unsigned int, std::vector<PSimHit> > SimHitsMap;
  typedef std::map<unsigned int, SimTrack> SimTracksMap;

  explicit Phase2TrackerClusterizerValidation(const edm::ParameterSet&);
  ~Phase2TrackerClusterizerValidation();
  void beginJob() override;
  void analyze(const edm::Event&, const edm::EventSetup&) override;
  void endJob() override;

private:
  std::map<unsigned int, ClusterHistos>::iterator createLayerHistograms(unsigned int);
  std::vector<unsigned int> getSimTrackId(const edm::Handle<edm::DetSetVector<PixelDigiSimLink> >&,
                                          const DetId&,
                                          unsigned int);

  const edm::ESGetToken<TrackerGeometry, TrackerDigiGeometryRecord> esTokenGeom_;
  const edm::ESGetToken<TrackerTopology, TrackerTopologyRcd> esTokenTopo_;
  const edm::EDGetTokenT<Phase2TrackerCluster1DCollectionNew> tokenClusters_;
  const edm::EDGetTokenT<edm::DetSetVector<PixelDigiSimLink> > tokenLinks_;
  const edm::EDGetTokenT<edm::PSimHitContainer> tokenSimHitsB_;
  const edm::EDGetTokenT<edm::PSimHitContainer> tokenSimHitsE_;
  const edm::EDGetTokenT<edm::SimTrackContainer> tokenSimTracks_;

  const bool catECasRings_;
  const double simtrackminpt_;

  TH2F* trackerLayout_;
  TH2F* trackerLayoutXY_;
  TH2F* trackerLayoutXYBar_;
  TH2F* trackerLayoutXYEC_;

  std::map<unsigned int, ClusterHistos> histograms_;
};

Phase2TrackerClusterizerValidation::Phase2TrackerClusterizerValidation(const edm::ParameterSet& conf)
    : esTokenGeom_(esConsumes()),
      esTokenTopo_(esConsumes()),
      tokenClusters_(consumes<Phase2TrackerCluster1DCollectionNew>(conf.getParameter<edm::InputTag>("src"))),
      tokenLinks_(consumes<edm::DetSetVector<PixelDigiSimLink> >(conf.getParameter<edm::InputTag>("links"))),
      tokenSimHitsB_(consumes<edm::PSimHitContainer>(conf.getParameter<edm::InputTag>("simhitsbarrel"))),
      tokenSimHitsE_(consumes<edm::PSimHitContainer>(conf.getParameter<edm::InputTag>("simhitsendcap"))),
      tokenSimTracks_(consumes<edm::SimTrackContainer>(conf.getParameter<edm::InputTag>("simtracks"))),
      catECasRings_(conf.getParameter<bool>("ECasRings")),
      simtrackminpt_(conf.getParameter<double>("SimTrackMinPt")) {
  usesResource(TFileService::kSharedResource);
}

Phase2TrackerClusterizerValidation::~Phase2TrackerClusterizerValidation() = default;

void Phase2TrackerClusterizerValidation::beginJob() {
  edm::Service<TFileService> fs;
  fs->file().cd("/");
  TFileDirectory td = fs->mkdir("Common");
  // Create common histograms
  trackerLayout_ =
      td.make<TH2F>("RVsZ", "Global position of matched clusters;z [cm];r [cm]", 6000, -300.0, 300.0, 1200, 0.0, 120.0);
  trackerLayoutXY_ = td.make<TH2F>(
      "XVsY", "Global position of matched clusters;x [cm];y [cm]", 2400, -120.0, 120.0, 2400, -120.0, 120.0);
  trackerLayoutXYBar_ = td.make<TH2F>(
      "XVsYBar", "Global position of matched clusters, barrel;x [cm];y [cm]", 2400, -120.0, 120.0, 2400, -120.0, 120.0);
  trackerLayoutXYEC_ = td.make<TH2F>(
      "XVsYEC", "Global position of matched clusters, endcaps;x [cm];y [cm]", 2400, -120.0, 120.0, 2400, -120.0, 120.0);
}

void Phase2TrackerClusterizerValidation::analyze(const edm::Event& event, const edm::EventSetup& eventSetup) {
  /*
     * Get the needed objects
     */

  // Get the clusters
  edm::Handle<Phase2TrackerCluster1DCollectionNew> clusters;
  event.getByToken(tokenClusters_, clusters);

  // Get the PixelDigiSimLinks
  edm::Handle<edm::DetSetVector<PixelDigiSimLink> > pixelSimLinks;
  event.getByToken(tokenLinks_, pixelSimLinks);

  // Get the SimHits
  edm::Handle<edm::PSimHitContainer> simHitsRaw[2];
  event.getByToken(tokenSimHitsB_, simHitsRaw[0]);
  event.getByToken(tokenSimHitsE_, simHitsRaw[1]);

  // Get the SimTracks
  edm::Handle<edm::SimTrackContainer> simTracksRaw;
  event.getByToken(tokenSimTracks_, simTracksRaw);

  // Get the geometry
  const TrackerGeometry* tkGeom = &eventSetup.getData(esTokenGeom_);
  const TrackerTopology* tTopo = &eventSetup.getData(esTokenTopo_);

  /*
     * Rearrange the simTracks
     */

  // Rearrange the simTracks for ease of use <simTrackID, simTrack>
  SimTracksMap simTracks;
  for (edm::SimTrackContainer::const_iterator simTrackIt(simTracksRaw->begin()); simTrackIt != simTracksRaw->end();
       ++simTrackIt) {
    if (simTrackIt->momentum().pt() > simtrackminpt_) {
      simTracks.emplace(simTrackIt->trackId(), *simTrackIt);
    }
  }

  /*
     * Validation   
     */

  // Number of clusters
  std::map<unsigned int, unsigned int> nClusters[3];
  std::map<unsigned int, unsigned int> nPrimaryClusters[3];
  std::map<unsigned int, unsigned int> nOtherClusters[3];

  // Loop over modules
  for (Phase2TrackerCluster1DCollectionNew::const_iterator DSViter = clusters->begin(); DSViter != clusters->end();
       ++DSViter) {
    // Get the detector unit's id
    unsigned int rawid(DSViter->detId());
    DetId detId(rawid);
    unsigned int layer = (tTopo->side(detId) != 0) * 1000;  // don't split up endcap sides
    if (!layer) {
      layer += tTopo->layer(detId);
    } else {
      layer += (catECasRings_ ? tTopo->tidRing(detId) * 10 : tTopo->layer(detId));
    }
    TrackerGeometry::ModuleType mType = tkGeom->getDetectorType(detId);
    unsigned int det = 0;
    if (mType == TrackerGeometry::ModuleType::Ph2PSP) {
      det = 1;
    } else if (mType == TrackerGeometry::ModuleType::Ph2PSS || mType == TrackerGeometry::ModuleType::Ph2SS) {
      det = 2;
    } else {
      // only outer tracker modules are booked (indices 1 and 2); filling index 0 would
      // dereference a null histogram pointer
      edm::LogWarning("Phase2TrackerClusterizerValidation")
          << "Skipping clusters on module " << rawid << " of unknown detector type";
      continue;
    }

    // Get the geomdet
    const GeomDetUnit* geomDetUnit(tkGeom->idToDetUnit(detId));
    if (!geomDetUnit)
      continue;

    // initialize the nhit counters if they don't exist for this layer
    auto nhitit(nClusters[det].find(layer));
    if (nhitit == nClusters[det].end()) {
      nClusters[det].emplace(layer, 0);
      nPrimaryClusters[det].emplace(layer, 0);
      nOtherClusters[det].emplace(layer, 0);
    }

    // Create histograms for the layer if they do not yet exist
    std::map<unsigned int, ClusterHistos>::iterator histogramLayer(histograms_.find(layer));
    if (histogramLayer == histograms_.end())
      histogramLayer = createLayerHistograms(layer);

    // Loop over the clusters in the detector unit
    for (edmNew::DetSet<Phase2TrackerCluster1D>::const_iterator clustIt = DSViter->begin(); clustIt != DSViter->end();
         ++clustIt) {
      // determine the position
      MeasurementPoint mpClu(clustIt->center(), clustIt->column() + 0.5);
      Local3DPoint localPosClu = geomDetUnit->topology().localPosition(mpClu);
      Global3DPoint globalPosClu = geomDetUnit->surface().toGlobal(localPosClu);

      // Get all the simTracks that form the cluster
      std::vector<unsigned int> clusterSimTrackIds;
      for (unsigned int i(0); i < clustIt->size(); ++i) {
        unsigned int channel(Phase2TrackerDigi::pixelToChannel(clustIt->firstRow() + i, clustIt->column()));
        std::vector<unsigned int> simTrackIds(getSimTrackId(pixelSimLinks, detId, channel));
        for (auto it : simTrackIds) {
          bool add = true;
          for (unsigned int j = 0; j < clusterSimTrackIds.size(); ++j) {
            // only save simtrackids that are not present yet
            if (it == clusterSimTrackIds.at(j))
              add = false;
          }
          if (add)
            clusterSimTrackIds.push_back(it);
        }
      }
      std::sort(clusterSimTrackIds.begin(), clusterSimTrackIds.end());

      // find the closest simhit
      // this is needed because otherwise you get cases with simhits and clusters being swapped
      // when there are more than 1 cluster with common simtrackids
      const PSimHit* simhit = 0;  // bad naming to avoid changing code below. This is the closest simhit in x
      float minx = 10000;
      for (unsigned int simhitidx = 0; simhitidx < 2; ++simhitidx) {  // loop over both barrel and endcap hits
        for (const auto& simhitIt : *simHitsRaw[simhitidx]) {
          if (rawid == simhitIt.detUnitId()) {
            //std::cout << "=== " << rawid << " " << &simhitIt << " " << simhitIt.trackId() << " " << simhitIt.localPosition().x() << " " << simhitIt.localPosition().y() << std::endl;
            auto it = std::lower_bound(clusterSimTrackIds.begin(), clusterSimTrackIds.end(), simhitIt.trackId());
            if (it != clusterSimTrackIds.end() && *it == simhitIt.trackId()) {
              if (!simhit || fabs(simhitIt.localPosition().x() - localPosClu.x()) < minx) {
                minx = fabs(simhitIt.localPosition().x() - localPosClu.x());
                simhit = &simhitIt;
              }
            }
          }
        }
      }
      if (!simhit)
        continue;

      // only look at simhits from highpT tracks
      auto simTrackIt(simTracks.find(simhit->trackId()));
      if (simTrackIt == simTracks.end())
        continue;

      /*
             * Cluster related variables
             */

      // count the cluster, as non primary until shown otherwise below
      ++(nClusters[det].at(layer));
      ++(nOtherClusters[det].at(layer));

      // cluster size
      histogramLayer->second.clusterSize[det]->Fill(clustIt->size());

      // Fill the position histograms
      trackerLayout_->Fill(globalPosClu.z(), globalPosClu.perp());
      trackerLayoutXY_->Fill(globalPosClu.x(), globalPosClu.y());
      if (layer < 1000) {
        trackerLayoutXYBar_->Fill(globalPosClu.x(), globalPosClu.y());
      } else {
        trackerLayoutXYEC_->Fill(globalPosClu.x(), globalPosClu.y());
      }

      histogramLayer->second.localPosXY[det]->Fill(localPosClu.x(), localPosClu.y());
      if (layer < 1000) {
        histogramLayer->second.globalPos[det]->Fill(globalPosClu.z(), globalPosClu.perp());
      } else {
        histogramLayer->second.globalPos[det]->Fill(globalPosClu.x(), globalPosClu.y());
      }

      // now get the position of the closest hit
      Local3DPoint localPosHit(simhit->localPosition());

      histogramLayer->second.deltaX[det]->Fill(localPosClu.x() - localPosHit.x());
      histogramLayer->second.deltaY[det]->Fill(localPosClu.y() - localPosHit.y());

      // Primary particles only
      unsigned int procT(simhit->processType());
      if (simTrackIt->second.vertIndex() == 0 and
          (procT == 2 || procT == 7 || procT == 9 || procT == 11 || procT == 13 || procT == 15)) {
        ++(nPrimaryClusters[det].at(layer));
        --(nOtherClusters[det].at(layer));  // avoid double counting
        histogramLayer->second.deltaX_P[det]->Fill(localPosClu.x() - localPosHit.x());
        histogramLayer->second.deltaY_P[det]->Fill(localPosClu.y() - localPosHit.y());
      }
    }
  }

  // fill the counter histos per layer; every counter was created next to its layer's
  // histograms above, so a missing entry is a logic error
  auto layerHistograms = [this](unsigned int layer) -> ClusterHistos& {
    auto histogramLayer(histograms_.find(layer));
    if (histogramLayer == histograms_.end())
      throw cms::Exception("LogicError") << "No histograms booked for layer key " << layer
                                         << " although a counter exists for it";
    return histogramLayer->second;
  };
  for (unsigned int det = 1; det < 3; ++det) {
    for (auto it : nClusters[det])
      layerHistograms(it.first).numberClusters[det]->Fill(it.second);
    for (auto it : nPrimaryClusters[det])
      layerHistograms(it.first).primaryClusters[det]->Fill(it.second);
    for (auto it : nOtherClusters[det])
      layerHistograms(it.first).otherClusters[det]->Fill(it.second);
  }
}

// Histograms booked without a fixed range keep their entries in a fill buffer until it is
// full. Fill the bins from the buffer before TFileService writes the file, otherwise viewers
// that do not process the buffer (e.g. JSROOT based ones) show them empty.
void Phase2TrackerClusterizerValidation::endJob() {
  for (auto& [layer, h] : histograms_)
    for (unsigned int det = 1; det < 3; ++det)
      for (TH1* hist : {static_cast<TH1*>(h.numberClusters[det]),
                        static_cast<TH1*>(h.localPosXY[det]),
                        static_cast<TH1*>(h.primaryClusters[det]),
                        static_cast<TH1*>(h.otherClusters[det])})
        if (hist && hist->GetBuffer())
          hist->BufferEmpty(1);
}

// Create the histograms
std::map<unsigned int, ClusterHistos>::iterator Phase2TrackerClusterizerValidation::createLayerHistograms(
    unsigned int ival) {
  std::ostringstream fname1, fname2;

  edm::Service<TFileService> fs;
  fs->file().cd("/");

  std::string tag;
  unsigned int id;
  // barrel layers are shown as r vs. z, endcap rings/disks as y vs. x
  const std::string globalPosName = (ival < 1000) ? "Global_Position_RZ" : "Global_Position_XY";
  if (ival < 1000) {
    id = ival;
    fname1 << "Barrel";
    fname2 << "Layer_" << id;
    tag = "_layer_";
  } else {
    // endcap keys are 1000 + ring * 10 (ECasRings) or 1000 + disk, see analyze()
    id = ival - 1000;
    fname1 << "EndCap";
    if (catECasRings_) {
      id /= 10;
      fname2 << "Ring_" << id;
      tag = "_ring_";
    } else {
      fname2 << "Disk_" << id;
      tag = "_disk_";
    }
  }

  TFileDirectory td1 = fs->mkdir(fname1.str().c_str());
  TFileDirectory td = td1.mkdir(fname2.str().c_str());

  ClusterHistos local_histos;

  // Titles: "<what>, <module type>, <region>;<x axis>;<y axis>", readable in the ROOT browser
  const bool barrel = ival < 1000;
  std::ostringstream regionStream;
  regionStream << (barrel ? "barrel layer " : (catECasRings_ ? "endcap ring " : "endcap disk ")) << id;
  const std::string region = regionStream.str();
  std::ostringstream selectionStream;
  selectionStream << "clusters matched to a SimTrack with p_{T} > " << simtrackminpt_ << " GeV";
  const std::string selection = selectionStream.str();
  // index 1: PS macro-pixel sensors, index 2: PS strip and 2S sensors
  const std::array<std::string, 3> typeName = {{"", "Pixel", "Strip"}};
  const std::array<std::string, 3> typeLabel = {{"", "PS-p (macro-pixel)", "PS-s and 2S (strip)"}};

  const auto name = [&](const std::string& what, unsigned int det) {
    return what + "_" + typeName[det] + tag + std::to_string(id);
  };
  const auto title = [&](const std::string& what, unsigned int det, const std::string& axes) {
    return what + ", " + typeLabel[det] + ", " + region + ";" + axes;
  };

  for (unsigned int det = 1; det < 3; ++det) {
    /*
     * Number of clusters per event
     */
    local_histos.numberClusters[det] =
        td.make<TH1D>(name("Number_Clusters", det).c_str(),
                      title("Number of " + selection + ", per event", det, "clusters per event;events").c_str(),
                      50,
                      0.,
                      0.);

    /*
     * Cluster size
     */
    local_histos.clusterSize[det] = td.make<TH1D>(name("Cluster_Size", det).c_str(),
                                                  title("Cluster size, " + selection, det, "strips;clusters").c_str(),
                                                  21,
                                                  -0.5,
                                                  20.5);

    /*
     * Local and global positions
     */
    local_histos.localPosXY[det] = td.make<TH2F>(
        name("Local_Position_XY", det).c_str(),
        title(
            "Local cluster position, " + selection, det, "x_{local} (across strips) [cm];y_{local} (along strips) [cm]")
            .c_str(),
        500,
        0.,
        0.,
        500,
        0.,
        0.);
    local_histos.globalPos[det] =
        td.make<TH2F>((globalPosName + "_" + typeName[det] + tag + std::to_string(id)).c_str(),
                      title("Global cluster position, " + selection,
                            det,
                            barrel ? "z_{global} [cm];r_{global} [cm]" : "x_{global} [cm];y_{global} [cm]")
                          .c_str(),
                      500,
                      -120.0,
                      120.0,
                      2400,
                      -120.0,
                      120.0);

    /*
     * Residuals with respect to the closest SimHit of the cluster's SimTracks
     */
    const double yRange = det == 1 ? 0.2 : 3.;  // macro-pixels are 1.5 mm long, strips 2.5 or 5 cm
    local_histos.deltaX[det] = td.make<TH1F>(
        name("Delta_X", det).c_str(),
        title("Residual across strips, " + selection, det, "x_{cluster} - x_{SimHit} [cm];clusters").c_str(),
        100,
        -0.02,
        0.02);
    local_histos.deltaY[det] = td.make<TH1F>(
        name("Delta_Y", det).c_str(),
        title("Residual along strips, " + selection, det, "y_{cluster} - y_{SimHit} [cm];clusters").c_str(),
        100,
        -yRange,
        yRange);

    /*
     * Residuals for clusters from primary particles only
     */
    local_histos.deltaX_P[det] = td.make<TH1F>(
        name("Delta_X_P", det).c_str(),
        title("Residual across strips, primary particles", det, "x_{cluster} - x_{SimHit} [cm];clusters").c_str(),
        100,
        -0.02,
        0.02);
    local_histos.deltaY_P[det] = td.make<TH1F>(
        name("Delta_Y_P", det).c_str(),
        title("Residual along strips, primary particles", det, "y_{cluster} - y_{SimHit} [cm];clusters").c_str(),
        100,
        -yRange,
        yRange);

    /*
     * Number of clusters from primary and from other particles, per event
     */
    local_histos.primaryClusters[det] =
        td.make<TH1D>(name("Primary_Clusters", det).c_str(),
                      title("Clusters from primary particles, per event", det, "clusters per event;events").c_str(),
                      100,
                      0.,
                      0.);
    local_histos.otherClusters[det] =
        td.make<TH1D>(name("Other_Clusters", det).c_str(),
                      title("Clusters from non-primary particles, per event", det, "clusters per event;events").c_str(),
                      100,
                      0.,
                      0.);
  }

  /*
     * End
     */

  std::pair<std::map<unsigned int, ClusterHistos>::iterator, bool> insertedIt(
      histograms_.insert(std::make_pair(ival, local_histos)));
  fs->file().cd("/");

  return insertedIt.first;
}

std::vector<unsigned int> Phase2TrackerClusterizerValidation::getSimTrackId(
    const edm::Handle<edm::DetSetVector<PixelDigiSimLink> >& pixelSimLinks, const DetId& detId, unsigned int channel) {
  std::vector<unsigned int> retvec;
  edm::DetSetVector<PixelDigiSimLink>::const_iterator DSViter(pixelSimLinks->find(detId));
  if (DSViter == pixelSimLinks->end())
    return retvec;
  for (edm::DetSet<PixelDigiSimLink>::const_iterator it = DSViter->data.begin(); it != DSViter->data.end(); ++it) {
    if (channel == it->channel()) {
      retvec.push_back(it->SimTrackId());
    }
  }
  return retvec;
}

DEFINE_FWK_MODULE(Phase2TrackerClusterizerValidation);
