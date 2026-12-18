// -*- C++ -*-
//
// Package:    CalibTracker/SiPixelLorentzAngle
// Class:      SiPixelLorentzAngle
//
/**\class SiPixelLorentzAngle SiPixelLorentzAngle.cc CalibTracker/SiPixelLorentzAngle/src/SiPixelLorentzAngle.cc
 Description: writes the trees used for the IT offline CPE calibrations
 Implementation:
     One entry per pixel cluster on track, for all tracks above the pT threshold: one tree for the barrel and one for the forward part (TFPX and TEPX in Phase 2).
*/

#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <TTree.h>

#include "CalibTracker/Records/interface/SiPixelTemplateDBObjectESProducerRcd.h"
#include "CommonTools/UtilAlgos/interface/TFileService.h"
#include "CondFormats/SiPixelObjects/interface/SiPixelTemplateDBObject.h"
#include "CondFormats/SiPixelTransient/interface/SiPixelTemplate.h"
#include "CondFormats/SiPixelTransient/interface/SiPixelTemplateDefs.h"
#include "DataFormats/SiPixelDetId/interface/PixelSubdetector.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "DataFormats/TrackerCommon/interface/TrackerTopology.h"
#include "DataFormats/TrackerRecHit2D/interface/SiPixelRecHit.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/EventSetup.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Framework/interface/one/EDAnalyzer.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/ServiceRegistry/interface/Service.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "Geometry/CommonTopologies/interface/PixelGeomDetUnit.h"
#include "Geometry/CommonTopologies/interface/PixelTopology.h"
#include "Geometry/Records/interface/TrackerDigiGeometryRecord.h"
#include "Geometry/Records/interface/TrackerTopologyRcd.h"
#include "Geometry/TrackerGeometryBuilder/interface/TrackerGeometry.h"
#include "SimDataFormats/TrackingHit/interface/PSimHit.h"
#include "SimTracker/TrackerHitAssociation/interface/TrackerHitAssociator.h"
#include "TrackingTools/PatternTools/interface/TrajTrackAssociation.h"

// avoid clash with SiPixelLorentzAngle conditions object (CondFormats/SiPixelObjects)
namespace analyzer {
  class SiPixelLorentzAngle : public edm::one::EDAnalyzer<edm::one::SharedResources> {
  public:
    explicit SiPixelLorentzAngle(const edm::ParameterSet&);
    ~SiPixelLorentzAngle() override = default;

    static void fillDescriptions(edm::ConfigurationDescriptions&);

  private:
    static constexpr float kUndefined = -999.f;

    struct Hit {
      float x;  // local, cm
      float y;
      double alpha;
      double beta;
      double gamma;
    };
    struct Cluster {
      float x;  // pixel units: charge-weighted mean row (x) and column (y)
      float y;
      float charge;
      int size_x;
      int size_y;
      int maxPixelCol;
      int maxPixelRow;
      int minPixelCol;
      int minPixelRow;
    };
    struct Position {
      float x;  // local, cm
      float y;
    };

    // content common to the barrel and the forward trees
    struct HitData {
      // event and track
      int run, lumiblock, bx, orbit;
      unsigned long long event;
      float pt, eta, phi;
      double chi2, ndof;
      // sensor
      unsigned int detId;
      float thickness, pitchX, pitchY;
      int nrows, ncols;
      // hit
      Hit trackhit, simhit;
      Cluster clust;
      Position rechit, rechitCorr;
      float trackhitCorrX, trackhitCorrY;
      float qScale, rQmQt;
      // pixels in the cluster
      int npix;
      std::vector<float> row, col, adc, x, y;
      std::vector<unsigned char> isBig, isEdge;
    };

    void beginJob() override;
    void analyze(const edm::Event&, const edm::EventSetup&) override;

    void bookCommonBranches(TTree*);
    void setPixelAddresses(TTree*);

    void resizePixels(size_t);
    void fillPixels(const SiPixelCluster&, const PixelTopology&);
    void fillSimHit(const TrackerHitAssociator&, const SiPixelRecHit&);
    void fillTemplateInfo(const SiPixelTemplateDBObject&, SiPixelTemplate&, float cotalpha, float cotbeta);

    const edm::EDGetTokenT<TrajTrackAssociationCollection> trajTrackToken_;
    const edm::ESGetToken<TrackerGeometry, TrackerDigiGeometryRecord> geomToken_;
    const edm::ESGetToken<TrackerTopology, TrackerTopologyRcd> topoToken_;
    const edm::ESGetToken<SiPixelTemplateDBObject, SiPixelTemplateDBObjectESProducerRcd> templateDBToken_;
    const edm::ESGetToken<std::vector<SiPixelTemplateStore>, SiPixelTemplateDBObjectESProducerRcd> templateStoreToken_;

    const double ptMin_;
    std::optional<TrackerHitAssociator::Config> associatorConfig_;  // only set if the sim hits are requested

    // trees
    TTree* barrelTree_ = nullptr;
    TTree* forwardTree_ = nullptr;

    HitData hit_;
    int module_;                       // both trees
    int ladder_, layer_, isflipped_;   // barrel
    int side_, disk_, blade_, panel_;  // forward
  };
}  // namespace analyzer

using analyzer::SiPixelLorentzAngle;

SiPixelLorentzAngle::SiPixelLorentzAngle(const edm::ParameterSet& conf)
    : trajTrackToken_(consumes(conf.getParameter<edm::InputTag>("src"))),
      geomToken_(esConsumes()),
      topoToken_(esConsumes()),
      templateDBToken_(esConsumes()),
      templateStoreToken_(esConsumes()),
      ptMin_(conf.getParameter<double>("ptMin")) {
  usesResource(TFileService::kSharedResource);
  if (conf.getParameter<bool>("simData")) {
    associatorConfig_.emplace(conf.getParameter<edm::ParameterSet>("associator"), consumesCollector());
  }
}

void SiPixelLorentzAngle::beginJob() {
  edm::Service<TFileService> fs;

  // the branches need valid addresses when they are booked
  resizePixels(1);

  barrelTree_ = fs->make<TTree>("SiPixelLorentzAngleTree_", "SiPixel LorentzAngle tree");
  barrelTree_->Branch("module", &module_, "module/I");
  barrelTree_->Branch("ladder", &ladder_, "ladder/I");
  barrelTree_->Branch("layer", &layer_, "layer/I");
  barrelTree_->Branch("isflipped", &isflipped_, "isflipped/I");
  bookCommonBranches(barrelTree_);

  forwardTree_ = fs->make<TTree>("SiPixelLorentzAngleTreeForward_", "SiPixel LorentzAngle tree forward");
  forwardTree_->Branch("side", &side_, "side/I");
  forwardTree_->Branch("disk", &disk_, "disk/I");
  forwardTree_->Branch("blade", &blade_, "blade/I");
  forwardTree_->Branch("panel", &panel_, "panel/I");
  forwardTree_->Branch("module", &module_, "module/I");
  bookCommonBranches(forwardTree_);
}

void SiPixelLorentzAngle::bookCommonBranches(TTree* tree) {
  tree->Branch("run", &hit_.run, "run/I");
  tree->Branch("event", &hit_.event, "event/l");
  tree->Branch("lumiblock", &hit_.lumiblock, "lumiblock/I");
  tree->Branch("bx", &hit_.bx, "bx/I");
  tree->Branch("orbit", &hit_.orbit, "orbit/I");
  tree->Branch("pt", &hit_.pt, "pt/F");
  tree->Branch("eta", &hit_.eta, "eta/F");
  tree->Branch("phi", &hit_.phi, "phi/F");
  tree->Branch("chi2", &hit_.chi2, "chi2/D");
  tree->Branch("ndof", &hit_.ndof, "ndof/D");

  // sensor properties, local units are cm
  tree->Branch("detid", &hit_.detId, "detid/i");
  tree->Branch("thickness", &hit_.thickness, "thickness/F");
  tree->Branch("pitchx", &hit_.pitchX, "pitchx/F");
  tree->Branch("pitchy", &hit_.pitchY, "pitchy/F");
  tree->Branch("nrows", &hit_.nrows, "nrows/I");
  tree->Branch("ncols", &hit_.ncols, "ncols/I");

  tree->Branch("trackhit", &hit_.trackhit, "x/F:y/F:alpha/D:beta/D:gamma_/D");
  tree->Branch("simhit", &hit_.simhit, "x/F:y/F:alpha/D:beta/D:gamma_/D");
  tree->Branch("clust",
               &hit_.clust,
               "x/F:y/F:charge/F:size_x/I:size_y/I:maxPixelCol/I:maxPixelRow/I:minPixelCol/I:minPixelRow/I");
  // rechit and trackhit are in the flat reference plane used in tracking (bowing correction included in rechit).
  // The "corr" ones have the bowing correction subtracted: they are on the real sensor, like xpix and ypix.
  tree->Branch("rechit", &hit_.rechit, "x/F:y/F");
  tree->Branch("rechit_corr", &hit_.rechitCorr, "x/F:y/F");
  tree->Branch("trackhitcorr_x", &hit_.trackhitCorrX, "trackhitcorr_x/F");
  tree->Branch("trackhitcorr_y", &hit_.trackhitCorrY, "trackhitcorr_y/F");
  tree->Branch("qScale", &hit_.qScale, "qScale/F");
  tree->Branch("rQmQt", &hit_.rQmQt, "rQmQt/F");

  // per-pixel branches: the vectors can move in memory when resized, so these addresses are only placeholders;
  // setPixelAddresses() updates them before each Fill()
  tree->Branch("npix", &hit_.npix, "npix/I");
  tree->Branch("rowpix", hit_.row.data(), "row[npix]/F");
  tree->Branch("colpix", hit_.col.data(), "col[npix]/F");
  tree->Branch("adc", hit_.adc.data(), "adc[npix]/F");
  tree->Branch("xpix", hit_.x.data(), "x[npix]/F");
  tree->Branch("ypix", hit_.y.data(), "y[npix]/F");
  tree->Branch("bigpix", hit_.isBig.data(), "bigpix[npix]/O");
  tree->Branch("edgepix", hit_.isEdge.data(), "edgepix[npix]/O");
}

void SiPixelLorentzAngle::setPixelAddresses(TTree* tree) {
  tree->SetBranchAddress("rowpix", hit_.row.data());
  tree->SetBranchAddress("colpix", hit_.col.data());
  tree->SetBranchAddress("adc", hit_.adc.data());
  tree->SetBranchAddress("xpix", hit_.x.data());
  tree->SetBranchAddress("ypix", hit_.y.data());
  tree->SetBranchAddress("bigpix", reinterpret_cast<bool*>(hit_.isBig.data()));
  tree->SetBranchAddress("edgepix", reinterpret_cast<bool*>(hit_.isEdge.data()));
}

void SiPixelLorentzAngle::analyze(const edm::Event& event, const edm::EventSetup& setup) {
  const auto& geometry = setup.getData(geomToken_);
  const auto& topology = setup.getData(topoToken_);
  const auto& templateDB = setup.getData(templateDBToken_);
  SiPixelTemplate pixelTemplate(setup.getData(templateStoreToken_));

  std::unique_ptr<const TrackerHitAssociator> associator;
  if (associatorConfig_)
    associator = std::make_unique<const TrackerHitAssociator>(event, *associatorConfig_);

  hit_.run = event.id().run();
  hit_.event = event.id().event();
  hit_.lumiblock = event.luminosityBlock();
  hit_.bx = event.bunchCrossing();
  hit_.orbit = event.orbitNumber();

  for (const auto& trajTrack : event.get(trajTrackToken_)) {
    const Trajectory& traj = *trajTrack.key;
    const reco::Track& track = *trajTrack.val;

    if (track.pt() < ptMin_)
      continue;

    hit_.pt = track.pt();
    hit_.eta = track.eta();
    hit_.phi = track.phi();
    hit_.chi2 = traj.chiSquared();
    hit_.ndof = traj.ndof();

    for (const auto& measurement : traj.measurements()) {
      const TrajectoryStateOnSurface& tsos = measurement.updatedState();
      const auto& recHit = measurement.recHit();
      if (!tsos.isValid() || !recHit->isValid())
        continue;

      const DetId detId = recHit->geographicalId();
      if (detId.det() != DetId::Tracker)
        continue;
      const bool isBarrel = detId.subdetId() == PixelSubdetector::PixelBarrel;
      if (!isBarrel && detId.subdetId() != PixelSubdetector::PixelEndcap)
        continue;

      const auto* pixelDet = dynamic_cast<const PixelGeomDetUnit*>(geometry.idToDet(detId));
      const auto* pixelHit = dynamic_cast<const SiPixelRecHit*>(recHit->hit());
      if (!pixelDet || !pixelHit)
        continue;

      const LocalVector trackDirection = tsos.localDirection();
      if (trackDirection.z() == 0)
        continue;

      // sensor
      const PixelTopology& topol = pixelDet->specificTopology();
      hit_.detId = detId.rawId();
      hit_.thickness = pixelDet->surface().bounds().thickness();
      std::tie(hit_.pitchX, hit_.pitchY) = topol.pitch();
      hit_.nrows = topol.nrows();
      hit_.ncols = topol.ncolumns();

      // cluster and reconstructed hit
      const SiPixelCluster& cluster = *pixelHit->cluster();
      hit_.clust = {cluster.x(),
                    cluster.y(),
                    cluster.charge() / 1000.f,  // in units of 1000 e
                    cluster.sizeX(),
                    cluster.sizeY(),
                    cluster.maxPixelCol(),
                    cluster.maxPixelRow(),
                    cluster.minPixelCol(),
                    cluster.minPixelRow()};
      fillPixels(cluster, topol);
      const LocalPoint hitPosition = pixelHit->localPosition();
      hit_.rechit = {hitPosition.x(), hitPosition.y()};

      // track
      const LocalPoint trackPosition = tsos.localPosition();
      hit_.trackhit = {trackPosition.x(),
                       trackPosition.y(),
                       std::atan2(trackDirection.z(), trackDirection.x()),
                       std::atan2(trackDirection.z(), trackDirection.y()),
                       std::atan2(trackDirection.x(), trackDirection.y())};

      // positions on the real (bowed) sensor surface, i.e. with the surface deformation correction subtracted.
      // The subtraction is done by pixel(point, trackAngles); localPosition() only converts back to cm
      const auto& localParameters = tsos.localParameters();
      const Topology::LocalTrackAngles trackAngles(localParameters.dxdz(), localParameters.dydz());
      const auto corrected = [&](const LocalPoint& point) {
        const auto& [row, col] = topol.pixel(point, trackAngles);
        return topol.localPosition(MeasurementPoint(row, col));
      };
      const LocalPoint trackCorr = corrected(trackPosition);
      const LocalPoint hitCorr = corrected(hitPosition);
      hit_.trackhitCorrX = trackCorr.x();
      hit_.trackhitCorrY = trackCorr.y();
      hit_.rechitCorr = {hitCorr.x(), hitCorr.y()};

      fillTemplateInfo(
          templateDB, pixelTemplate, trackDirection.x() / trackDirection.z(), trackDirection.y() / trackDirection.z());

      hit_.simhit = {kUndefined, kUndefined, kUndefined, kUndefined, kUndefined};
      if (associator)
        fillSimHit(*associator, *pixelHit);

      if (isBarrel) {
        layer_ = topology.pxbLayer(detId);
        ladder_ = topology.pxbLadder(detId);
        module_ = topology.pxbModule(detId);
        // a module is flipped if its local z axis points towards the beam line
        const float rCenter = pixelDet->surface().toGlobal(Local3DPoint(0., 0., 0.)).perp();
        const float rAbove = pixelDet->surface().toGlobal(Local3DPoint(0., 0., 1.)).perp();
        isflipped_ = rAbove < rCenter;
        setPixelAddresses(barrelTree_);
        barrelTree_->Fill();
      } else {
        side_ = topology.pxfSide(detId);
        disk_ = topology.pxfDisk(detId);
        blade_ = topology.pxfBlade(detId);
        panel_ = topology.pxfPanel(detId);
        module_ = topology.pxfModule(detId);
        setPixelAddresses(forwardTree_);
        forwardTree_->Fill();
      }
    }  // measurements
  }  // tracks
}

void SiPixelLorentzAngle::resizePixels(size_t size) {
  for (auto* values : {&hit_.row, &hit_.col, &hit_.adc, &hit_.x, &hit_.y})
    values->resize(size);
  for (auto* flags : {&hit_.isBig, &hit_.isEdge})
    flags->resize(size);
}

void SiPixelLorentzAngle::fillPixels(const SiPixelCluster& cluster, const PixelTopology& topol) {
  const auto& pixels = cluster.pixels();
  hit_.npix = pixels.size();
  resizePixels(hit_.npix);
  for (int i = 0; i < hit_.npix; ++i) {
    const auto& pixel = pixels[i];
    const LocalPoint center = topol.localPosition(MeasurementPoint(pixel.x + 0.5, pixel.y + 0.5));
    hit_.row[i] = pixel.x;
    hit_.col[i] = pixel.y;
    hit_.adc[i] = pixel.adc;
    hit_.x[i] = center.x();
    hit_.y[i] = center.y();
    hit_.isBig[i] = topol.isItBigPixelInX(pixel.x) || topol.isItBigPixelInY(pixel.y);
    hit_.isEdge[i] = topol.isItEdgePixelInX(pixel.x) || topol.isItEdgePixelInY(pixel.y);
  }
}

// take the sim hit closest to the reconstructed one, among those on the same sensor
void SiPixelLorentzAngle::fillSimHit(const TrackerHitAssociator& associator, const SiPixelRecHit& recHit) {
  const LocalPoint position = recHit.localPosition();
  float minDistance2 = std::numeric_limits<float>::max();
  for (const PSimHit& simHit : associator.associateHit(recHit)) {
    if (simHit.detUnitId() != recHit.geographicalId().rawId())
      continue;
    const LocalPoint simPosition = simHit.localPosition();
    const float distance2 = (simPosition - position).perp2();
    if (distance2 < minDistance2) {
      minDistance2 = distance2;
      const LocalVector momentum = simHit.momentumAtEntry();
      hit_.simhit = {simPosition.x(),
                     simPosition.y(),
                     std::atan2(momentum.z(), momentum.x()),
                     std::atan2(momentum.z(), momentum.y()),
                     std::atan2(momentum.x(), momentum.y())};
    }
  }
}

void SiPixelLorentzAngle::fillTemplateInfo(const SiPixelTemplateDBObject& templateDB,
                                           SiPixelTemplate& pixelTemplate,
                                           float cotalpha,
                                           float cotbeta) {
  hit_.qScale = kUndefined;
  hit_.rQmQt = kUndefined;
  const auto& templateIDs = templateDB.getTemplateIDs();
  const auto templateID = templateIDs.find(hit_.detId);
  if (templateID == templateIDs.end())
    return;
  const float locBx = (cotbeta < 0.f) ? -1.f : 1.f;
  const float locBz = (cotalpha < 0.f) ? -locBx : locBx;
  pixelTemplate.interpolate(templateID->second, cotalpha, cotbeta, locBz, locBx);
  hit_.qScale = pixelTemplate.qscale();
  hit_.rQmQt = pixelTemplate.r_qMeas_qTrue();
}

void SiPixelLorentzAngle::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  desc.setComment("Writes the trees used for the offline SiPixel Lorentz angle measurement");
  desc.add<edm::InputTag>("src", edm::InputTag("TrackRefitter"))->setComment("trajectory-track association map");
  desc.add<double>("ptMin", 3.)->setComment("minimum track pT [GeV]");
  desc.add<bool>("simData", false)->setComment("fill the simhit branch; needs the pixel digi-sim links and sim hits");

  edm::ParameterSetDescription associator;
  associator.add<bool>("associatePixel", true);
  associator.add<bool>("associateStrip", false);
  associator.add<bool>("usePhase2Tracker", false);
  associator.add<bool>("associateRecoTracks", false);
  associator.add<bool>("associateHitbySimTrack", false);
  associator.add<edm::InputTag>("pixelSimLinkSrc", edm::InputTag("simSiPixelDigis"));
  associator.add<std::vector<std::string>>("ROUList",
                                           {"TrackerHitsPixelBarrelLowTof",
                                            "TrackerHitsPixelBarrelHighTof",
                                            "TrackerHitsPixelEndcapLowTof",
                                            "TrackerHitsPixelEndcapHighTof"});
  desc.add<edm::ParameterSetDescription>("associator", associator)
      ->setComment("configuration of the rechit to simhit association, used only if simData = True");
  descriptions.addWithDefaultLabel(desc);
}

DEFINE_FWK_MODULE(SiPixelLorentzAngle);
