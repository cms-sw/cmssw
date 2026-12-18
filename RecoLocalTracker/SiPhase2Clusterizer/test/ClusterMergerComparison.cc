/*
 * Compares, cluster by cluster, a "test" collection (masked digis -> front end like
 * clusterizer -> merger) with a "reference" collection made from the same digis without
 * masking, size cap or chip splitting.
 *
 * Both come from the same digis, the test one without the digis on bad strips, so in each
 * module column every strip of a test cluster is either a strip of a reference cluster or
 * a bridged bad strip, and every reference strip missing from the test clusters is bad.
 * Overlapping test and reference clusters are grouped, and each group is classified:
 *
 *   Unchanged        1 test = 1 reference, no bad strip inside
 *   Recovered        1 test = 1 reference, with a bad strip inside (bridged correctly)
 *   EdgeLoss         1 test inside 1 reference, the missing edge strips are bad
 *   Lost             no test cluster, all strips of the reference cluster are bad
 *   UnrecoveredSplit several test clusters inside 1 reference (bad block > maxBadStrips)
 *   BeneficialMerge  1 test spanning several reference clusters that share a SimTrack
 *   WrongMerge       1 test spanning several reference clusters from different particles
 *   Complex          several test and several reference clusters
 *   Inconsistent     any strip difference not explained by bad strips, or a gap the merger
 *                    should have bridged: a bug in the masker, clusterizer or merger
 */

#include "CommonTools/UtilAlgos/interface/TFileService.h"
#include "CommonTools/Utils/interface/TFileDirectory.h"
#include "CondFormats/DataRecord/interface/SiPhase2OuterTrackerCondDataRecords.h"
#include "CondFormats/SiStripObjects/interface/SiStripBadStrip.h"
#include "DataFormats/Common/interface/DetSetVector.h"
#include "DataFormats/Common/interface/DetSetVectorNew.h"
#include "DataFormats/Phase2TrackerCluster/interface/Phase2TrackerCluster1D.h"
#include "DataFormats/Phase2TrackerDigi/interface/Phase2TrackerDigi.h"
#include "DataFormats/TrackerCommon/interface/TrackerTopology.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/EventSetup.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Framework/interface/one/EDAnalyzer.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/ServiceRegistry/interface/Service.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "Geometry/CommonTopologies/interface/GeomDet.h"
#include "Geometry/CommonTopologies/interface/PixelGeomDetUnit.h"
#include "Geometry/Records/interface/TrackerDigiGeometryRecord.h"
#include "Geometry/Records/interface/TrackerTopologyRcd.h"
#include "Geometry/TrackerGeometryBuilder/interface/TrackerGeometry.h"
#include "SimDataFormats/Track/interface/SimTrackContainer.h"
#include "SimDataFormats/TrackerDigiSimLink/interface/PixelDigiSimLink.h"
#include "SimDataFormats/TrackingHit/interface/PSimHitContainer.h"

#include <TH1D.h>
#include <TH1F.h>
#include <TH2D.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iterator>
#include <limits>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {
  enum Category {
    kUnchanged,
    kRecovered,
    kEdgeLoss,
    kLost,
    kUnrecoveredSplit,
    kBeneficialMerge,
    kWrongMerge,
    kComplex,
    kInconsistent,
    kNCategories
  };
  const std::array<std::string, kNCategories> kCategoryNames = {{"Unchanged",
                                                                 "Recovered",
                                                                 "EdgeLoss",
                                                                 "Lost",
                                                                 "UnrecoveredSplit",
                                                                 "BeneficialMerge",
                                                                 "WrongMerge",
                                                                 "Complex",
                                                                 "Inconsistent"}};

  enum ModuleKind { kPSP, kPSS, k2S, kNModuleKinds };
  const std::array<std::string, kNModuleKinds> kModuleKindNames = {{"PSP", "PSS", "2S"}};

  // barrel layers 1-6, then endcap disks 1-5
  constexpr int kNLayerBins = 11;

  // A cluster as a half-open row interval [first, last) in one column
  struct Piece {
    int first;
    int last;
    const Phase2TrackerCluster1D* cluster;
  };

  using TrackIds = std::vector<unsigned int>;  // sorted, unique

  bool shareTrack(const TrackIds& one, const TrackIds& other) {
    auto i = one.begin();
    auto j = other.begin();
    while (i != one.end() && j != other.end()) {
      if (*i == *j)
        return true;
      if (*i < *j)
        ++i;
      else
        ++j;
    }
    return false;
  }
}  // namespace

class Phase2TrackerClusterMergerComparison : public edm::one::EDAnalyzer<edm::one::SharedResources> {
public:
  explicit Phase2TrackerClusterMergerComparison(const edm::ParameterSet&);
  void beginJob() override;
  void analyze(const edm::Event&, const edm::EventSetup&) override;
  void endJob() override;
  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);

private:
  struct Histos {
    TH1D* categories;
    TH1D* categoriesHighPt;
    TH2D* categoriesVsLayer;
    TH1D* bridgedStrips;         // bad strips bridged inside one test cluster (merges and Recovered)
    TH1D* edgeLossStrips;        // reference minus test size for EdgeLoss
    TH1D* thresholdBitMismatch;  // Recovered: 0 = same over threshold bit as the reference, 1 = differs
    std::array<TH1F*, kNCategories> residualTest;
    std::array<TH1F*, kNCategories> residualRef;
  };

  // Per module context for one event
  struct Module {
    unsigned int rawId;
    ModuleKind kind;
    int layerBin;
    const GeomDetUnit* geomDet;
    std::vector<std::pair<unsigned int, unsigned int>> bad;  // packed channel intervals, sorted
    std::unordered_map<unsigned int, TrackIds> channelTracks;
    const std::vector<const PSimHit*>* simHits;
  };

  bool isBad(const Module& m, unsigned int channel) const;
  TrackIds tracksOf(const Module& m, const Piece& p, unsigned int column) const;
  bool residual(const Module& m, const Piece& p, unsigned int column, float& dx) const;
  void processGroup(const Module& m,
                    unsigned int column,
                    const std::vector<Piece>& test,
                    const std::vector<Piece>& ref,
                    const std::unordered_map<unsigned int, float>& trackPt);

  const edm::InputTag testTag_;
  const edm::InputTag refTag_;
  const edm::EDGetTokenT<Phase2TrackerCluster1DCollectionNew> testToken_;
  const edm::EDGetTokenT<Phase2TrackerCluster1DCollectionNew> refToken_;
  const edm::EDGetTokenT<edm::DetSetVector<PixelDigiSimLink>> linksToken_;
  const edm::EDGetTokenT<edm::PSimHitContainer> simHitsBarrelToken_;
  const edm::EDGetTokenT<edm::PSimHitContainer> simHitsEndcapToken_;
  const edm::EDGetTokenT<edm::SimTrackContainer> simTracksToken_;
  const edm::ESGetToken<TrackerGeometry, TrackerDigiGeometryRecord> geomToken_;
  const edm::ESGetToken<TrackerTopology, TrackerTopologyRcd> topoToken_;
  const edm::ESGetToken<SiStripBadStrip, SiPhase2OuterTrackerBadStripRcd> badStripToken_;
  const double simTrackMinPt_;
  const int maxBadStrips_;

  std::array<Histos, kNModuleKinds> histos_;
  std::array<std::array<unsigned long, kNCategories>, kNModuleKinds> counts_{};
  std::array<std::array<unsigned long, kNCategories>, kNModuleKinds> countsHighPt_{};
  unsigned long nInconsistentReported_ = 0;
};

Phase2TrackerClusterMergerComparison::Phase2TrackerClusterMergerComparison(const edm::ParameterSet& conf)
    : testTag_(conf.getParameter<edm::InputTag>("test")),
      refTag_(conf.getParameter<edm::InputTag>("reference")),
      testToken_(consumes(testTag_)),
      refToken_(consumes(refTag_)),
      linksToken_(consumes(conf.getParameter<edm::InputTag>("links"))),
      simHitsBarrelToken_(consumes(conf.getParameter<edm::InputTag>("simhitsbarrel"))),
      simHitsEndcapToken_(consumes(conf.getParameter<edm::InputTag>("simhitsendcap"))),
      simTracksToken_(consumes(conf.getParameter<edm::InputTag>("simtracks"))),
      geomToken_(esConsumes()),
      topoToken_(esConsumes()),
      badStripToken_(esConsumes()),
      simTrackMinPt_(conf.getParameter<double>("SimTrackMinPt")),
      maxBadStrips_(conf.getParameter<int>("maxBadStrips")) {
  usesResource(TFileService::kSharedResource);
}

void Phase2TrackerClusterMergerComparison::beginJob() {
  edm::Service<TFileService> fs;
  for (int k = 0; k < kNModuleKinds; ++k) {
    TFileDirectory dir = fs->mkdir(kModuleKindNames[k]);
    Histos& h = histos_[k];
    const std::string sfx = "_" + kModuleKindNames[k];

    h.categories = dir.make<TH1D>(
        ("Categories" + sfx).c_str(), "Reference clusters by category;;groups", kNCategories, 0, kNCategories);
    h.categoriesHighPt = dir.make<TH1D>(("Categories_HighPt" + sfx).c_str(),
                                        "Groups with a SimTrack above SimTrackMinPt;;groups",
                                        kNCategories,
                                        0,
                                        kNCategories);
    h.categoriesVsLayer = dir.make<TH2D>(("Categories_vs_Layer" + sfx).c_str(),
                                         "Categories per layer;;",
                                         kNCategories,
                                         0,
                                         kNCategories,
                                         kNLayerBins,
                                         0,
                                         kNLayerBins);
    for (int c = 0; c < kNCategories; ++c) {
      for (TH1* hist : {static_cast<TH1*>(h.categories), static_cast<TH1*>(h.categoriesHighPt)})
        hist->GetXaxis()->SetBinLabel(c + 1, kCategoryNames[c].c_str());
      h.categoriesVsLayer->GetXaxis()->SetBinLabel(c + 1, kCategoryNames[c].c_str());
    }
    for (int l = 0; l < kNLayerBins; ++l) {
      const std::string label = l < 6 ? "L" + std::to_string(l + 1) : "D" + std::to_string(l - 5);
      h.categoriesVsLayer->GetYaxis()->SetBinLabel(l + 1, label.c_str());
    }

    h.bridgedStrips = dir.make<TH1D>(
        ("BridgedBadStrips" + sfx).c_str(), "Bad strips bridged in one test cluster;strips;clusters", 10, -0.5, 9.5);
    h.edgeLossStrips =
        dir.make<TH1D>(("EdgeLoss_Strips" + sfx).c_str(), "Strips lost at the edges;strips;clusters", 10, -0.5, 9.5);
    h.thresholdBitMismatch = dir.make<TH1D>(("Recovered_ThresholdBitMismatch" + sfx).c_str(),
                                            "Over threshold bit differs from the reference;mismatch;clusters",
                                            2,
                                            -0.5,
                                            1.5);

    TFileDirectory resDir = dir.mkdir("Residuals");
    for (int c = 0; c < kNCategories; ++c) {
      const std::string name = kCategoryNames[c] + sfx;
      h.residualTest[c] =
          resDir.make<TH1F>(("Residual_X_Test_" + name).c_str(),
                            ("Test clusters, " + kCategoryNames[c] + ";x_{cluster} - x_{SimHit} [cm]").c_str(),
                            200,
                            -0.05,
                            0.05);
      h.residualRef[c] =
          resDir.make<TH1F>(("Residual_X_Ref_" + name).c_str(),
                            ("Reference clusters, " + kCategoryNames[c] + ";x_{cluster} - x_{SimHit} [cm]").c_str(),
                            200,
                            -0.05,
                            0.05);
    }
  }
}

bool Phase2TrackerClusterMergerComparison::isBad(const Module& m, unsigned int channel) const {
  // last interval starting at or before channel
  auto it = std::upper_bound(
      m.bad.begin(), m.bad.end(), channel, [](unsigned int ch, const auto& interval) { return ch < interval.first; });
  return it != m.bad.begin() && channel < std::prev(it)->second;
}

TrackIds Phase2TrackerClusterMergerComparison::tracksOf(const Module& m, const Piece& p, unsigned int column) const {
  TrackIds ids;
  for (int row = p.first; row < p.last; ++row) {
    auto it = m.channelTracks.find(Phase2TrackerDigi::pixelToChannel(row, column));
    if (it != m.channelTracks.end())
      ids.insert(ids.end(), it->second.begin(), it->second.end());
  }
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  return ids;
}

bool Phase2TrackerClusterMergerComparison::residual(const Module& m,
                                                    const Piece& p,
                                                    unsigned int column,
                                                    float& dx) const {
  if (!m.simHits)
    return false;
  const TrackIds ids = tracksOf(m, p, column);
  if (ids.empty())
    return false;
  const float center = 0.5f * (p.first + p.last);
  const float x = m.geomDet->topology().localPosition(MeasurementPoint(center, column + 0.5)).x();
  bool found = false;
  for (const PSimHit* hit : *m.simHits) {
    if (!std::binary_search(ids.begin(), ids.end(), hit->trackId()))
      continue;
    const float d = x - hit->localPosition().x();
    if (!found || std::abs(d) < std::abs(dx)) {
      dx = d;
      found = true;
    }
  }
  return found;
}

void Phase2TrackerClusterMergerComparison::processGroup(const Module& m,
                                                        unsigned int column,
                                                        const std::vector<Piece>& test,
                                                        const std::vector<Piece>& ref,
                                                        const std::unordered_map<unsigned int, float>& trackPt) {
  const auto inAny = [](const std::vector<Piece>& pieces, int row) {
    return std::any_of(pieces.begin(), pieces.end(), [row](const Piece& p) { return row >= p.first && row < p.last; });
  };
  const auto bad = [&](int row) { return isBad(m, Phase2TrackerDigi::pixelToChannel(row, column)); };

  int lo = std::numeric_limits<int>::max(), hi = std::numeric_limits<int>::min();
  for (const auto* pieces : {&test, &ref})
    for (const auto& p : *pieces) {
      lo = std::min(lo, p.first);
      hi = std::max(hi, p.last);
    }

  // Every difference between test and reference strips must sit on a bad strip
  bool consistent = !ref.empty();
  for (int row = lo; row < hi && consistent; ++row) {
    const bool inTest = inAny(test, row), inRef = inAny(ref, row);
    if (inTest != inRef && !bad(row))
      consistent = false;
  }
  // Gaps between test clusters the merger should have closed: touching, or a bad block of
  // at most maxBadStrips (consecutive bad strips form one block in the fake payload)
  for (size_t i = 1; i < test.size() && consistent; ++i) {
    const int gap = test[i].first - test[i - 1].last;
    bool allBad = true;
    for (int row = test[i - 1].last; row < test[i].first; ++row)
      allBad &= bad(row);
    if (gap == 0 || (allBad && gap <= maxBadStrips_))
      consistent = false;
  }

  Category cat;
  if (!consistent) {
    cat = kInconsistent;
  } else if (test.empty()) {
    cat = kLost;
  } else if (test.size() == 1 && ref.size() == 1) {
    const Piece& t = test.front();
    const Piece& r = ref.front();
    if (t.first == r.first && t.last == r.last) {
      bool containsBad = false;
      for (int row = t.first; row < t.last; ++row)
        containsBad |= bad(row);
      cat = containsBad ? kRecovered : kUnchanged;
    } else {
      cat = (t.first >= r.first && t.last <= r.last) ? kEdgeLoss : kInconsistent;
    }
  } else if (ref.size() == 1) {
    cat = kUnrecoveredSplit;
  } else if (test.size() == 1) {
    bool chained = true;
    TrackIds previous = tracksOf(m, ref.front(), column);
    for (size_t i = 1; i < ref.size(); ++i) {
      TrackIds current = tracksOf(m, ref[i], column);
      chained &= shareTrack(previous, current);
      previous = std::move(current);
    }
    cat = chained ? kBeneficialMerge : kWrongMerge;
  } else {
    cat = kComplex;
  }

  if (cat == kInconsistent && nInconsistentReported_++ < 20) {
    std::ostringstream os;
    os << "Inconsistent group on module " << m.rawId << " column " << column << ": test";
    for (const auto& p : test)
      os << " [" << p.first << "," << p.last << ")";
    os << " reference";
    for (const auto& p : ref)
      os << " [" << p.first << "," << p.last << ")";
    os << " bad";
    for (int row = lo; row < hi; ++row)
      if (bad(row))
        os << ' ' << row;
    edm::LogWarning("Phase2TrackerClusterMergerComparison") << os.str();
  }

  // Fill
  Histos& h = histos_[m.kind];
  bool highPt = false;
  for (const auto& r : ref)
    for (unsigned int id : tracksOf(m, r, column)) {
      auto pt = trackPt.find(id);
      highPt |= (pt != trackPt.end() && pt->second > simTrackMinPt_);
    }

  ++counts_[m.kind][cat];
  h.categories->Fill(cat);
  if (highPt) {
    ++countsHighPt_[m.kind][cat];
    h.categoriesHighPt->Fill(cat);
  }
  if (m.layerBin >= 0)
    h.categoriesVsLayer->Fill(cat, m.layerBin);

  if (cat != kInconsistent) {
    // the masked digis have none on bad strips, so every bad strip inside a test cluster
    // was bridged by the merger
    for (const auto& t : test) {
      int bridged = 0;
      for (int row = t.first; row < t.last; ++row)
        bridged += bad(row);
      if (bridged > 0)
        h.bridgedStrips->Fill(bridged);
    }
  }
  if (cat == kEdgeLoss)
    h.edgeLossStrips->Fill((ref.front().last - ref.front().first) - (test.front().last - test.front().first));
  if (cat == kRecovered)
    h.thresholdBitMismatch->Fill(test.front().cluster->threshold() != ref.front().cluster->threshold());

  float dx = 0.f;
  for (const auto& t : test)
    if (residual(m, t, column, dx))
      h.residualTest[cat]->Fill(dx);
  for (const auto& r : ref)
    if (residual(m, r, column, dx))
      h.residualRef[cat]->Fill(dx);
}

void Phase2TrackerClusterMergerComparison::analyze(const edm::Event& event, const edm::EventSetup& eventSetup) {
  const auto& testClusters = event.get(testToken_);
  const auto& refClusters = event.get(refToken_);
  const auto& links = event.get(linksToken_);
  const auto& simTracks = event.get(simTracksToken_);
  const auto& tkGeom = eventSetup.getData(geomToken_);
  const auto& tTopo = eventSetup.getData(topoToken_);
  const auto& badStrips = eventSetup.getData(badStripToken_);

  std::unordered_map<unsigned int, float> trackPt;
  for (const auto& track : simTracks)
    trackPt.emplace(track.trackId(), track.momentum().pt());

  // SimHits indexed by module, once per event
  std::unordered_map<unsigned int, std::vector<const PSimHit*>> simHitsByModule;
  for (const auto& token : {simHitsBarrelToken_, simHitsEndcapToken_})
    for (const auto& hit : event.get(token))
      simHitsByModule[hit.detUnitId()].push_back(&hit);

  // All modules with clusters in either collection
  std::vector<unsigned int> detIds;
  for (const auto* coll : {&testClusters, &refClusters})
    for (const auto& ds : *coll)
      detIds.push_back(ds.detId());
  std::sort(detIds.begin(), detIds.end());
  detIds.erase(std::unique(detIds.begin(), detIds.end()), detIds.end());

  for (unsigned int rawId : detIds) {
    const DetId detId(rawId);
    Module m;
    m.rawId = rawId;
    switch (tkGeom.getDetectorType(detId)) {
      case TrackerGeometry::ModuleType::Ph2PSP:
        m.kind = kPSP;
        break;
      case TrackerGeometry::ModuleType::Ph2PSS:
        m.kind = kPSS;
        break;
      case TrackerGeometry::ModuleType::Ph2SS:
        m.kind = k2S;
        break;
      default:
        continue;  // not an outer tracker module
    }
    m.geomDet = tkGeom.idToDetUnit(detId);
    if (!m.geomDet)
      continue;
    const unsigned int layer = tTopo.layer(detId);
    m.layerBin = tTopo.side(detId) == 0 ? int(layer) - 1 : 5 + int(layer);
    if (m.layerBin < 0 || m.layerBin >= kNLayerBins)
      m.layerBin = -1;

    const auto range = badStrips.getRange(rawId);
    for (auto it = range.first; it != range.second; ++it) {
      const auto d = badStrips.decodePhase2(*it);
      m.bad.emplace_back(d.firstStrip, d.firstStrip + d.range);
    }
    std::sort(m.bad.begin(), m.bad.end());

    auto linkSet = links.find(rawId);
    if (linkSet != links.end())
      for (const auto& link : linkSet->data)
        m.channelTracks[link.channel()].push_back(link.SimTrackId());
    for (auto& [channel, ids] : m.channelTracks) {
      std::sort(ids.begin(), ids.end());
      ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    }
    auto hits = simHitsByModule.find(rawId);
    m.simHits = hits != simHitsByModule.end() ? &hits->second : nullptr;

    // Clusters of both collections as row intervals, ordered by (column, first row)
    struct Entry {
      unsigned int column;
      Piece piece;
      bool isTest;
    };
    std::vector<Entry> entries;
    const auto addClusters = [&](const Phase2TrackerCluster1DCollectionNew& coll, bool isTest) {
      auto ds = coll.find(rawId);
      if (ds == coll.end())
        return;
      for (const auto& cl : *ds)
        entries.push_back({cl.column(), {int(cl.firstRow()), int(cl.firstRow() + cl.size()), &cl}, isTest});
    };
    addClusters(testClusters, true);
    addClusters(refClusters, false);
    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
      return std::tie(a.column, a.piece.first) < std::tie(b.column, b.piece.first);
    });

    // Sweep: clusters sharing at least one strip of the same column form a group
    std::vector<Piece> test, ref;
    unsigned int column = 0;
    int groupEnd = std::numeric_limits<int>::min();
    auto flush = [&]() {
      if (!test.empty() || !ref.empty())
        processGroup(m, column, test, ref, trackPt);
      test.clear();
      ref.clear();
    };
    for (const auto& e : entries) {
      if (e.column != column || e.piece.first >= groupEnd) {
        flush();
        column = e.column;
        groupEnd = e.piece.last;
      } else {
        groupEnd = std::max(groupEnd, e.piece.last);
      }
      (e.isTest ? test : ref).push_back(e.piece);
    }
    flush();
  }
}

void Phase2TrackerClusterMergerComparison::endJob() {
  std::ostringstream os;

  os << "[" << moduleDescription().moduleLabel() << "] test " << testTag_.encode() << " vs reference "
     << refTag_.encode() << '\n';
  os << "Cluster merger comparison: groups per category (all / with a SimTrack above " << simTrackMinPt_ << " GeV)\n";
  os << std::left << std::setw(18) << "category";
  for (int k = 0; k < kNModuleKinds; ++k)
    os << std::right << std::setw(20) << kModuleKindNames[k];
  os << '\n';
  for (int c = 0; c < kNCategories; ++c) {
    os << std::left << std::setw(18) << kCategoryNames[c];
    for (int k = 0; k < kNModuleKinds; ++k) {
      std::ostringstream cell;
      cell << counts_[k][c] << " / " << countsHighPt_[k][c];
      os << std::right << std::setw(20) << cell.str();
    }
    os << '\n';
  }
  for (int k = 0; k < kNModuleKinds; ++k) {
    unsigned long total = 0;
    for (int c = 0; c < kNCategories; ++c)
      total += counts_[k][c];
    if (total == 0)
      continue;
    const auto& n = counts_[k];
    os << kModuleKindNames[k] << ": exactly reproduced " << std::fixed << std::setprecision(2)
       << 100. * (n[kUnchanged] + n[kRecovered]) / total << "%, wrong merges " << 100. * n[kWrongMerge] / total
       << "%, beneficial/wrong merges " << n[kBeneficialMerge] << "/" << n[kWrongMerge] << ", inconsistent "
       << n[kInconsistent] << '\n';
  }
  edm::LogVerbatim("Phase2TrackerClusterMergerComparison") << os.str();
}

void Phase2TrackerClusterMergerComparison::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  desc.add<edm::InputTag>("test", edm::InputTag("siPhase2ClustersMerged"));
  desc.add<edm::InputTag>("reference", edm::InputTag("siPhase2ClustersRef"));
  desc.add<edm::InputTag>("links", edm::InputTag("simSiPixelDigis", "Tracker"));
  desc.add<edm::InputTag>("simhitsbarrel", edm::InputTag("g4SimHits", "TrackerHitsPixelBarrelLowTof"));
  desc.add<edm::InputTag>("simhitsendcap", edm::InputTag("g4SimHits", "TrackerHitsPixelEndcapLowTof"));
  desc.add<edm::InputTag>("simtracks", edm::InputTag("g4SimHits"));
  desc.add<double>("SimTrackMinPt", 2.);
  desc.add<int>("maxBadStrips", 1)->setComment("must match the merger's maxBadStrips");
  descriptions.add("phase2TrackerClusterMergerComparison", desc);
}

DEFINE_FWK_MODULE(Phase2TrackerClusterMergerComparison);
