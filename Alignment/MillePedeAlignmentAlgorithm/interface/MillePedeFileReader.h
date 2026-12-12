#ifndef ALIGNMENT_MILLEPEDEALIGNMENTALGORITHM_INTERFACE_MILLEPEDEFILEREADER_H_
#define ALIGNMENT_MILLEPEDEALIGNMENTALGORITHM_INTERFACE_MILLEPEDEFILEREADER_H_

/*** system includes ***/
#include <array>
#include <bitset>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>
#include <iostream>

/*** core framework functionality ***/
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"

/*** Alignment ***/
#include "Alignment/MillePedeAlignmentAlgorithm/interface/PedeLabelerBase.h"
#include "CondFormats/PCLConfig/interface/AlignPCLThresholdsHG.h"
#include "Geometry/TrackerGeometryBuilder/interface/PixelTopologyMap.h"

/*** Quality ****/
#include "CondFormats/SiPixelObjects/interface/SiPixelQuality.h"

struct mpPCLresults {
private:
  bool m_isHG;
  bool m_isDBUpdated;
  bool m_isDBUpdateVetoed;
  int m_nRecords;
  int m_exitCode;
  std::string m_exitMessage;
  std::bitset<4> m_updateBits;

public:
  mpPCLresults(bool isDBUpdated,
               bool isDBUpdateVetoed,
               int nRecords,
               int exitCode,
               std::string exitMessage,
               std::bitset<4> updateBits,
               bool isHG)
      : m_isHG(isHG),
        m_isDBUpdated(isDBUpdated),
        m_isDBUpdateVetoed(isDBUpdateVetoed),
        m_nRecords(nRecords),
        m_exitCode(exitCode),
        m_exitMessage(exitMessage),
        m_updateBits(updateBits) {}

  const bool isHighGranularity() { return m_isHG; }
  const bool getDBUpdated() { return m_isDBUpdated; }
  const bool getDBVetoed() { return m_isDBUpdateVetoed; }
  const bool exceedsThresholds() { return m_updateBits.test(0); }
  const bool exceedsCutoffs() { return m_updateBits.test(1); }
  const bool exceedsMaxError() { return m_updateBits.test(2); }
  const bool belowSignificance() { return m_updateBits.test(3); }
  const int getNRecords() { return m_nRecords; }
  const int getExitCode() { return m_exitCode; }
  const std::string getExitMessage() { return m_exitMessage; }

  void print() {
    edm::LogInfo("MillePedeFileReader") << " is DB updated: " << m_isDBUpdated
                                        << " is DB update vetoed: " << m_isDBUpdateVetoed << " nRecords: " << m_nRecords
                                        << " exitCode: " << m_exitCode << " (" << m_exitMessage << ")" << std::endl;
  }
};

class MillePedeFileReader {
  //========================== PUBLIC METHODS ==================================
public:  //====================================================================
  explicit MillePedeFileReader(const edm::ParameterSet&,
                               const std::shared_ptr<const PedeLabelerBase>&,
                               const std::shared_ptr<const AlignPCLThresholdsHG>&,
                               const std::shared_ptr<const PixelTopologyMap>&,
                               const std::shared_ptr<const SiPixelQuality>&);

  virtual ~MillePedeFileReader() = default;

  static void fillPSetDescription(edm::ParameterSetDescription& desc);

  void read();
  bool storeAlignments();

  // The HG containers are std::vector<double>, sized from the geometry in read():
  // getNumberOfHGAlignables() gives their length (820 for Phase-1, a few thousand for Phase-2).
  enum { SIZE_LG_STRUCTS = 6 };

  const std::array<double, SIZE_LG_STRUCTS>& getXobs() const { return Xobs_; }
  const std::array<double, SIZE_LG_STRUCTS>& getXobsErr() const { return XobsErr_; }
  const std::array<double, SIZE_LG_STRUCTS>& getTXobs() const { return tXobs_; }
  const std::array<double, SIZE_LG_STRUCTS>& getTXobsErr() const { return tXobsErr_; }

  const std::array<double, SIZE_LG_STRUCTS>& getYobs() const { return Yobs_; }
  const std::array<double, SIZE_LG_STRUCTS>& getYobsErr() const { return YobsErr_; }
  const std::array<double, SIZE_LG_STRUCTS>& getTYobs() const { return tYobs_; }
  const std::array<double, SIZE_LG_STRUCTS>& getTYobsErr() const { return tYobsErr_; }

  const std::array<double, SIZE_LG_STRUCTS>& getZobs() const { return Zobs_; }
  const std::array<double, SIZE_LG_STRUCTS>& getZobsErr() const { return ZobsErr_; }
  const std::array<double, SIZE_LG_STRUCTS>& getTZobs() const { return tZobs_; }
  const std::array<double, SIZE_LG_STRUCTS>& getTZobsErr() const { return tZobsErr_; }

  const std::vector<double>& getXobs_HG() const { return Xobs_HG_; }
  const std::vector<double>& getXobsErr_HG() const { return XobsErr_HG_; }
  const std::vector<double>& getTXobs_HG() const { return tXobs_HG_; }
  const std::vector<double>& getTXobsErr_HG() const { return tXobsErr_HG_; }

  const std::vector<double>& getYobs_HG() const { return Yobs_HG_; }
  const std::vector<double>& getYobsErr_HG() const { return YobsErr_HG_; }
  const std::vector<double>& getTYobs_HG() const { return tYobs_HG_; }
  const std::vector<double>& getTYobsErr_HG() const { return tYobsErr_HG_; }

  const std::vector<double>& getZobs_HG() const { return Zobs_HG_; }
  const std::vector<double>& getZobsErr_HG() const { return ZobsErr_HG_; }
  const std::vector<double>& getTZobs_HG() const { return tZobs_HG_; }
  const std::vector<double>& getTZobsErr_HG() const { return tZobsErr_HG_; }

  /// number of HG alignables (ladders + panels) indexed for the current geometry
  int getNumberOfHGAlignables() const { return nHG_; }

  /// HG partitions in the order they are laid out in the *_HG vectors, as
  /// (label, number of alignables): "Layer1".."Layer4", "Disk-N".."Disk-1",
  /// "Disk1".."DiskN" with N = 3 (Phase-1) or 12 (Phase-2). Filled by read().
  const std::vector<std::pair<std::string, int>>& getHGPartitionLayout() const { return hgLayout_; }

  /// names of the HG partitions (keys of getResultsHG(), e.g. "TPEPanelDiskM12"), in the layout order
  const std::vector<std::string>& getHGPartitionNames() const { return hgPartitionNames_; }

  /// true if the AlignableTracker is a Phase-2 (Inner Tracker) geometry
  bool isPhase2() const { return isPhase2_; }

  const AlignPCLThresholdsHG::threshold_map getThresholdMap() const { return theThresholds_.get()->getThreshold_Map(); }

  const int binariesAmount() const { return binariesAmount_; }

  const mpPCLresults getResults() const {
    return mpPCLresults(updateDB_, vetoUpdateDB_, Nrec_, exitCode_, exitMessage_, updateBits_, isHG_);
  }

  const std::map<std::string, std::array<bool, 6>>& getResultsHG() const { return fractionExceeded_; }

private:
  //========================= PRIVATE ENUMS ====================================
  //============================================================================

  // Values 0..15 are unchanged from the Phase-1 implementation so that the
  // low-granularity indexing (Xobs_[detIndex]) and the DQM binning stay valid.
  // Phase-2 IT forward disks (TFPX 1-8, TEPX 9-12 per side) are appended.
  enum class PclHLS : int {
    NotInPCL = -1,
    TPEHalfCylinderXplusZminus = 0,
    TPEHalfCylinderXminusZminus = 1,
    TPBHalfBarrelXplus = 2,
    TPBHalfBarrelXminus = 3,
    TPEHalfCylinderXplusZplus = 4,
    TPEHalfCylinderXminusZplus = 5,
    TPBLadderLayer1 = 6,
    TPBLadderLayer2 = 7,
    TPBLadderLayer3 = 8,
    TPBLadderLayer4 = 9,
    TPEPanelDisk1 = 10,
    TPEPanelDisk2 = 11,
    TPEPanelDisk3 = 12,
    TPEPanelDiskM1 = 13,
    TPEPanelDiskM2 = 14,
    TPEPanelDiskM3 = 15,
    // --- Phase-2 Inner Tracker only ---
    TPEPanelDisk4 = 16,
    TPEPanelDisk5 = 17,
    TPEPanelDisk6 = 18,
    TPEPanelDisk7 = 19,
    TPEPanelDisk8 = 20,
    TPEPanelDisk9 = 21,
    TPEPanelDisk10 = 22,
    TPEPanelDisk11 = 23,
    TPEPanelDisk12 = 24,
    TPEPanelDiskM4 = 25,
    TPEPanelDiskM5 = 26,
    TPEPanelDiskM6 = 27,
    TPEPanelDiskM7 = 28,
    TPEPanelDiskM8 = 29,
    TPEPanelDiskM9 = 30,
    TPEPanelDiskM10 = 31,
    TPEPanelDiskM11 = 32,
    TPEPanelDiskM12 = 33,
  };

  static constexpr int kMaxDiskPhase1 = 3;
  static constexpr int kMaxDiskPhase2 = 12;

  //========================= PRIVATE METHODS ==================================
  //============================================================================

  void readMillePedeEndFile();
  void readMillePedeLogFile();
  void readMillePedeResultFile();
  PclHLS getHLS(const Alignable*);
  std::string getStringFromHLS(PclHLS HLS);
  int getIndexForHG(align::ID id, PclHLS HLS);
  void initializeIndexHelper();
  bool isAlignableActive(const Alignable* alignable, const std::shared_ptr<const SiPixelQuality>& pixelQual);

  // Phase-2 additions
  void initializeIndexHelperPhase1();
  void initializeIndexHelperPhase2();
  static const std::array<PclHLS, kMaxDiskPhase2>& panelHLSs(bool plusZ);
  PclHLS panelHLSFromSignedDisk(int signedDisk) const;
  static int signedDiskFromPanelHLS(PclHLS HLS);
  static bool isLadderHLS(PclHLS HLS);
  static bool isPanelHLS(PclHLS HLS);
  std::vector<PclHLS> orderedHGPartitions() const;
  static std::string hgLayoutLabel(PclHLS HLS);
  static void collectByType(const Alignable* root, align::StructureType type, std::vector<const Alignable*>& out);

  //========================== PRIVATE DATA ====================================
  //============================================================================

  // pede labeler plugin
  const std::shared_ptr<const PedeLabelerBase> pedeLabeler_;

  // thresholds from DB
  const std::shared_ptr<const AlignPCLThresholdsHG> theThresholds_;

  // PixelTopologyMap
  const std::shared_ptr<const PixelTopologyMap> pixelTopologyMap_;

  // switch to ignor inactive alignables when vetoing
  const bool ignoreInactiveAlignables_;

  // SiPixelQuality (may be null, e.g. Phase-2)
  const std::shared_ptr<const SiPixelQuality> quality_;

  // input directory name
  std::string dirName_;

  // file-names
  const std::string millePedeEndFile_;
  const std::string millePedeLogFile_;
  const std::string millePedeResFile_;

  // conversion factors: cm to um & rad to urad
  static constexpr std::array<double, 6> multiplier_ = {{10000.,      // X
                                                         10000.,      // Y
                                                         10000.,      // Z
                                                         1000000.,    // tX
                                                         1000000.,    // tY
                                                         1000000.}};  // tZ

  bool updateDB_{false};
  bool vetoUpdateDB_{false};
  const bool isHG_;

  // detected from the AlignableTracker geometry
  bool isPhase2_{false};

  // stores in a compact format the 4 decisions:
  // 1st bit: exceeds maximum thresholds
  // 2nd bit: exceeds cutoffs (significant movement)
  // 3rd bit: exceeds maximum errors
  // 4th bit: is below the significance
  std::bitset<4> updateBits_;

  // pede binaries available
  int binariesAmount_{0};

  // Fraction threshold booleans for HG alignment
  std::map<std::string, std::array<bool, 6>> fractionExceeded_;

  int Nrec_{0};
  int exitCode_{-1};
  std::string exitMessage_{""};

  std::array<double, SIZE_LG_STRUCTS> Xobs_ = std::array<double, SIZE_LG_STRUCTS>();
  std::array<double, SIZE_LG_STRUCTS> XobsErr_ = std::array<double, SIZE_LG_STRUCTS>();
  std::array<double, SIZE_LG_STRUCTS> tXobs_ = std::array<double, SIZE_LG_STRUCTS>();
  std::array<double, SIZE_LG_STRUCTS> tXobsErr_ = std::array<double, SIZE_LG_STRUCTS>();

  std::array<double, SIZE_LG_STRUCTS> Yobs_ = std::array<double, SIZE_LG_STRUCTS>();
  std::array<double, SIZE_LG_STRUCTS> YobsErr_ = std::array<double, SIZE_LG_STRUCTS>();
  std::array<double, SIZE_LG_STRUCTS> tYobs_ = std::array<double, SIZE_LG_STRUCTS>();
  std::array<double, SIZE_LG_STRUCTS> tYobsErr_ = std::array<double, SIZE_LG_STRUCTS>();

  std::array<double, SIZE_LG_STRUCTS> Zobs_ = std::array<double, SIZE_LG_STRUCTS>();
  std::array<double, SIZE_LG_STRUCTS> ZobsErr_ = std::array<double, SIZE_LG_STRUCTS>();
  std::array<double, SIZE_LG_STRUCTS> tZobs_ = std::array<double, SIZE_LG_STRUCTS>();
  std::array<double, SIZE_LG_STRUCTS> tZobsErr_ = std::array<double, SIZE_LG_STRUCTS>();

  // HG results, indexed by getIndexForHG() - 1; sized in initializeIndexHelper()
  std::vector<double> Xobs_HG_;
  std::vector<double> XobsErr_HG_;
  std::vector<double> tXobs_HG_;
  std::vector<double> tXobsErr_HG_;

  std::vector<double> Yobs_HG_;
  std::vector<double> YobsErr_HG_;
  std::vector<double> tYobs_HG_;
  std::vector<double> tYobsErr_HG_;

  std::vector<double> Zobs_HG_;
  std::vector<double> ZobsErr_HG_;
  std::vector<double> tZobs_HG_;
  std::vector<double> tZobsErr_HG_;

  int nHG_{0};
  std::vector<std::pair<std::string, int>> hgLayout_;
  std::vector<std::string> hgPartitionNames_;

  // per HG partition: (offset of the x<0 half, offset of the x>0 half)
  std::unordered_map<PclHLS, std::pair<int, int>> indexHelper;

  // Phase-2 only: dense 1-based HG index per alignable id
  std::map<align::ID, int> hgIndexById_;
};

const std::array<std::string, 8> coord_str = {{"X", "Y", "Z", "theta_X", "theta_Y", "theta_Z", "extra_DOF", "none"}};
inline std::ostream& operator<<(std::ostream& os, const AlignPCLThresholdsHG::coordType& c) {
  if (c >= AlignPCLThresholdsHG::endOfTypes || c < AlignPCLThresholdsHG::X)
    return os << "unrecongnized coordinate";
  return os << coord_str[c];
}

#endif /* ALIGNMENT_MILLEPEDEALIGNMENTALGORITHM_INTERFACE_MILLEPEDEFILEREADER_H_ */
