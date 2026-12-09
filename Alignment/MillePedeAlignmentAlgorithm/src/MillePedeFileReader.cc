/*** Header file ***/
#include "Alignment/MillePedeAlignmentAlgorithm/interface/MillePedeFileReader.h"
#include "Alignment/CommonAlignment/interface/AlignableObjectId.h"

/*** system includes ***/
#include <algorithm>
#include <cmath>  // include floating-point std::abs functions
#include <fstream>
#include <sstream>
#include <tuple>

/*** Alignment ***/
#include "Alignment/TrackerAlignment/interface/AlignableTracker.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"

/*** DetId ***/
#include "DataFormats/DetId/interface/DetId.h"
#include "DataFormats/SiPixelDetId/interface/PixelSubdetector.h"

/*** ROOT (Form) ***/
#include "TString.h"

//=============================================================================
//===   PUBLIC METHOD IMPLEMENTATION                                        ===
//=============================================================================

MillePedeFileReader::MillePedeFileReader(const edm::ParameterSet& config,
                                         const std::shared_ptr<const PedeLabelerBase>& pedeLabeler,
                                         const std::shared_ptr<const AlignPCLThresholdsHG>& theThresholds,
                                         const std::shared_ptr<const PixelTopologyMap>& pixelTopologyMap,
                                         const std::shared_ptr<const SiPixelQuality>& pixelQualityMap)
    : pedeLabeler_(pedeLabeler),
      theThresholds_(theThresholds),
      pixelTopologyMap_(pixelTopologyMap),
      ignoreInactiveAlignables_(config.getParameter<bool>("ignoreInactiveAlignables")),
      quality_(pixelQualityMap),
      dirName_(config.getParameter<std::string>("fileDir")),
      millePedeEndFile_(config.getParameter<std::string>("millePedeEndFile")),
      millePedeLogFile_(config.getParameter<std::string>("millePedeLogFile")),
      millePedeResFile_(config.getParameter<std::string>("millePedeResFile")),
      isHG_(config.getParameter<bool>("isHG")) {
  if (!dirName_.empty() && dirName_.find_last_of('/') != dirName_.size() - 1)
    dirName_ += '/';  // may need '/'

  // Detect the tracker geometry flavour from the AlignableTracker. The
  // Phase-2 Inner Tracker re-uses the align::TPB*/TPE* structure types, but
  // with a different numbering scheme (4 layers, 12 forward disks per side),
  // so several look-ups below have to branch on this.
  const auto* tracker = pedeLabeler_ ? pedeLabeler_->alignableTracker() : nullptr;
  if (tracker) {
    isPhase2_ = (tracker->objectIdProvider().geometry() == AlignableObjectId::Geometry::PhaseII);
  }
  edm::LogInfo("MillePedeFileReader") << "Detected tracker geometry: " << (isPhase2_ ? "Phase-2" : "Phase-0/1");
}

void MillePedeFileReader::read() {
  if (isHG_) {
    initializeIndexHelper();
  }
  readMillePedeEndFile();
  readMillePedeLogFile();
  readMillePedeResultFile();
}

bool MillePedeFileReader::storeAlignments() { return (updateDB_ && !vetoUpdateDB_); }

//=============================================================================
//===   PRIVATE METHOD IMPLEMENTATION                                       ===
//=============================================================================
void MillePedeFileReader::readMillePedeEndFile() {
  std::ifstream endFile;
  endFile.open((dirName_ + millePedeEndFile_).c_str());

  if (endFile.is_open()) {
    edm::LogInfo("MillePedeFileReader") << "Reading millepede end-file";
    std::string line;
    getline(endFile, line);
    std::string trash;
    if (line.find("-1") != std::string::npos) {
      getline(endFile, line);
      exitMessage_ = line;
      std::istringstream iss(line);
      iss >> exitCode_ >> trash;
      edm::LogInfo("MillePedeFileReader")
          << " Pede exit code is: " << exitCode_ << " (" << exitMessage_ << ")" << std::endl;
    } else {
      exitMessage_ = line;
      std::istringstream iss(line);
      iss >> exitCode_ >> trash;
      edm::LogInfo("MillePedeFileReader")
          << " Pede exit code is: " << exitCode_ << " (" << exitMessage_ << ")" << std::endl;
    }
  } else {
    edm::LogError("MillePedeFileReader") << "Could not read millepede end-file.";
    exitMessage_ = "no exit code found";
  }
}

void MillePedeFileReader::readMillePedeLogFile() {
  std::ifstream logFile;
  logFile.open((dirName_ + millePedeLogFile_).c_str());

  if (logFile.is_open()) {
    edm::LogInfo("MillePedeFileReader") << "Reading millepede log-file";
    std::string line;

    while (getline(logFile, line)) {
      std::string Nrec_string = "NREC =";
      std::string Binaries_string = "C_binary";

      if (line.find(Nrec_string) != std::string::npos) {
        std::istringstream iss(line);
        std::string trash;
        iss >> trash >> trash >> Nrec_;

        if (Nrec_ < theThresholds_->getNrecords()) {
          edm::LogInfo("MillePedeFileReader")
              << "Number of records used " << theThresholds_->getNrecords() << std::endl;
          updateDB_ = false;
        }
      }

      if (line.find(Binaries_string) != std::string::npos) {
        binariesAmount_ += 1;
      }
    }
  } else {
    edm::LogError("MillePedeFileReader") << "Could not read millepede log-file.";

    updateDB_ = false;
    Nrec_ = 0;
  }
}

void MillePedeFileReader::readMillePedeResultFile() {
  // cutoffs by coordinate and by alignable
  std::map<std::string, std::array<float, 6>> cutoffs_;
  std::map<std::string, std::array<float, 6>> significances_;
  std::map<std::string, std::array<float, 6>> thresholds_;
  std::map<std::string, std::array<float, 6>> errors_;
  std::map<std::string, std::array<float, 6>> fractions_;

  std::map<std::string, std::array<int, 6>> countsAbove_;
  std::map<std::string, std::array<int, 6>> countsTotal_;

  // use the geometry of the tracker we are attached to when printing structure names
  AlignableObjectId alignableObjectId{isPhase2_ ? AlignableObjectId::Geometry::PhaseII
                                                : AlignableObjectId::Geometry::General};

  std::vector<std::string> alignables_ = theThresholds_->getAlignableList();
  for (auto& ali : alignables_) {
    cutoffs_[ali] = theThresholds_->getCut(ali);
    significances_[ali] = theThresholds_->getSigCut(ali);
    thresholds_[ali] = theThresholds_->getMaxMoveCut(ali);
    errors_[ali] = theThresholds_->getMaxErrorCut(ali);
    if (theThresholds_->hasFloatMap(ali)) {
      fractions_[ali] = theThresholds_->getFractionCut(ali);
      countsAbove_[ali] = {{0, 0, 0, 0, 0, 0}};
      countsTotal_[ali] = {{0, 0, 0, 0, 0, 0}};
    }
  }

  updateDB_ = false;
  vetoUpdateDB_ = false;
  std::ifstream resFile;
  resFile.open((dirName_ + millePedeResFile_).c_str());

  if (resFile.is_open()) {
    edm::LogInfo("MillePedeFileReader") << "Reading millepede result-file";

    std::string line;
    getline(resFile, line);  // drop first line

    while (getline(resFile, line)) {
      std::istringstream iss(line);

      std::vector<std::string> tokens;
      std::string token;
      while (iss >> token) {
        tokens.push_back(token);
      }

      auto alignableLabel = std::stoul(tokens[0]);
      const auto alignable = pedeLabeler_->alignableFromLabel(alignableLabel);
      auto det = getHLS(alignable);

      // check if the modules associated to the alignable are active
      const bool active = isAlignableActive(alignable, quality_);

      int detIndex = static_cast<int>(det);
      auto alignableIndex = alignableLabel % 10 - 1;

      // Every alignable in the result file must belong to a PCL partition, otherwise its movement would
      // escape the threshold checks: stop, as getStringFromHLS always did.
      if (det == PclHLS::NotInPCL) {
        cms::Exception ex("LogicError");
        ex << "@SUB=MillePedeFileReader::readMillePedeResultFile\n"
           << "Alignable label " << alignableLabel << " is not part of any PCL partition";
        if (alignable)
          ex << " (" << alignableObjectId.idToString(alignable->alignableObjectId()) << ", ID " << alignable->id()
             << ")";
        throw ex;
      }

      std::string detLabel = getStringFromHLS(det);

      if (!active) {
        edm::LogPrint("MillePedeFileReader") << "Alignable :" << detLabel << " is inactive";
      }

      if (tokens.size() > 4 /*3*/) {
        countsTotal_[detLabel][alignableIndex]++;  //Count aligned modules/ladders per structure

        const auto paramNum = pedeLabeler_->paramNumFromLabel(alignableLabel);
        align::StructureType type = alignable->alignableObjectId();
        align::ID id = alignable->id();

        double ObsMove = std::stof(tokens[3]) * multiplier_[alignableIndex];
        double ObsErr = std::stof(tokens[4]) * multiplier_[alignableIndex];

        auto coord = static_cast<AlignPCLThresholdsHG::coordType>(alignableIndex);

        if (type != align::TPBLadder && type != align::TPEPanel) {
          switch (coord) {
            case AlignPCLThresholdsHG::X:
              Xobs_[detIndex] = ObsMove;
              XobsErr_[detIndex] = ObsErr;
              break;
            case AlignPCLThresholdsHG::Y:
              Yobs_[detIndex] = ObsMove;
              YobsErr_[detIndex] = ObsErr;
              break;
            case AlignPCLThresholdsHG::Z:
              Zobs_[detIndex] = ObsMove;
              ZobsErr_[detIndex] = ObsErr;
              break;
            case AlignPCLThresholdsHG::theta_X:
              tXobs_[detIndex] = ObsMove;
              tXobsErr_[detIndex] = ObsErr;
              break;
            case AlignPCLThresholdsHG::theta_Y:
              tYobs_[detIndex] = ObsMove;
              tYobsErr_[detIndex] = ObsErr;
              break;
            case AlignPCLThresholdsHG::theta_Z:
              tZobs_[detIndex] = ObsMove;
              tZobsErr_[detIndex] = ObsErr;
              break;
            default:
              edm::LogError("MillePedeFileReader") << "Currently not able to handle DOF " << coord << std::endl;
              break;
          }
        } else {
          const int hgIndex = getIndexForHG(id, det);
          if (hgIndex < 1 || hgIndex > nHG_) {
            throw cms::Exception("LogicError")
                << "@SUB=MillePedeFileReader::readMillePedeResultFile\n"
                << "HG index " << hgIndex << " out of range [1," << nHG_ << "] for " << detLabel << " with ID " << id
                << Form(" %s (subdet %d)", alignableObjectId.idToString(type), DetId(id).subdetId()) << " (" << paramNum
                << ")";
          }
          switch (coord) {
            case AlignPCLThresholdsHG::X:
              Xobs_HG_[hgIndex - 1] = ObsMove;
              XobsErr_HG_[hgIndex - 1] = ObsErr;
              break;
            case AlignPCLThresholdsHG::Y:
              Yobs_HG_[hgIndex - 1] = ObsMove;
              YobsErr_HG_[hgIndex - 1] = ObsErr;
              break;
            case AlignPCLThresholdsHG::Z:
              Zobs_HG_[hgIndex - 1] = ObsMove;
              ZobsErr_HG_[hgIndex - 1] = ObsErr;
              break;
            case AlignPCLThresholdsHG::theta_X:
              tXobs_HG_[hgIndex - 1] = ObsMove;
              tXobsErr_HG_[hgIndex - 1] = ObsErr;
              break;
            case AlignPCLThresholdsHG::theta_Y:
              tYobs_HG_[hgIndex - 1] = ObsMove;
              tYobsErr_HG_[hgIndex - 1] = ObsErr;
              break;
            case AlignPCLThresholdsHG::theta_Z:
              tZobs_HG_[hgIndex - 1] = ObsMove;
              tZobsErr_HG_[hgIndex - 1] = ObsErr;
              break;
            default:
              edm::LogError("MillePedeFileReader") << "Currently not able to handle DOF " << coord << std::endl;
              break;
          }
        }

        edm::LogVerbatim("MillePedeFileReader")
            << " alignableLabel: " << alignableLabel << " with alignableIndex " << alignableIndex << " detIndex "
            << detIndex << "\n"
            << " i.e. detLabel: " << detLabel << " (" << coord << ")\n"
            << " has movement: " << ObsMove << " +/- " << ObsErr << "\n"
            << " cutoff (cutoffs_[" << detLabel << "][" << coord << "]): " << cutoffs_[detLabel][alignableIndex] << "\n"
            << " significance (significances_[" << detLabel << "][" << coord
            << "]): " << significances_[detLabel][alignableIndex] << "\n"
            << " error thresolds (errors_[" << detLabel << "][" << coord << "]): " << errors_[detLabel][alignableIndex]
            << "\n"
            << " max movement (thresholds_[" << detLabel << "][" << coord
            << "]): " << thresholds_[detLabel][alignableIndex] << "\n"
            << " fraction (fractions_[" << detLabel << "][" << coord << "]): " << fractions_[detLabel][alignableIndex]
            << "\n"
            << "=============" << std::endl;

        if (std::abs(ObsMove) > thresholds_[detLabel][alignableIndex]) {
          if (active || ignoreInactiveAlignables_) {
            edm::LogWarning("MillePedeFileReader")
                << "Aborting payload creation."
                << " Exceeding maximum thresholds for movement: " << std::abs(ObsMove) << " for " << detLabel << " ("
                << coord << ")";
            updateBits_.set(0);
            vetoUpdateDB_ = true;
            continue;
          } else {
            edm::LogInfo("MillePedeFileReader")
                << " Exceeding maximum thresholds for movement: " << std::abs(ObsMove) << " for " << detLabel << " ("
                << coord << ") but continuing as the alignable is inactive!";
          }
        } else if (std::abs(ObsMove) > cutoffs_[detLabel][alignableIndex]) {
          updateBits_.set(1);

          if (std::abs(ObsErr) > errors_[detLabel][alignableIndex]) {
            edm::LogWarning("MillePedeFileReader") << "Aborting payload creation."
                                                   << " Exceeding maximum thresholds for error: " << std::abs(ObsErr)
                                                   << " for" << detLabel << "(" << coord << ")";
            updateBits_.set(2);
            vetoUpdateDB_ = true;
            continue;
          } else {
            if (std::abs(ObsMove / ObsErr) < significances_[detLabel][alignableIndex]) {
              updateBits_.set(3);
              continue;
            }
          }
          updateDB_ = true;
          if (!isHG_) {
            edm::LogInfo("MillePedeFileReader")
                << "This correction: " << ObsMove << "+/-" << ObsErr << " for " << detLabel << "(" << coord
                << ") will trigger a new Tracker Alignment payload!";
          }
          countsAbove_[detLabel][alignableIndex]++;
        }
      }
    }
  } else {
    edm::LogError("MillePedeFileReader") << "Could not read millepede result-file.";

    updateDB_ = false;
    Nrec_ = 0;
  }

  if (isHG_) {          // check fractionCut
    updateDB_ = false;  // reset booleans since fractionCut is considered for HG
    std::stringstream ss;
    for (auto& ali : alignables_) {
      ss << ali << std::endl;
      for (long unsigned int i = 0; i < countsTotal_[ali].size(); i++) {
        if (countsTotal_[ali][i] != 0 && fractions_[ali][i] != -1) {
          float fraction_ = countsAbove_[ali][i] / (1.0 * countsTotal_[ali][i]);
          ss << static_cast<AlignPCLThresholdsHG::coordType>(i) << ":   Fraction = " << fraction_
             << "   Fraction Threshold = " << fractions_[ali][i];
          if (fraction_ >= fractions_[ali][i]) {
            updateDB_ = true;
            ss << "   above fraction threshold" << std::endl;
            fractionExceeded_[ali][i] = true;
          } else {
            ss << std::endl;
            fractionExceeded_[ali][i] = false;
          }
        } else
          ss << "No entries available or no fraction thresholds defined" << std::endl;
      }
      ss << "===================" << std::endl;
    }
    if (updateDB_ && !vetoUpdateDB_) {
      ss << "Alignment will be updated" << std::endl;
    } else {
      ss << "Alignment will NOT be updated" << std::endl;
    }
    edm::LogWarning("MillePedeFileReader") << ss.str();
  }
}

bool MillePedeFileReader::isAlignableActive(const Alignable* alignable,
                                            const std::shared_ptr<const SiPixelQuality>& pixelQual) {
  // No quality information available (e.g. Phase-2, where no SiPixelQuality
  // payload exists yet) -> treat every alignable as active.
  if (!alignable || !pixelQual) {
    return true;
  }

  std::vector<DetId> detIds;

  // Get the list of deep components (lowest daughters) of the Alignable
  const auto& deepComponents = alignable->deepComponents();

  // Iterate through the deep components to retrieve their DetIds
  for (const auto& component : deepComponents) {
    DetId detId = component->geomDetId();
    if (detId != DetId(0)) {
      detIds.push_back(detId);
    }
  }

  // Counter for bad modules
  int badModuleCount = 0;
  int totalDetIds = detIds.size();

  const auto& theDisabledModules = pixelQual->getBadComponentList();
  std::vector<SiPixelQuality::disabledModuleType> theDisabledModuleInAlignable;
  for (const auto& mod : theDisabledModules) {
    if (std::find(detIds.begin(), detIds.end(), mod.DetID) != detIds.end()) {
      theDisabledModuleInAlignable.push_back(mod);
    }
  }

  // nothing left to do
  if (theDisabledModuleInAlignable.empty()) {
    return true;
  }

  bool header{false};
  std::stringstream out;
  for (const auto& mod : theDisabledModuleInAlignable) {
    if (!header)
      out << " Alignable = " << getStringFromHLS(getHLS(alignable));
    header = true;
    bool isBad = pixelQual->IsModuleBad(mod.DetID);
    // BadRocs is a bitmask over the module's read-out chips. Phase-1 modules
    // have 16 ROCs; Phase-2 CROC modules have 2 or 4, but the "all bits set"
    // criterion for a fully-dead module is the same either way once the mask
    // is interpreted over the module's actual number of chips. Since the
    // number of chips is not available here, keep the historical 16-bit view;
    // a module with all its (fewer) chips bad will still be flagged via
    // IsModuleBad().
    std::bitset<16> bad_rocs(mod.BadRocs);
    if (isBad || bad_rocs.all()) {
      badModuleCount++;
    }
    out << " " << mod.DetID << " (" << (isBad || bad_rocs.all()) << ") , " << bad_rocs;
  }
  out << std::endl;

  if (badModuleCount > 0) {
    out << " " << badModuleCount << " modules are bad out of " << totalDetIds << std::endl;
    edm::LogPrint("MillePedeFileReader") << out.str();
  }

  // Return false if at least half of the detIds are bad
  if (badModuleCount >= (totalDetIds + 1) / 2) {
    return false;
  }

  // If less than half are bad, return true
  return true;
}

//-----------------------------------------------------------------------------
// PclHLS helpers
//-----------------------------------------------------------------------------

const std::array<MillePedeFileReader::PclHLS, MillePedeFileReader::kMaxDiskPhase2>& MillePedeFileReader::panelHLSs(
    bool plusZ) {
  // forward panel partitions, indexed by |disk| - 1
  static constexpr std::array<PclHLS, kMaxDiskPhase2> plus{{PclHLS::TPEPanelDisk1,
                                                            PclHLS::TPEPanelDisk2,
                                                            PclHLS::TPEPanelDisk3,
                                                            PclHLS::TPEPanelDisk4,
                                                            PclHLS::TPEPanelDisk5,
                                                            PclHLS::TPEPanelDisk6,
                                                            PclHLS::TPEPanelDisk7,
                                                            PclHLS::TPEPanelDisk8,
                                                            PclHLS::TPEPanelDisk9,
                                                            PclHLS::TPEPanelDisk10,
                                                            PclHLS::TPEPanelDisk11,
                                                            PclHLS::TPEPanelDisk12}};
  static constexpr std::array<PclHLS, kMaxDiskPhase2> minus{{PclHLS::TPEPanelDiskM1,
                                                             PclHLS::TPEPanelDiskM2,
                                                             PclHLS::TPEPanelDiskM3,
                                                             PclHLS::TPEPanelDiskM4,
                                                             PclHLS::TPEPanelDiskM5,
                                                             PclHLS::TPEPanelDiskM6,
                                                             PclHLS::TPEPanelDiskM7,
                                                             PclHLS::TPEPanelDiskM8,
                                                             PclHLS::TPEPanelDiskM9,
                                                             PclHLS::TPEPanelDiskM10,
                                                             PclHLS::TPEPanelDiskM11,
                                                             PclHLS::TPEPanelDiskM12}};
  return plusZ ? plus : minus;
}

bool MillePedeFileReader::isLadderHLS(PclHLS HLS) {
  return HLS == PclHLS::TPBLadderLayer1 || HLS == PclHLS::TPBLadderLayer2 || HLS == PclHLS::TPBLadderLayer3 ||
         HLS == PclHLS::TPBLadderLayer4;
}

bool MillePedeFileReader::isPanelHLS(PclHLS HLS) { return signedDiskFromPanelHLS(HLS) != 0; }

int MillePedeFileReader::signedDiskFromPanelHLS(PclHLS HLS) {
  for (const int side : {+1, -1}) {
    const auto& table = panelHLSs(side > 0);
    const auto it = std::find(table.begin(), table.end(), HLS);
    if (it != table.end()) {
      return side * static_cast<int>(std::distance(table.begin(), it) + 1);
    }
  }
  return 0;
}

MillePedeFileReader::PclHLS MillePedeFileReader::panelHLSFromSignedDisk(int signedDisk) const {
  const int maxDisk = isPhase2_ ? kMaxDiskPhase2 : kMaxDiskPhase1;
  const int absDisk = std::abs(signedDisk);
  if (absDisk < 1 || absDisk > maxDisk) {
    return PclHLS::NotInPCL;
  }
  return panelHLSs(signedDisk > 0)[absDisk - 1];
}

std::string MillePedeFileReader::hgLayoutLabel(PclHLS HLS) {
  // Labels follow the historical MillePedeDQMModule convention ("Layer1", "Disk-3", ...)
  switch (HLS) {
    case PclHLS::TPBLadderLayer1:
      return "Layer1";
    case PclHLS::TPBLadderLayer2:
      return "Layer2";
    case PclHLS::TPBLadderLayer3:
      return "Layer3";
    case PclHLS::TPBLadderLayer4:
      return "Layer4";
    default: {
      const int d = signedDiskFromPanelHLS(HLS);
      if (d != 0)
        return "Disk" + std::to_string(d);
      return "NotInPCL";
    }
  }
}

std::vector<MillePedeFileReader::PclHLS> MillePedeFileReader::orderedHGPartitions() const {
  // Layout: ladders layer 1..4, then -z disks from the outermost inwards,
  // then +z disks from the innermost outwards. For Phase-1 this reproduces
  // the historical order (L1..L4, M3, M2, M1, 1, 2, 3).
  std::vector<PclHLS> out{
      PclHLS::TPBLadderLayer1, PclHLS::TPBLadderLayer2, PclHLS::TPBLadderLayer3, PclHLS::TPBLadderLayer4};
  const int maxDisk = isPhase2_ ? kMaxDiskPhase2 : kMaxDiskPhase1;
  for (int d = maxDisk; d >= 1; --d) {
    out.push_back(panelHLSFromSignedDisk(-d));
  }
  for (int d = 1; d <= maxDisk; ++d) {
    out.push_back(panelHLSFromSignedDisk(d));
  }
  return out;
}

//-----------------------------------------------------------------------------

MillePedeFileReader::PclHLS MillePedeFileReader::getHLS(const Alignable* alignable) {
  if (!alignable)
    return PclHLS::NotInPCL;

  const auto& tns = pedeLabeler_->alignableTracker()->trackerNameSpace();
  const align::ID id = alignable->id();

  // Only pixel (Inner Tracker) alignables are part of the PCL. In Phase-2 the
  // Outer Tracker re-uses TIB/TID/TOB/TEC structure types which fall through
  // to NotInPCL below, but guard on the subdetector explicitly anyway.
  const int subdet = DetId(id).subdetId();
  if (DetId(id).det() != DetId::Tracker ||
      (subdet != PixelSubdetector::PixelBarrel && subdet != PixelSubdetector::PixelEndcap)) {
    return PclHLS::NotInPCL;
  }

  switch (alignable->alignableObjectId()) {
    case align::TPBHalfBarrel:
      switch (tns.tpb().halfBarrelNumber(id)) {
        case 1:
          return PclHLS::TPBHalfBarrelXminus;
        case 2:
          return PclHLS::TPBHalfBarrelXplus;
        default:
          throw cms::Exception("LogicError")
              << "@SUB=MillePedeFileReader::getHLS\n"
              << "Found a pixel half-barrel number that should not exist: " << tns.tpb().halfBarrelNumber(id);
      }
    case align::TPEHalfCylinder:
      switch (tns.tpe().endcapNumber(id)) {
        case 1:
          switch (tns.tpe().halfCylinderNumber(id)) {
            case 1:
              return PclHLS::TPEHalfCylinderXminusZminus;
            case 2:
              return PclHLS::TPEHalfCylinderXplusZminus;
            default:
              throw cms::Exception("LogicError")
                  << "@SUB=MillePedeFileReader::getHLS\n"
                  << "Found a pixel half-cylinder number that should not exist: " << tns.tpe().halfCylinderNumber(id);
          }
        case 2:
          switch (tns.tpe().halfCylinderNumber(id)) {
            case 1:
              return PclHLS::TPEHalfCylinderXminusZplus;
            case 2:
              return PclHLS::TPEHalfCylinderXplusZplus;
            default:
              throw cms::Exception("LogicError")
                  << "@SUB=MillePedeFileReader::getHLS\n"
                  << "Found a pixel half-cylinder number that should not exist: " << tns.tpe().halfCylinderNumber(id);
          }
        default:
          throw cms::Exception("LogicError")
              << "@SUB=MillePedeFileReader::getHLS\n"
              << "Found a pixel endcap number that should not exist: " << tns.tpe().endcapNumber(id);
      }
    case align::TPBLadder:
      // Both Phase-1 BPIX and Phase-2 TBPX have four layers.
      switch (tns.tpb().layerNumber(id)) {
        case 1:
          return PclHLS::TPBLadderLayer1;
        case 2:
          return PclHLS::TPBLadderLayer2;
        case 3:
          return PclHLS::TPBLadderLayer3;
        case 4:
          return PclHLS::TPBLadderLayer4;
        default:
          throw cms::Exception("LogicError")
              << "@SUB=MillePedeFileReader::getHLS\n"
              << "Found a pixel layer number that should not exist: " << tns.tpb().layerNumber(id);
      }
    case align::TPEPanel: {
      // Phase-1 FPIX: 3 disks per side. Phase-2 IT: TFPX disks 1-8 and TEPX
      // disks 9-12 per side (TrackerTopology::pxfDisk numbering).
      const int signedDisk = (tns.tpe().endcapNumber(id) == 1) ? -1 * static_cast<int>(tns.tpe().halfDiskNumber(id))
                                                               : static_cast<int>(tns.tpe().halfDiskNumber(id));
      const auto hls = panelHLSFromSignedDisk(signedDisk);
      if (hls == PclHLS::NotInPCL) {
        throw cms::Exception("LogicError") << "@SUB=MillePedeFileReader::getHLS\n"
                                           << "Found a pixel disk number that should not exist for a "
                                           << (isPhase2_ ? "Phase-2" : "Phase-1") << " geometry: " << signedDisk;
      }
      return hls;
    }
    default:
      return PclHLS::NotInPCL;
  }
}

std::string MillePedeFileReader::getStringFromHLS(MillePedeFileReader::PclHLS HLS) {
  switch (HLS) {
    case PclHLS::TPBHalfBarrelXminus:
      return "TPBHalfBarrelXminus";
    case PclHLS::TPBHalfBarrelXplus:
      return "TPBHalfBarrelXplus";
    case PclHLS::TPEHalfCylinderXminusZminus:
      return "TPEHalfCylinderXminusZminus";
    case PclHLS::TPEHalfCylinderXplusZminus:
      return "TPEHalfCylinderXplusZminus";
    case PclHLS::TPEHalfCylinderXminusZplus:
      return "TPEHalfCylinderXminusZplus";
    case PclHLS::TPEHalfCylinderXplusZplus:
      return "TPEHalfCylinderXplusZplus";
    case PclHLS::TPBLadderLayer1:
      return "TPBLadderLayer1";
    case PclHLS::TPBLadderLayer2:
      return "TPBLadderLayer2";
    case PclHLS::TPBLadderLayer3:
      return "TPBLadderLayer3";
    case PclHLS::TPBLadderLayer4:
      return "TPBLadderLayer4";
    default: {
      // Forward panels: "TPEPanelDisk<N>" for +z, "TPEPanelDiskM<N>" for -z.
      // These string keys must match the alignable names in the
      // AlignPCLThresholdsHG payload.
      const int signedDisk = signedDiskFromPanelHLS(HLS);
      if (signedDisk != 0) {
        return (signedDisk > 0) ? "TPEPanelDisk" + std::to_string(signedDisk)
                                : "TPEPanelDiskM" + std::to_string(-signedDisk);
      }
      //return "NotInPCL";
      throw cms::Exception("LogicError")
          << "@SUB=MillePedeFileReader::getStringFromHLS\n"
          << "Found an alignable structure not possible to map in the default AlignPCLThresholdsHG partitions";
    }
  }
}

//-----------------------------------------------------------------------------
// HG index bookkeeping
//-----------------------------------------------------------------------------

void MillePedeFileReader::initializeIndexHelper() {
  indexHelper.clear();
  hgIndexById_.clear();
  hgLayout_.clear();
  hgPartitionNames_.clear();
  nHG_ = 0;

  if (isPhase2_) {
    initializeIndexHelperPhase2();
  } else {
    initializeIndexHelperPhase1();
  }

  for (const auto hls : orderedHGPartitions()) {
    hgPartitionNames_.push_back(getStringFromHLS(hls));
  }

  // (re)size the HG result containers now that we know how many alignables there are
  for (auto* v : {&Xobs_HG_,
                  &XobsErr_HG_,
                  &tXobs_HG_,
                  &tXobsErr_HG_,
                  &Yobs_HG_,
                  &YobsErr_HG_,
                  &tYobs_HG_,
                  &tYobsErr_HG_,
                  &Zobs_HG_,
                  &ZobsErr_HG_,
                  &tZobs_HG_,
                  &tZobsErr_HG_}) {
    v->assign(nHG_, 0.);
  }

  edm::LogInfo("MillePedeFileReader") << "Initialized HG index helper for " << nHG_ << " alignables ("
                                      << (isPhase2_ ? "Phase-2" : "Phase-1") << ")";
}

// Historical Phase-1 layout, kept verbatim so that DQM binning is unchanged.
void MillePedeFileReader::initializeIndexHelperPhase1() {
  int currentSum = 0;

  indexHelper[PclHLS::TPBLadderLayer1] =
      std::make_pair(currentSum, currentSum + pixelTopologyMap_->getPXBLadders(1) / 2);
  currentSum += pixelTopologyMap_->getPXBLadders(1);
  indexHelper[PclHLS::TPBLadderLayer2] =
      std::make_pair(currentSum, currentSum + pixelTopologyMap_->getPXBLadders(2) / 2);
  currentSum += pixelTopologyMap_->getPXBLadders(2);
  indexHelper[PclHLS::TPBLadderLayer3] =
      std::make_pair(currentSum, currentSum + pixelTopologyMap_->getPXBLadders(3) / 2);
  currentSum += pixelTopologyMap_->getPXBLadders(3);
  indexHelper[PclHLS::TPBLadderLayer4] =
      std::make_pair(currentSum, currentSum + pixelTopologyMap_->getPXBLadders(4) / 2);
  currentSum += pixelTopologyMap_->getPXBLadders(4);

  indexHelper[PclHLS::TPEPanelDiskM3] = std::make_pair(currentSum, currentSum + pixelTopologyMap_->getPXFBlades(-3));
  currentSum += pixelTopologyMap_->getPXFBlades(-3) * 2;
  indexHelper[PclHLS::TPEPanelDiskM2] = std::make_pair(currentSum, currentSum + pixelTopologyMap_->getPXFBlades(-2));
  currentSum += pixelTopologyMap_->getPXFBlades(-2) * 2;
  indexHelper[PclHLS::TPEPanelDiskM1] = std::make_pair(currentSum, currentSum + pixelTopologyMap_->getPXFBlades(-1));
  currentSum += pixelTopologyMap_->getPXFBlades(-1) * 2;
  indexHelper[PclHLS::TPEPanelDisk1] = std::make_pair(currentSum, currentSum + pixelTopologyMap_->getPXFBlades(1));
  currentSum += pixelTopologyMap_->getPXFBlades(1) * 2;
  indexHelper[PclHLS::TPEPanelDisk2] = std::make_pair(currentSum, currentSum + pixelTopologyMap_->getPXFBlades(2));
  currentSum += pixelTopologyMap_->getPXFBlades(2) * 2;
  indexHelper[PclHLS::TPEPanelDisk3] = std::make_pair(currentSum, currentSum + pixelTopologyMap_->getPXFBlades(3));
  currentSum += pixelTopologyMap_->getPXFBlades(3) * 2;

  // each blade carries two panels -> the last increment already accounts for that
  nHG_ = currentSum;

  // layout, in the same order: Layer1..4, Disk-3..Disk-1, Disk1..Disk3
  for (int l = 1; l <= 4; ++l) {
    hgLayout_.emplace_back("Layer" + std::to_string(l), pixelTopologyMap_->getPXBLadders(l));
  }
  for (int d = -kMaxDiskPhase1; d <= kMaxDiskPhase1; ++d) {
    if (d == 0)
      continue;
    hgLayout_.emplace_back("Disk" + std::to_string(d), pixelTopologyMap_->getPXFBlades(d) * 2);
  }
}

void MillePedeFileReader::collectByType(const Alignable* root,
                                        align::StructureType type,
                                        std::vector<const Alignable*>& out) {
  if (!root)
    return;
  if (root->alignableObjectId() == type) {
    out.push_back(root);
    return;  // components of a ladder/panel are modules, no need to descend
  }
  for (const auto* comp : root->components()) {
    collectByType(comp, type, out);
  }
}

// Phase-2 layout: derived from the actual alignable hierarchy rather than
// from hard-coded blade/panel arithmetic. Within each partition, alignables
// are ordered by (half-barrel | half-cylinder, ladder | blade, panel) so the
// first half of the partition is the x<0 half and the second half x>0, which
// is the property indexHelper's (first, second) pair encodes and that the DQM
// code relies on.
void MillePedeFileReader::initializeIndexHelperPhase2() {
  const auto* tracker = pedeLabeler_->alignableTracker();
  const auto& tns = tracker->trackerNameSpace();

  using SortKey = std::tuple<unsigned int, unsigned int, unsigned int>;
  std::map<PclHLS, std::vector<std::pair<SortKey, align::ID>>> grouped;

  std::vector<const Alignable*> ladders, panels;
  collectByType(tracker, align::TPBLadder, ladders);
  collectByType(tracker, align::TPEPanel, panels);

  for (const auto* ali : ladders) {
    const auto hls = getHLS(ali);
    if (hls == PclHLS::NotInPCL)
      continue;
    const align::ID id = ali->id();
    grouped[hls].emplace_back(SortKey{tns.tpb().halfBarrelNumber(id), tns.tpb().ladderNumber(id), 0u}, id);
  }
  for (const auto* ali : panels) {
    const auto hls = getHLS(ali);
    if (hls == PclHLS::NotInPCL)
      continue;
    const align::ID id = ali->id();
    grouped[hls].emplace_back(
        SortKey{tns.tpe().halfCylinderNumber(id), tns.tpe().bladeNumber(id), tns.tpe().panelNumber(id)}, id);
  }

  int currentSum = 0;
  for (const auto hls : orderedHGPartitions()) {
    auto it = grouped.find(hls);
    if (it == grouped.end()) {
      // partition exists in the enum but not in this geometry (e.g. a
      // trimmed-down test geometry): give it an empty range
      indexHelper[hls] = std::make_pair(currentSum, currentSum);
      hgLayout_.emplace_back(hgLayoutLabel(hls), 0);
      continue;
    }
    auto& entries = it->second;
    std::sort(entries.begin(), entries.end());

    // boundary between "first half" (half-barrel/half-cylinder 1) and "second half"
    const auto firstOfSecondHalf =
        std::find_if(entries.begin(), entries.end(), [](const auto& e) { return std::get<0>(e.first) != 1u; });
    const int nFirstHalf = static_cast<int>(std::distance(entries.begin(), firstOfSecondHalf));

    indexHelper[hls] = std::make_pair(currentSum, currentSum + nFirstHalf);

    for (const auto& e : entries) {
      hgIndexById_[e.second] = ++currentSum;  // 1-based, like the Phase-1 scheme
    }
    hgLayout_.emplace_back(hgLayoutLabel(hls), static_cast<int>(entries.size()));

    edm::LogInfo("MillePedeFileReader") << "HG partition " << getStringFromHLS(hls) << ": " << entries.size()
                                        << " alignables (" << nFirstHalf << " in first half), index range ["
                                        << indexHelper[hls].first + 1 << "," << currentSum << "]";
  }
  nHG_ = currentSum;
}

int MillePedeFileReader::getIndexForHG(align::ID id, PclHLS HLS) {
  if (isPhase2_) {
    const auto it = hgIndexById_.find(id);
    if (it == hgIndexById_.end()) {
      edm::LogError("MillePedeFileReader")
          << "@SUB=MillePedeFileReader::getIndexForHG\n"
          << "No HG index registered for alignable ID " << id << " in partition " << getStringFromHLS(HLS);
      return -200;
    }
    return it->second;
  }

  // ---- Phase-1: historical arithmetic ----
  const auto& tns = pedeLabeler_->alignableTracker()->trackerNameSpace();

  if (isLadderHLS(HLS)) {
    return (tns.tpb().halfBarrelNumber(id) == 1) ? tns.tpb().ladderNumber(id) + indexHelper[HLS].first
                                                 : tns.tpb().ladderNumber(id) + indexHelper[HLS].second;
  }
  if (isPanelHLS(HLS)) {
    return (tns.tpe().halfCylinderNumber(id) == 1)
               ? (tns.tpe().bladeNumber(id) * 2 - (tns.tpe().panelNumber(id) % 2)) + indexHelper[HLS].first
               : (tns.tpe().bladeNumber(id) * 2 - (tns.tpe().panelNumber(id) % 2)) + indexHelper[HLS].second;
  }
  return -200;
}

//=============================================================================
//===   STATIC CONST MEMBER DEFINITION                                      ===
//=============================================================================
constexpr std::array<double, 6> MillePedeFileReader::multiplier_;

void MillePedeFileReader::fillPSetDescription(edm::ParameterSetDescription& desc) {
  desc.add<std::string>("fileDir", std::string());
  desc.add<bool>("ignoreInactiveAlignables", true);
  desc.add<std::string>("millePedeEndFile", "millepede.end");
  desc.add<std::string>("millePedeLogFile", "millepede.log");
  desc.add<std::string>("millePedeResFile", "millepede.res");
  desc.add<bool>("isHG", false);
}
