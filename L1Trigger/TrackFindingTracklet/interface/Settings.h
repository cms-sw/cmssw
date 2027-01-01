#ifndef L1Trigger_TrackFindingTracklet_interface_Settings_h
#define L1Trigger_TrackFindingTracklet_interface_Settings_h

#include <iostream>
#include <string>
#include <array>
#include <set>
#include <cassert>
#include <cmath>
#include <unordered_map>
#include <map>
#include <vector>

#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "FWCore/ParameterSet/interface/FileInPath.h"

namespace trklet {

  class Setup;

  constexpr unsigned int N_SECTOR = 9;  // # of phi sectors for L1TK processing

  constexpr int N_LAYER = 6;                                         // # of barrel layers assumed
  constexpr int N_DISK = 5;                                          // # of endcap disks assumed
  constexpr unsigned int N_PSLAYER = 3;                              // # of barrel PS layers assumed
  constexpr unsigned int N_SEED_PROMPT = 8;                          // # of tracklet (prompt) seeds
  constexpr unsigned int N_SEED_DISPLACED = 4;                       // # of triplet (displaced) seeds
  constexpr unsigned int N_SEED = N_SEED_PROMPT + N_SEED_DISPLACED;  // # of tracklet+triplet seeds
  constexpr unsigned int N_TB = 2;                                   // # of track builders

  constexpr unsigned int N_DSS_MOD = 5;  // # of rings with 2S modules per disk

  constexpr unsigned int N_BENDBITS_PS = 3;  // Number of bend bits for PS modules
  constexpr unsigned int N_BENDBITS_2S = 4;  // Number of bend bits for 2S modules

  constexpr unsigned int NRINVBITS = 5;          //number of bit for rinv in bend match table
  constexpr unsigned int NFINERZBITS = 3;        //number of bit for r or z within a r/z bin
  constexpr unsigned int NFINEPHIBITS = 3;       //number of bits for phi within a vm bin
  constexpr unsigned int N_RZBITS = 3;           //number of bit for the r/z bins
  constexpr unsigned int N_PHIBITS = 3;          //number of bit for the phi bins
  constexpr unsigned int TEBufferAddrWidth = 5;  //Address widht for TE Buffer 2^5 elememnts in buffer

  constexpr unsigned int N_VMSTUBSMAX = 15;     // maximum number of stubs in VM bin
  constexpr unsigned int N_BITSMEMADDRESS = 7;  // Number of bits for address in memories

  constexpr double sixth = 1.0 / 6.0;  //Commonly used factor
  constexpr double third = 1.0 / 3.0;  //Commonly used factor

  constexpr double VMROUTERCUTZL2 = 50.0;      //Min L2 z for inner allstub
  constexpr double VMROUTERCUTZL1L3L5 = 95.0;  //Max z for inner barrel layers
  constexpr double VMROUTERCUTZL1 = 70.0;      //Max z for L1 barrel seeding
  constexpr double VMROUTERCUTRD1D3 = 55.0;    //Max r for disk seeds

  enum Seed { L1L2 = 0, L2L3, L3L4, L5L6, D1D2, D3D4, L1D1, L2D1, L3L4L2, L5L6L4, L2L3D1, D1D2L2 };
  enum LayerDisk { L1 = 0, L2, L3, L4, L5, L6, D1, D2, D3, D4, D5 };

  class Settings {
  public:
    Settings() {};
    ~Settings() = default;
    void passSetup(const Setup* setup) { setup_ = setup; }
    const Setup* setup() const { return setup_; }

    // processing & memory modules, wiring, etc.
    std::string const& fitPatternFile() const { return fitPatternFile_; }
    std::string const& processingModulesFile() const { return processingModulesFile_; }
    std::string processingModulesFullPath() const { return edm::FileInPath(processingModulesFile()).fullPath(); }
    std::string const& memoryModulesFile() const { return memoryModulesFile_; }
    std::string memoryModulesFullPath() const { return edm::FileInPath(memoryModulesFile()).fullPath(); }
    std::string const& wiresFile() const { return wiresFile_; }
    std::string wiresFullPath() const { return edm::FileInPath(wiresFile()).fullPath(); }
    std::string const& wiresJSONFile() const { return wiresJSONFile_; }
    std::string wiresJSONFullPath() const { return edm::FileInPath(wiresJSONFile()).fullPath(); }

    void setFitPatternFile(const std::string& fitPatternFileName) { fitPatternFile_ = fitPatternFileName; }
    void setProcessingModulesFile(const std::string& processingModulesFileName) {
      processingModulesFile_ = processingModulesFileName;
    }
    void setMemoryModulesFile(const std::string& memoryModulesFileName) { memoryModulesFile_ = memoryModulesFileName; }
    void setWiresFile(const std::string& wiresFileName) { wiresFile_ = wiresFileName; }
    void setWiresJSONFile(const std::string& wiresJSONFileName) { wiresJSONFile_ = wiresJSONFileName; }

    unsigned int nndbitsstub(unsigned int layerdisk) const { return nndbitsstub_[layerdisk]; }
    unsigned int nzbitsstub(unsigned int layerdisk) const { return nzbitsstub_[layerdisk]; }
    unsigned int nphibitsstub(unsigned int layerdisk) const { return nphibitsstub_[layerdisk]; }
    unsigned int nrbitsstub(unsigned int layerdisk) const { return nrbitsstub_[layerdisk]; }

    unsigned int nrbitsprojderdisk() const { return nrbitsprojderdisk_; }
    unsigned int nbitsphiprojderL123() const { return nbitsphiprojderL123_; }
    unsigned int nbitsphiprojderL456() const { return nbitsphiprojderL456_; }
    unsigned int nbitszprojderL123() const { return nbitszprojderL123_; }
    unsigned int nbitszprojderL456() const { return nbitszprojderL456_; }

    unsigned int nbendbitsmedisk() const { return nbendbitsmedisk_; }

    bool useSeed(unsigned int iSeed) const { return useseeding_.find(iSeed) != useseeding_.end(); }
    unsigned int nbitsvmte(unsigned int inner, unsigned int iSeed) const { return nbitsvmte_.at(iSeed)[inner]; }
    unsigned int nvmte(unsigned int inner, unsigned int iSeed) const { return (1 << nbitsvmte(inner, iSeed)); }

    unsigned int nbitsvmme(unsigned int layerdisk) const { return nbitsvmme_[layerdisk]; }
    unsigned int nvmme(unsigned int layerdisk) const { return (1 << nbitsvmme_[layerdisk]); }

    unsigned int nbitsallstubs(unsigned int layerdisk) const { return nbitsallstubs_[layerdisk]; }
    unsigned int nallstubs(unsigned int layerdisk) const { return (1 << nbitsallstubs_[layerdisk]); }

    bool writeMonitorData(const std::string& module) const {
      if (writeMonitorData_.find(module) == writeMonitorData_.end()) {
        throw cms::Exception("BadConfig") << "Settings::writeMonitorData module = " << module << " not known";
      }
      return writeMonitorData_.at(module);
    }

    unsigned int maxStep(const std::string& module) const {
      if (maxstep_.find(module) == maxstep_.end()) {
        throw cms::Exception("BadConfig")
            << __FILE__ << " " << __LINE__ << " maxStep module = " << module << " not known";
      }
      return extended_ ? (maxstep_.at(module) + maxstepoffset_extended_) : (maxstep_.at(module) + maxstepoffset_);
    }

    double zlength() const { return zlength_; }
    double rmaxdisk() const { return rmaxdisk_; }
    double rmindisk() const { return rmindisk_; }

    double drmax() const { return rmaxdisk_ / deltarzfract_; }
    double dzmax() const { return zlength_ / deltarzfract_; }

    double half2SmoduleWidth() const { return half2SmoduleWidth_; }

    int nfinephi(unsigned int inner, unsigned int iSeed) const { return nfinephi_.at(iSeed)[inner]; }
    double nphireg(unsigned int inner, unsigned int iSeed) const { return nphireg_.at(iSeed)[inner]; }
    double lutwidthtab(unsigned int inner, unsigned int iSeed) const { return lutwidthtab_.at(iSeed)[inner]; }
    double lutwidthtabextended(unsigned int inner, unsigned int iSeed) const {
      return lutwidthtabextended_.at(iSeed)[inner];
    }

    unsigned int seedlayers(int inner, int seed) const {
      int layerdisk = seedlayers_.at(seed)[inner];
      assert(layerdisk >= 0);
      return layerdisk;
    }

    const std::array<int, 3>& seedlayers(int seed) const { return seedlayers_.at(seed); }

    std::string seedName(unsigned int iSeed) const {
      switch (iSeed) {
        case Seed::L1L2:
          return "L1L2";
          break;
        case Seed::L2L3:
          return "L2L3";
          break;
        case Seed::L3L4:
          return "L3L4";
          break;
        case Seed::L5L6:
          return "L5L6";
          break;
        case Seed::D1D2:
          return "D1D2";
          break;
        case Seed::D3D4:
          return "D3D4";
          break;
        case Seed::L1D1:
          return "L1D1";
          break;
        case Seed::L2D1:
          return "L2D1";
          break;
        case Seed::L3L4L2:
          return "L3L4L2";
          break;
        case Seed::L5L6L4:
          return "L5L6L4";
          break;
        case Seed::L2L3D1:
          return "L2L3D1";
          break;
        case Seed::D1D2L2:
          return "D1D2L2";
          break;
        default:
          assert(0);
      }
    }

    unsigned int teunits(unsigned int iSeed) const { return teunits_[iSeed]; }
    unsigned int trpunits(unsigned int iSeed) const { return trpunits_[iSeed]; }

    unsigned int NTC(int iSeed) const { return ntc_.at(iSeed); }

    unsigned int projlayers(unsigned int iSeed, unsigned int i) const { return projlayers_.at(iSeed)[i]; }
    unsigned int projdisks(unsigned int iSeed, unsigned int i) const { return projdisks_.at(iSeed)[i]; }
    double rphimatchcut(unsigned int iSeed, unsigned int ilayer) const { return rphimatchcut_.at(iSeed)[ilayer]; }
    double zmatchcut(unsigned int iSeed, unsigned int ilayer) const { return zmatchcut_.at(iSeed)[ilayer]; }
    double rphicutPS(unsigned int iSeed, unsigned int idisk) const { return rphicutPS_.at(iSeed)[idisk]; }
    double rcutPS(unsigned int iSeed, unsigned int idisk) const { return rcutPS_.at(iSeed)[idisk]; }
    double rphicut2S(unsigned int iSeed, unsigned int idisk) const { return rphicut2S_.at(iSeed)[idisk]; }
    double rcut2S(unsigned int iSeed, unsigned int idisk) const { return rcut2S_.at(iSeed)[idisk]; }

    unsigned int irmean(unsigned int iLayer) const { return rmean_[iLayer] * 4096 / rmaxdisk_ + 0.5; }
    double rmean(unsigned int iLayer) const { return rmean_[iLayer]; }
    double rmax(unsigned int iLayer) const { return rmean(iLayer) + drmax(); }
    double rmin(unsigned int iLayer) const { return rmean(iLayer) - drmax(); }
    unsigned int izmean(unsigned int iDisk) const { return zmean_[iDisk] * 2048 / zlength_ + 0.5; }
    double zmean(unsigned int iDisk) const { return zmean_[iDisk]; }
    double zmax(unsigned int iDisk) const { return zmean(iDisk) + dzmax(); }
    double zmin(unsigned int iDisk) const { return zmean(iDisk) - dzmax(); }

    double zmindisk(unsigned int iDisk) const { return zmean(iDisk) - zsepdisk_ / 2; }
    double zmaxdisk(unsigned int iDisk) const { return zmean(iDisk) + zsepdisk_ / 2; }

    double rDSSinner(unsigned int iBin) const {
      return rDSSinner_mod_[iBin / 2] + halfstrip_ * ((iBin % 2 == 0) ? -1 : 1);
    }
    double rDSSouter(unsigned int iBin) const {
      return rDSSouter_mod_[iBin / 2] + halfstrip_ * ((iBin % 2 == 0) ? -1 : 1);
    }

    unsigned int vmrlutzbits(unsigned int layerdisk) const { return vmrlutzbits_[layerdisk]; }
    unsigned int vmrlutrbits(unsigned int layerdisk) const { return vmrlutrbits_[layerdisk]; }

    bool printDebugKF() const { return printDebugKF_; }
    bool debugTracklet() const { return debugTracklet_; }
    bool writetrace() const { return writetrace_; }

    bool warnNoMem() const { return warnNoMem_; }
    bool warnNoDer() const { return warnNoDer_; }

    bool writeMem() const { return writeMem_; }
    bool writeTable() const { return writeTable_; }
    bool writeConfig() const { return writeConfig_; }

    const std::string& memPath() const { return memPath_; }
    const std::string& tablePath() const { return tablePath_; }

    int writememsect() const { return writememsect_; }
    bool splitmembysect() const { return (writememsect_ >= 0 || splitmembysect_); }

    bool writeoutReal() const { return writeoutReal_; }

    bool bookHistos() const { return bookHistos_; }

    double ptcut() const { return ptcut_; }
    double rinvcut() const { return 0.01 * c_ * bfield_ / ptcut_; }  //0.01 to convert to cm-1

    double c() const { return c_; }

    double rinvmax() const { return 0.01 * c_ * bfield_ / ptmin_; }

    double displaced_ptmin_{2.};  //Minimum pt cut
    double minPtForDisplaced() const { return displaced_ptmin_; }
    double rinvmaxDisplaced() const { return 0.01 * c_ * bfield_ / displaced_ptmin_; }
    double displaced_d0max_{10};
    double d0maxDisplaced() const { return displaced_d0max_; }

    int alphashift() const { return alphashift_; }
    int nbitsalpha() const { return nbitsalpha_; }
    int alphaBitsTable() const { return alphaBitsTable_; }
    int nrinvBitsTable() const { return nrinvBitsTable_; }

    unsigned int MEBinsBits() const { return MEBinsBits_; }
    unsigned int MEBins() const { return 1u << MEBinsBits_; }
    unsigned int MEBinsDisks() const { return MEBinsDisks_; }
    unsigned int maxStubsPerBin() const { return maxStubsPerBin_; }

    std::string geomext() const {
      std::string geo = extended_ ? "hourglassExtended" : "hourglass";
      geo += "Combined";
      return geo;
    }

    bool exactderivatives() const { return exactderivatives_; }
    bool exactderivativesforfloating() const { return exactderivativesforfloating_; }
    bool useapprox() const { return useapprox_; }
    bool usephicritapprox() const { return usephicritapprox_; }

    unsigned int minIndStubs() const { return minIndStubs_; }
    const std::string& removalType() const { return removalType_; }
    const std::string& mergeComparison() const { return mergeComparison_; }
    bool doKF() const { return doKF_; }
    bool doMultipleMatches() const { return doMultipleMatches_; }
    bool fakefit() const { return fakefit_; }
    void setFakefit(bool fakefit) { fakefit_ = fakefit; }
    bool storeTrackBuilderOutput() const { return storeTrackBuilderOutput_; }
    void setStoreTrackBuilderOutput(bool storeTrackBuilderOutput) {
      storeTrackBuilderOutput_ = storeTrackBuilderOutput;
    }
    void setRemovalType(const std::string& removalType) { removalType_ = removalType; }
    void setDoMultipleMatches(bool doMultipleMatches) { doMultipleMatches_ = doMultipleMatches; }

    // configurable
    unsigned int nHelixPar() const { return nHelixPar_; }
    void setNHelixPar(unsigned int nHelixPar) { nHelixPar_ = nHelixPar; }

    bool extended() const { return extended_; }
    void setExtended(bool extended) { extended_ = extended; }
    bool duplicateMPs() const { return duplicateMPs_; }
    const std::array<bool, N_LAYER + N_DISK>& layersDisksDuplicatedEqualProjBalance() const {
      return layersDisksDuplicatedEqualProjBalance_;
    }
    const std::array<bool, N_LAYER + N_DISK>& layersDisksDuplicatedWeightedProjBalance() const {
      return layersDisksDuplicatedWeightedProjBalance_;
    }
    bool reduced() const { return reduced_; }
    void setReduced(bool reduced) { reduced_ = reduced; }
    bool inventStubs() const { return inventStubs_; }
    void setInventStubs(bool inventStubs) { inventStubs_ = inventStubs; }

    double bfield() const { return bfield_; }
    void setBfield(double bfield) { bfield_ = bfield; }

    unsigned int nStrips(bool isPSmodule) const { return isPSmodule ? nStrips_PS_ : nStrips_2S_; }
    void setNStrips_PS(unsigned int nStrips_PS) { nStrips_PS_ = nStrips_PS; }
    void setNStrips_2S(unsigned int nStrips_2S) { nStrips_2S_ = nStrips_2S; }

    double stripPitch(bool isPSmodule) const { return isPSmodule ? stripPitch_PS_ : stripPitch_2S_; }
    void setStripPitch_PS(double stripPitch_PS) { stripPitch_PS_ = stripPitch_PS; }
    void setStripPitch_2S(double stripPitch_2S) { stripPitch_2S_ = stripPitch_2S; }

    double sensorSpacing2S() const { return sensorSpacing_2S_; }

    double stripLength(bool isPSmodule) const { return isPSmodule ? stripLength_PS_ : stripLength_2S_; }
    void setStripLength_PS(double stripLength_PS) { stripLength_PS_ = stripLength_PS; }
    void setStripLength_2S(double stripLength_2S) { stripLength_2S_ = stripLength_2S; }

    //Following functions are used for duplicate removal
    //Function which returns the value corresponding to the overlap size for the overlap rinv bins in DR
    double rinvOverlapSize() const { return rinvOverlapSize_; }
    //Function which returns the value corresponding to the overlap size for the overlap phi bins in DR
    double phiOverlapSize() const { return phiOverlapSize_; }
    //Function which returns the value corresponding to the number of tracks that are compared to all the other tracks per rinv bin
    unsigned int numTracksComparedPerBin() const { return numTracksComparedPerBin_; }
    //Function which sets the value corresponding to the number of tracks that are compared to all the other tracks per rinv bin
    void setNumTracksComparedPerBin(int numTracksComparedPerBin) { numTracksComparedPerBin_ = numTracksComparedPerBin; }
    //Returns the rinv bin edges you need for duplicate removal bins
    const std::vector<double>& rinvBins() const { return rinvBins_; }
    //Returns the phi bin edges you need for duplicate removal bins
    const std::vector<double>& phiBins() const { return phiBins_; }

    const std::string& skimfile() const { return skimfile_; }
    void setSkimfile(const std::string& skimfile) { skimfile_ = skimfile; }

    unsigned int nbitstrackletindex() const { return nbitstrackletindex_; }
    void setNbitstrackletindex(unsigned int nbitstrackletindex) { nbitstrackletindex_ = nbitstrackletindex; }

    unsigned int nbitsitc() const { return nbitsitc_; }
    unsigned int nbitsseed() const { return (extended_ ? nbitsseedextended_ : nbitsseed_); }
    unsigned int nbitstcindex() const { return nbitsseed() + nbitsitc(); }
    void setNbitsitc(unsigned int nbitsitc) { nbitsitc_ = nbitsitc; }
    void setNbitsseed(unsigned int nbitsseed) { nbitsseed_ = nbitsseed; }
    void setNbitsseedextended(unsigned int nbitsseed) { nbitsseedextended_ = nbitsseed; }

    // Phi width of nonant including overlaps (at widest point).
    double dphisectorHG() const {
      //These values are used in the DTC emulation code.
      double rsectmin = 21.8;
      double rsectmax = 112.7;
      return 2 * M_PI / N_SECTOR + rinvmax() * std::max(rcrit_ - rsectmin, rsectmax - rcrit_);
    }

    double rcrit() const { return rcrit_; }

    double dphisector() const { return 2 * M_PI / N_SECTOR; }

    double phicritmin() const { return 0.5 * dphisectorHG() - M_PI / N_SECTOR; }
    double phicritmax() const { return dphisectorHG() - 0.5 * dphisectorHG() + M_PI / N_SECTOR; }

    double phicritminmc() const { return phicritmin() - dphicritmc_; }
    double phicritmaxmc() const { return phicritmax() + dphicritmc_; }

    // Stub digitization granularities
    double kphi() const { return dphisectorHG() / (1 << nphibitsstub(0)); }
    double kphi1() const { return dphisectorHG() / (1 << nphibitsstub(N_LAYER - 1)); }
    double kphi(unsigned int layerdisk) const { return dphisectorHG() / (1 << nphibitsstub(layerdisk)); }

    double kz() const { return 2.0 * zlength_ / (1 << nzbitsstub_[0]); }
    double kz(unsigned int layerdisk) const { return 2.0 * zlength_ / (1 << nzbitsstub_[layerdisk]); }
    double kr() const {
      return rmaxdisk_ / (1 << (nrbitsstub_[N_LAYER] + 1));
    }  // + 1 required to offset artificial decrease in # of diskps r bits from 12 -> 11 to make space for negDisk bit
    double krbarrel() const { return 2.0 * drmax() / (1 << nrbitsstub_[0]); }
    double kr(unsigned int layerdisk) const {
      if (layerdisk << N_LAYER) {
        return krbarrel();
      } else {
        return kr();
      }
    }

    double maxrinv() const { return maxrinv_; }
    double maxd0() const { return maxd0_; }
    unsigned int nbitsd0() const { return nbitsd0_; }

    double kd0() const { return 2 * maxd0_ / (1 << nbitsd0_); }

    double rinvcutte() const { return 0.01 * c_ * bfield_ / ptcutte_; }  //0.01 to convert to cm-1

    double rmindiskvm() const { return rmindiskvm_; }
    double rmaxdiskvm() const { return rmaxdiskvm_; }

    double rmaxdiskl1overlapvm() const { return rmaxdiskl1overlapvm_; }
    double rmindiskl2overlapvm() const { return rmindiskl2overlapvm_; }
    double rmindiskl3overlapvm() const { return rmindiskl3overlapvm_; }

    double rPS2S() const { return rPS2S_; }

    double z0cut() const { return z0cut_; }

    double disp_z0cut() const { return disp_z0cut_; }

    unsigned int NLONGVMBITS() const { return NLONGVMBITS_; }
    unsigned int NLONGVMBINS() const { return (1 << NLONGVMBITS_); }

    unsigned int ntrackletmax() const { return ((1 << nbitstrackletindex_) - 1); }

    //Bits used to store track parameter in tracklet
    int nbitsrinv() const { return nbitsrinv_; }
    int nbitsphi0() const { return nbitsphi0_; }
    int nbitst() const { return nbitst_; }
    int nbitsz0() const { return nbitsz0_; }

    //projections are coarsened from global to stub precision

    //projection to R parameters
    int SS_phiL_shift() const { return SS_phiL_shift_; }
    int PS_zL_shift() const { return PS_zL_shift_; }

    int SS_phiderL_shift() const { return SS_phiderL_shift_; }
    int PS_zderL_shift() const { return PS_zderL_shift_; }
    int SS_zderL_shift() const { return SS_zderL_shift_; }

    //projection to Z parameters
    int SS_phiD_shift() const { return SS_phiD_shift_; }
    int PS_rD_shift() const { return PS_rD_shift_; }

    int SS_phiderD_shift() const { return SS_phiderD_shift_; }
    int PS_rderD_shift() const { return PS_rderD_shift_; }

    //numbers needed for matches & fit, unclear what they are.
    int phi0bitshift() const { return phi0bitshift_; }
    int phiderbitshift() const { return phiderbitshift_; }
    int zderbitshift() const { return zderbitshift_; }

    int phiresidbits() const { return phiresidbits_; }
    int zresidbits() const { return zresidbits_; }
    int rresidbits() const { return rresidbits_; }

    //Trackfit
    int fitrinvbitshift() const { return fitrinvbitshift_; }
    int fitphi0bitshift() const { return fitphi0bitshift_; }
    int fittbitshift() const { return fittbitshift_; }
    int fitz0bitshift() const { return fitz0bitshift_; }

    //r correction bits
    int rcorrbits() const { return rcorrbits_; }

    int chisqphifactbits() const { return chisqphifactbits_; }
    int chisqzfactbits() const { return chisqzfactbits_; }

    // Helix param digisation granularities
    //0.02 here is the maximum range in rinv values that can be represented
    double krinvpars() const {
      int shift = ceil(-log2(0.02 * rmaxdisk_ / ((1 << nbitsrinv_) * dphisectorHG())));
      return dphisectorHG() / rmaxdisk_ / (1 << shift);
    }
    double kphi0pars() const { return 2 * kphi1(); }
    double ktpars() const { return maxt_ / (1 << nbitst_); }
    double kz0pars() const { return 0.5 * zlength_ / (1 << nbitsz0_); }
    double kd0pars() const { return kd0(); }

    double kphider() const { return kphi() / kr() / 256; }
    double kphiderdisk() const { return kphi() / kr() / 128; }
    double kzder() const { return 1.0 / 64; }
    double krder() const { return 1.0 / 128; }

    double benddecode(unsigned int ibend, unsigned int layerdisk, bool isPSmodule) const {
      if (layerdisk >= N_LAYER && (!isPSmodule))
        layerdisk += N_DISK;
      double bend = benddecode_[layerdisk][ibend];
      assert(bend < 99.0);
      return bend;
    }

    double bendcut(unsigned int ibend, unsigned int layerdisk, bool isPSmodule) const {
      if (layerdisk >= N_LAYER && (!isPSmodule))
        layerdisk += N_DISK;
      double bendcut = bendcut_[layerdisk][ibend];
      if (bendcut <= 0.0)
        edm::LogError("Tracklet") << "bendcut : " << layerdisk << " " << ibend << " " << isPSmodule;
      assert(bendcut > 0.0);
      return bendcut;
    }

    // DTC in given ATCA crate slot.
    std::string slotToDTCname(unsigned int slot) const { return slotToDTCname_.at(slot); }

    // Tracker layers read by given DTC.
    const std::vector<int>& dtcLayers(const std::string& dtcName) const {
      auto iter = dtclayers_.find(dtcName);
      assert(iter != dtclayers_.end());
      return iter->second;
    }

    double bendcutte(int ibend, int layerdisk, bool isPSmodule) const { return bendcut(ibend, layerdisk, isPSmodule); }

    double bendcutme(int ibend, int layerdisk, bool isPSmodule) const {
      //Should understand why larger cut needed in disks
      double fact = (layerdisk < N_LAYER) ? 1.0 : 1.8;
      return fact * bendcut(ibend, layerdisk, isPSmodule);
    }

    bool useCalcBendCuts = true;

    double bendcutTE(unsigned int seed, bool inner) const {
      if (inner) {
        return bendcutTE_[seed][0];
      } else {
        return bendcutTE_[seed][1];
      }
    }

    double bendcutME(unsigned int layerdisk, bool isPSmodule) const {
      if (layerdisk >= N_LAYER && (!isPSmodule))
        layerdisk += N_DISK;

      return bendcutME_[layerdisk];
    }

    //projection layers by seed index. For each seeding index (row) the list of layers that we consider projections to
    const std::array<unsigned int, N_LAYER - 2>& projlayers(unsigned int iSeed) const { return projlayers_.at(iSeed); }

    //projection disks by seed index. For each seeding index (row) the list of diks that we consider projections to
    const std::array<unsigned int, N_DISK>& projdisks(unsigned int iSeed) const { return projdisks_.at(iSeed); }

    bool barrelSeed(unsigned int iSeed) const {
      return iSeed == Seed::L1L2 || iSeed == Seed::L2L3 || iSeed == Seed::L3L4 || iSeed == Seed::L5L6;
    }
    bool diskSeed(unsigned int iSeed) const { return iSeed == Seed::D1D2 || iSeed == Seed::D3D4; }
    bool overlapSeed(unsigned int iSeed) const { return iSeed == Seed::L1D1 || iSeed == Seed::L2D1; }

  private:
    const Setup* setup_;

    std::string fitPatternFile_;
    std::string processingModulesFile_;
    std::string memoryModulesFile_;
    std::string wiresFile_;
    std::string wiresJSONFile_;

    double rcrit_{55.0};  // critical radius for the hourglass configuration

    double dphicritmc_{0.005};

    //fraction of full r and z range that stubs can be located within layer/disk
    double deltarzfract_{32.0};

    double maxt_{32.0};  //range in t that we must cover

    std::array<double, N_LAYER> rmean_{{24.932, 37.178, 52.266, 68.760, 86.016, 108.311}};
    std::array<double, N_DISK> zmean_{{131.191, 154.980, 185.332, 221.602, 265.020}};

    std::array<unsigned int, N_LAYER + N_DISK> nndbitsstub_{{0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1}};
    std::array<unsigned int, N_LAYER + N_DISK> nzbitsstub_{{12, 12, 12, 8, 8, 8, 7, 7, 7, 7, 7}};
    std::array<unsigned int, N_LAYER + N_DISK> nphibitsstub_{{14, 14, 14, 17, 17, 17, 14, 14, 14, 14, 14}};
    std::array<unsigned int, N_LAYER + N_DISK> nrbitsstub_{{7, 7, 7, 7, 7, 7, 11, 11, 11, 11, 11}};

    unsigned int nrbitsprojderdisk_{9};
    unsigned int nbitsphiprojderL123_{10};
    unsigned int nbitsphiprojderL456_{10};
    unsigned int nbitszprojderL123_{10};
    unsigned int nbitszprojderL456_{9};

    unsigned int nbendbitsmedisk_{4};  // Always 4 bits even for PS disk hits, for HLS compatibility

    std::set<unsigned int> useseeding_{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};

    std::array<unsigned int, N_LAYER + N_DISK> nbitsallstubs_{{3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2}};
    std::array<unsigned int, N_LAYER + N_DISK> nbitsvmme_{{2, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2}};

    std::map<unsigned int, std::vector<int>> nbitsvmte_ = {{Seed::L1L2, {2, 3, 0}},
                                                           {Seed::L2L3, {2, 3, 0}},
                                                           {Seed::L3L4, {2, 3, 0}},     //2 L3L4
                                                           {Seed::L5L6, {2, 3, 0}},     //3 L5L6
                                                           {Seed::D1D2, {2, 3, 0}},     //4 D1D2
                                                           {Seed::D3D4, {2, 3, 0}},     //5 D3D4
                                                           {Seed::L1D1, {1, 3, 0}},     //6 L1D1
                                                           {Seed::L2D1, {1, 3, 0}},     //7 L2D1
                                                           {Seed::L3L4L2, {2, 3, 0}},   //8 L3L4L2
                                                           {Seed::L5L6L4, {2, 3, 0}},   //9 L5L6L4
                                                           {Seed::L2L3D1, {3, 2, 2}},   //10 L2L3D1
                                                           {Seed::D1D2L2, {2, 2, 1}}};  //11 D1D2L2

    // FIX: There should be 3 PS10G slots & 3 PS (5G) ones.
    // (Will change output files used by HLS).
    std::vector<std::string> slotToDTCname_{
        "PS10G_1", "PS10G_2", "PS10G_3", "PS10G_4", "PS_1", "PS_2", "2S_1", "2S_2", "2S_3", "2S_4", "2S_5", "2S_6"};

    std::map<std::string, std::vector<int>> dtclayers_{{"PS10G_1", {0, 6, 8, 10}},
                                                       {"PS10G_2", {0, 7, 9}},
                                                       {"PS10G_3", {1, 7}},
                                                       {"PS10G_4", {6, 8, 10}},
                                                       {"PS_1", {2, 7}},
                                                       {"PS_2", {2, 9}},
                                                       {"2S_1", {3, 4}},
                                                       {"2S_2", {4}},
                                                       {"2S_3", {5}},
                                                       {"2S_4", {5, 8}},
                                                       {"2S_5", {6, 9}},
                                                       {"2S_6", {7, 10}}};

    double rmindiskvm_{22.5};
    double rmaxdiskvm_{67.0};

    double rmaxdiskl1overlapvm_{45.0};
    double rmindiskl2overlapvm_{40.0};
    double rmindiskl3overlapvm_{50.0};

    double rPS2S_{60.0};

    double z0cut_{15.0};

    double disp_z0cut_{27.0};

    unsigned int NLONGVMBITS_{3};

    //If the zlength_ is change the digitization parameters in TrackerDTC/python/Setup_cfi.py
    //need to be updated correspondingly
    double zlength_{124.0};
    double rmaxdisk_{zlength_};  //radial and z scales has to be the same
    double rmindisk_{20.0};

    double zsepdisk_{1.5};  //cm

    double half2SmoduleWidth_{4.57};

    double maxrinv_{0.006};
    double maxd0_{10.0};

    unsigned int nbitsd0_{13};

    double ptmin_{2.0};  //minumim pt for tracks

    double ptcutte_{1.8};  //Minimum pt in TE

    // VALUE AUTOMATICALLY INCREASED FOR EXTENDED TRACKING BY PYTHON CFG
    unsigned int nbitstrackletindex_{7};  //Bits used to store the tracklet index

    unsigned int nbitsitc_{4};           //Bits used to store the iTC, a unique
                                         //identifier assigned to each TC within a sector
    unsigned int nbitsseed_{3};          //Bits used to store the seed number
    unsigned int nbitsseedextended_{4};  //Bits used to store the seed number
                                         //in the extended project

    //Bits used to store track parameter in tracklet
    int nbitsrinv_{14};
    int nbitsphi0_{18};
    int nbitst_{15};   //change from 14 to 15?
    int nbitsz0_{11};  //change from 10 to 11

    //projections are coarsened from global to stub precision

    //projection to R parameters
    int SS_phiL_shift_{0};
    int PS_zL_shift_{0};  // z projections have global precision in ITC

    int SS_phiderL_shift_{-5};
    int PS_zderL_shift_{-7};  // Kderz = 2^shift * Kz/Kr
    int SS_zderL_shift_{-7};

    //projection to Z parameters
    int SS_phiD_shift_{3};
    int PS_rD_shift_{1};  // a bug?! coarser by a factor of two then stubs??

    int SS_phiderD_shift_{-4};
    int PS_rderD_shift_{-6};  //Kderrdisk = 2^shift * Kr/Kz

    //numbers needed for matches & fit, unclear what they are.
    int phi0bitshift_{1};
    int phiderbitshift_{7};
    int zderbitshift_{6};

    int phiresidbits_{12};
    int zresidbits_{9};
    int rresidbits_{8};

    //Trackfit
    int fitrinvbitshift_{9};  //6 OK?
    int fitphi0bitshift_{6};  //4 OK?
    int fittbitshift_{10};    //4 OK? //lower number gives rounding problems
    int fitz0bitshift_{8};    //6 OK?

    //r correction bits
    int rcorrbits_{6};

    int chisqphifactbits_{14};
    int chisqzfactbits_{14};

    std::array<unsigned int, N_SEED> teunits_{{5, 2, 5, 3, 3, 2, 3, 2, 0, 0, 0, 0}};       //teunits used by seed
    std::array<unsigned int, N_SEED> trpunits_{{0, 0, 0, 0, 0, 0, 0, 0, 10, 10, 10, 10}};  //trpunits used by seed

    std::array<unsigned int, N_LAYER + N_DISK> vmrlutzbits_{
        {7, 7, 7, 7, 7, 7, 3, 3, 3, 3, 3}};  // zbits used by LUT in VMR
    std::array<unsigned int, N_LAYER + N_DISK> vmrlutrbits_{
        {4, 4, 4, 4, 4, 4, 8, 8, 8, 8, 8}};  // rbits used by LUT in VMR

    //inner  (3 = #stubs/triplet, only row 1+2 used for tracklet)
    //outer
    //outermost (triplets only)
    std::map<unsigned int, std::array<int, 3>> nfinephi_{{Seed::L1L2, {{2, 3, 0}}},     //L1L2
                                                         {Seed::L2L3, {{2, 3, 0}}},     //L2L3
                                                         {Seed::L3L4, {{2, 3, 0}}},     //L3L4
                                                         {Seed::L5L6, {{2, 3, 0}}},     //L5L6
                                                         {Seed::D1D2, {{2, 3, 0}}},     //D1D2
                                                         {Seed::D3D4, {{2, 3, 0}}},     //D3D4
                                                         {Seed::L1D1, {{2, 3, 0}}},     //L1D1
                                                         {Seed::L2D1, {{2, 3, 0}}},     //L2D1
                                                         {Seed::L3L4L2, {{2, 3, 0}}},   //L3L4L2
                                                         {Seed::L5L6L4, {{2, 3, 0}}},   //L5L6L4
                                                         {Seed::L2L3D1, {{2, 3, 3}}},   //L2L3D1
                                                         {Seed::D1D2L2, {{2, 3, 3}}}};  //D1D2L2

    //These are the number of bits used for the VM regions in the TE by seedindex
    std::map<unsigned int, std::array<int, 3>> nphireg_{
        {Seed::L1L2, {{5, 5, 0}}},    //L1L2
        {Seed::L2L3, {{4, 5, 0}}},    //L2L3
        {Seed::L3L4, {{4, 5, 0}}},    //L3L4
        {Seed::L5L6, {{4, 5, 0}}},    //L5L6
        {Seed::D1D2, {{4, 5, 0}}},    //D1D2
        {Seed::D3D4, {{4, 5, 0}}},    //D3D4
        {Seed::L1D1, {{4, 5, 0}}},    //L1D1
        {Seed::L2D1, {{3, 5, 0}}},    //L2D1
        {Seed::L3L4L2, {{4, 5, 0}}},  //L3L4L2, was {4, 4, 0}
        {Seed::L5L6L4, {{4, 5, 0}}},  //L5L6L4, was {4, 4, 0}
        {Seed::L2L3D1, {{5, 4, 4}}},  //L2L3D1
        {Seed::D1D2L2, {{4, 4, 3}}},  //D1D2L2. was {4, 4, 4}
    };

    // These are the number of bits to represent lutval for VM memories in TE
    std::map<unsigned int, std::array<int, 3>> lutwidthtab_{{Seed::L1L2, {{10, 6, 0}}},    //L1L2
                                                            {Seed::L2L3, {{10, 6, 0}}},    //L2L3
                                                            {Seed::L3L4, {{10, 6, 0}}},    //L3L4
                                                            {Seed::L5L6, {{10, 6, 0}}},    //L5L6
                                                            {Seed::D1D2, {{10, 10, 0}}},   //D1D2
                                                            {Seed::D3D4, {{10, 10, 0}}},   //D3D4
                                                            {Seed::L1D1, {{10, 10, 0}}},   //L1D1
                                                            {Seed::L2D1, {{10, 10, 0}}},   //L2D1
                                                            {Seed::L3L4L2, {{0, 0, 0}}},   //L3L4L2
                                                            {Seed::L5L6L4, {{0, 0, 0}}},   //L5L6L4
                                                            {Seed::L2L3D1, {{11, 6, 4}}},  //L2L3D1
                                                            {Seed::D1D2L2, {{0, 0, 6}}}};  //D1D2L2

    // These are the number of bits to represent lutval for VM memories in TED
    // TO DO: tune lutwidthtabextended_ values
    std::map<unsigned int, std::array<int, 3>> lutwidthtabextended_{{Seed::L1L2, {{21, 21, 21}}},     //L1L2
                                                                    {Seed::L2L3, {{21, 21, 21}}},     //L2L3
                                                                    {Seed::L3L4, {{21, 21, 21}}},     //L3L4
                                                                    {Seed::L5L6, {{21, 21, 21}}},     //L5L6
                                                                    {Seed::D1D2, {{21, 21, 21}}},     //D1D2
                                                                    {Seed::D3D4, {{21, 21, 21}}},     //D3D4
                                                                    {Seed::L1D1, {{21, 21, 21}}},     //L1D1
                                                                    {Seed::L2D1, {{21, 21, 21}}},     //L2D1
                                                                    {Seed::L3L4L2, {{21, 21, 21}}},   //L3L4L2
                                                                    {Seed::L5L6L4, {{21, 21, 21}}},   //L5L6L4
                                                                    {Seed::L2L3D1, {{21, 21, 21}}},   //L2L3D1
                                                                    {Seed::D1D2L2, {{21, 21, 21}}}};  //D1D2L2

    //layers/disks used by each seed
    std::map<unsigned int, std::array<int, 3>> seedlayers_{{Seed::L1L2, {{0, 1, -1}}},    //L1L2
                                                           {Seed::L2L3, {{1, 2, -1}}},    //L2L3
                                                           {Seed::L3L4, {{2, 3, -1}}},    //L3L4
                                                           {Seed::L5L6, {{4, 5, -1}}},    //L5L6
                                                           {Seed::D1D2, {{6, 7, -1}}},    //D1D2
                                                           {Seed::D3D4, {{8, 9, -1}}},    //D3D4
                                                           {Seed::L1D1, {{0, 6, -1}}},    //L1D1
                                                           {Seed::L2D1, {{1, 6, -1}}},    //L2D1
                                                           {Seed::L3L4L2, {{2, 3, 1}}},   //L3L4L2
                                                           {Seed::L5L6L4, {{4, 5, 3}}},   //L5L6L4
                                                           {Seed::L2L3D1, {{1, 2, 6}}},   //L2L3D1
                                                           {Seed::D1D2L2, {{6, 7, 1}}}};  //D1D2L2

    //Number of tracklet calculators for the prompt seeding combinations
    std::map<unsigned int, unsigned int> ntc_{{Seed::L1L2, 12},     //L1L2
                                              {Seed::L2L3, 4},      //L2L3
                                              {Seed::L3L4, 4},      //L3L4
                                              {Seed::L5L6, 4},      //L5L6
                                              {Seed::D1D2, 4},      //D1D2
                                              {Seed::D3D4, 4},      //D3D4
                                              {Seed::L1D1, 8},      //L1D1
                                              {Seed::L2D1, 4},      //L2D1
                                              {Seed::L3L4L2, 10},   //L3L4L2
                                              {Seed::L5L6L4, 10},   //L5L6L4
                                              {Seed::L2L3D1, 10},   //L2L3D1
                                              {Seed::D1D2L2, 10}};  //D1D2L2

    //projection layers by seed index. For each seeding index (row) the list of layers that we consider projections to
    std::map<unsigned int, std::array<unsigned int, N_LAYER - 2>> projlayers_{{Seed::L1L2, {{3, 4, 5, 6}}},  //L1L2
                                                                              {Seed::L2L3, {{1, 4, 5, 6}}},  //L2L3
                                                                              {Seed::L3L4, {{1, 2, 5, 6}}},  //L3L4
                                                                              {Seed::L5L6, {{1, 2, 3, 4}}},  //L5L6
                                                                              {Seed::D1D2, {{1, 2}}},        //D1D2
                                                                              {Seed::D3D4, {{1}}},           //D3D4
                                                                              {Seed::L1D1, {{}}},            //L1D1
                                                                              {Seed::L2D1, {{1}}},           //L2D1
                                                                              {Seed::L3L4L2, {{1, 5, 6}}},   //L3L4L2
                                                                              {Seed::L5L6L4, {{1, 2, 3}}},   //L5L6L4
                                                                              {Seed::L2L3D1, {{1}}},         //L2L3D1
                                                                              {Seed::D1D2L2, {{1}}}};        //D1D2L2

    //projection disks by seed index. For each seeding index (row) the list of diks that we consider projections to
    std::map<unsigned int, std::array<unsigned int, N_DISK>> projdisks_{{Seed::L1L2, {{1, 2, 3, 4}}},  //L1L2
                                                                        {Seed::L2L3, {{1, 2, 3, 4}}},  //L2L3
                                                                        {Seed::L3L4, {{1, 2}}},        //L3L4
                                                                        {Seed::L5L6, {{}}},            //L5L6
                                                                        {Seed::D1D2, {{3, 4, 5}}},     //D1D2
                                                                        {Seed::D3D4, {{1, 2, 5}}},     //D3D4
                                                                        {Seed::L1D1, {{2, 3, 4, 5}}},  //L1D1
                                                                        {Seed::L2D1, {{2, 3, 4}}},     //L2D1
                                                                        {Seed::L3L4L2, {{1, 2, 3}}},   //L3L4L2
                                                                        {Seed::L5L6L4, {{}}},          //L5L6L4
                                                                        {Seed::L2L3D1, {{2, 3, 4}}},   //L2L3D1
                                                                        {Seed::D1D2L2, {{3, 4}}}};     //D1D2L2

    //rphi cuts for layers - the column is the seedindex
    std::map<unsigned int, std::array<double, N_LAYER>> rphimatchcut_{
        {Seed::L1L2, {{0.00, 0.00, 0.10, 0.19, 0.40, 0.50}}},     //L1L2
        {Seed::L2L3, {{0.10, 0.00, 0.00, 0.19, 0.40, 0.00}}},     //L2L3
        {Seed::L3L4, {{0.07, 0.06, 0.00, 0.00, 0.08, 0.19}}},     //L3L4
        {Seed::L5L6, {{0.08, 0.08, 0.08, 0.05, 0.00, 0.00}}},     //L5L6
        {Seed::D1D2, {{0.07, 0.05, 0.00, 0.00, 0.00, 0.00}}},     //D1D2
        {Seed::D3D4, {{0.05, 0.00, 0.00, 0.00, 0.00, 0.00}}},     //D3D4
        {Seed::L1D1, {{0.00, 0.00, 0.00, 0.00, 0.00, 0.00}}},     //L1D1
        {Seed::L2D1, {{0.05, 0.00, 0.00, 0.00, 0.00, 0.00}}},     //L2D1
        {Seed::L3L4L2, {{0.08, 0.00, 0.00, 0.00, 0.08, 0.20}}},   //L3L4L2
        {Seed::L5L6L4, {{0.15, 0.10, 0.08, 0.00, 0.00, 0.00}}},   //L5L6L4
        {Seed::L2L3D1, {{0.125, 0.00, 0.00, 0.00, 0.00, 0.00}}},  //L2L3D1
        {Seed::D1D2L2, {{0.15, 0.00, 0.00, 0.00, 0.00, 0.00}}}};  //D1D2L2

    //z cuts for layers - the column is the seedindex
    std::map<unsigned int, std::array<double, N_LAYER>> zmatchcut_{
        {Seed::L1L2, {{0.00, 0.00, 0.70, 3.00, 3.00, 4.00}}},     //L1L2
        {Seed::L2L3, {{0.70, 0.00, 0.00, 3.00, 3.00, 0.00}}},     //L2L3
        {Seed::L3L4, {{5.50, 3.50, 0.00, 0.00, 8.00, 9.50}}},     //L3L4
        {Seed::L5L6, {{15.0, 15.0, 9.00, 7.00, 0.00, 0.00}}},     //L5L6
        {Seed::D1D2, {{1.50, 1.25, 0.00, 0.00, 0.00, 0.00}}},     //D1D2
        {Seed::D3D4, {{2.00, 0.00, 0.00, 0.00, 0.00, 0.00}}},     //D3D4
        {Seed::L1D1, {{0.00, 0.00, 0.00, 0.00, 0.00, 0.00}}},     //L1D1
        {Seed::L2D1, {{1.50, 0.00, 0.00, 0.00, 0.00, 0.00}}},     //L2D1
        {Seed::L3L4L2, {{1.00, 0.00, 0.00, 0.00, 4.50, 4.50}}},   //L3L4L2
        {Seed::L5L6L4, {{8.00, 7.00, 5.00, 0.00, 0.00, 0.00}}},   //L5L6L4
        {Seed::L2L3D1, {{1.00, 0.00, 0.00, 0.00, 0.00, 0.00}}},   //L2L3D1
        {Seed::D1D2L2, {{1.50, 0.00, 0.00, 0.00, 0.00, 0.00}}}};  //D1D2L2

    //rphi cuts for PS modules in disks - the column is the seedindex
    std::map<unsigned int, std::array<double, N_DISK>> rphicutPS_{
        {Seed::L1L2, {{0.20, 0.20, 0.25, 0.50, 0.00}}},     //L1L2
        {Seed::L2L3, {{0.20, 0.20, 0.20, 0.20, 0.00}}},     //L2L3
        {Seed::L3L4, {{0.00, 0.00, 0.00, 0.00, 0.00}}},     //L3L4
        {Seed::L5L6, {{0.00, 0.00, 0.00, 0.00, 0.00}}},     //L5L6
        {Seed::D1D2, {{0.00, 0.00, 0.15, 0.20, 0.25}}},     //D1D2
        {Seed::D3D4, {{0.10, 0.10, 0.00, 0.00, 0.10}}},     //D3D4
        {Seed::L1D1, {{0.00, 0.10, 0.20, 0.30, 0.50}}},     //L1D1
        {Seed::L2D1, {{0.00, 0.10, 0.20, 0.50, 0.00}}},     //L2D1
        {Seed::L3L4L2, {{0.00, 0.00, 0.00, 0.00, 0.00}}},   //L3L4L2
        {Seed::L5L6L4, {{0.00, 0.00, 0.00, 0.00, 0.00}}},   //L5L6L4
        {Seed::L2L3D1, {{0.00, 0.15, 0.00, 0.00, 0.00}}},   //L2L3D1
        {Seed::D1D2L2, {{0.00, 0.00, 0.20, 0.00, 0.00}}}};  //D1D2L2

    //r cuts for PS modules in disks - the column is the seedindex
    std::map<unsigned int, std::array<double, N_DISK>> rcutPS_{
        {Seed::L1L2, {{0.50, 0.50, 0.50, 0.50, 0.00}}},     //L1L2
        {Seed::L2L3, {{0.50, 0.50, 0.50, 0.50, 0.00}}},     //L2L3
        {Seed::L3L4, {{0.00, 0.00, 0.00, 0.00, 0.00}}},     //L3L4
        {Seed::L5L6, {{0.00, 0.00, 0.00, 0.00, 0.00}}},     //L5L6
        {Seed::D1D2, {{0.00, 0.00, 0.50, 0.80, 1.00}}},     //D1D2
        {Seed::D3D4, {{0.50, 0.50, 0.00, 0.00, 0.50}}},     //D3D4
        {Seed::L1D1, {{0.00, 0.50, 0.60, 1.00, 2.00}}},     //L1D1
        {Seed::L2D1, {{0.00, 0.50, 0.80, 1.00, 0.00}}},     //L2D1
        {Seed::L3L4L2, {{0.00, 0.00, 0.00, 0.00, 0.00}}},   //L3L4L2
        {Seed::L5L6L4, {{0.00, 0.00, 0.00, 0.00, 0.00}}},   //L5L6L4
        {Seed::L2L3D1, {{0.00, 0.50, 0.00, 0.00, 0.00}}},   //L2L3D1
        {Seed::D1D2L2, {{0.00, 0.00, 0.40, 0.00, 0.00}}}};  //D1D2L2

    //rphi cuts for 2S modules in disks = the column is the seedindex
    std::map<unsigned int, std::array<double, N_DISK>> rphicut2S_{
        {Seed::L1L2, {{0.50, 0.50, 0.50, 0.50, 0.00}}},     //L1L2
        {Seed::L2L3, {{0.50, 0.50, 0.50, 0.50, 0.00}}},     //L2L3
        {Seed::L3L4, {{0.80, 0.80, 0.00, 0.00, 0.00}}},     //L3L4
        {Seed::L5L6, {{0.00, 0.00, 0.00, 0.00, 0.00}}},     //L5L6
        {Seed::D1D2, {{0.00, 0.00, 0.15, 0.20, 0.40}}},     //D1D2
        {Seed::D3D4, {{0.00, 0.00, 0.00, 0.00, 0.20}}},     //D3D4
        {Seed::L1D1, {{0.00, 0.50, 0.20, 0.25, 0.40}}},     //L1D1
        {Seed::L2D1, {{0.00, 0.15, 0.25, 0.50, 0.00}}},     //L2D1
        {Seed::L3L4L2, {{0.20, 0.30, 0.00, 0.00, 0.00}}},   //L3L4L2
        {Seed::L5L6L4, {{0.00, 0.00, 0.00, 0.00, 0.00}}},   //L5L6L4
        {Seed::L2L3D1, {{0.00, 0.68, 0.80, 0.60, 0.00}}},   //L2L3D1
        {Seed::D1D2L2, {{0.00, 0.00, 0.10, 0.40, 0.80}}}};  //D1D2L2

    //r cuts for 2S modules in disks -the column is the seedinde
    std::map<unsigned int, std::array<double, N_DISK>> rcut2S_{
        {Seed::L1L2, {{3.60, 3.60, 3.60, 3.60, 0.00}}},     //L1L2
        {Seed::L2L3, {{3.60, 3.60, 3.60, 3.60, 0.00}}},     //L2L3
        {Seed::L3L4, {{3.60, 3.60, 0.00, 0.00, 0.00}}},     //L3L4
        {Seed::L5L6, {{0.00, 0.00, 0.00, 0.00, 0.00}}},     //L5L6
        {Seed::D1D2, {{0.00, 0.00, 3.60, 3.60, 3.60}}},     //D1D2
        {Seed::D3D4, {{0.00, 0.00, 0.00, 0.00, 3.40}}},     //D3D4
        {Seed::L1D1, {{0.00, 3.60, 3.60, 3.50, 3.70}}},     //L1D1
        {Seed::L2D1, {{0.00, 3.40, 3.60, 3.60, 0.00}}},     //L2D1
        {Seed::L3L4L2, {{3.00, 3.00, 0.00, 0.00, 0.00}}},   //L3L4L2
        {Seed::L5L6L4, {{0.00, 0.00, 0.00, 0.00, 0.00}}},   //L5L6L4
        {Seed::L2L3D1, {{0.00, 3.00, 3.60, 3.00, 0.00}}},   //L2L3D1
        {Seed::D1D2L2, {{0.00, 0.00, 3.00, 3.00, 3.00}}}};  //D1D2L2

    //returns the mean bend (in strips at a 1.8 mm separation) for bendcode
    std::array<std::array<double, 16>, 16> benddecode_{
        {{{0.0, 0.5, 0.7, 0.8, 89.9, -1.0, -0.9, -0.8, 99.9, 99.9, 99.9, 99.9, 99.9, 99.9, 99.9, 99.9}},  //L1 PS
         {{0.0, 0.7, 1.0, 1.5, 89.9, -1.5, -1.0, -0.7, 99.9, 99.9, 99.9, 99.9, 99.9, 99.9, 99.9, 99.9}},  //L2 PS
         {{0.0, 1.0, 1.8, 2.2, 89.9, -2.2, -1.8, -1.0, 99.9, 99.9, 99.9, 99.9, 99.9, 99.9, 99.9, 99.9}},  //L3 PS
         {{0.0, 0.7, 1.2, 1.8, 2.1, 2.6, 3.2, 3.5, 89.9, -3.5, -3.2, -2.6, -2.1, -1.8, -1.2, -0.7}},      //L4 2S
         {{0.0, 0.8, 1.2, 1.8, 2.2, 3.2, 4.1, 4.4, 89.9, -4.4, -4.1, -3.2, -2.2, -1.8, -1.2, -0.8}},      //L5 2S
         {{0.0, 0.9, 1.8, 2.8, 3.8, 4.5, 5.3, 5.9, 89.9, -5.9, -5.3, -4.5, -3.8, -2.8, -1.8, -0.9}},      //L6 2S
         {{0.0, 0.8, 1.2, 2.0, 89.9, -2.0, -1.2, -0.8, 99.9, 99.9, 99.9, 99.9, 99.9, 99.9, 99.9, 99.9}},  //D1 PS
         {{0.0, 1.5, 1.8, 2.4, 89.9, -2.4, -1.8, -1.4, 99.9, 99.9, 99.9, 99.9, 99.9, 99.9, 99.9, 99.9}},  //D2 PS
         {{0.0, 1.7, 2.0, 2.2, 89.9, -2.2, -2.0, -1.7, 99.9, 99.9, 99.9, 99.9, 99.9, 99.9, 99.9, 99.9}},  //D3 PS
         {{0.0, 1.8, 2.0, 2.4, 89.9, -2.4, -2.0, -1.8, 99.9, 99.9, 99.9, 99.9, 99.9, 99.9, 99.9, 99.9}},  //D4 PS
         {{0.0, 2.0, 2.2, 2.4, 89.9, -2.4, -2.0, -1.8, 99.9, 99.9, 99.9, 99.9, 99.9, 99.9, 99.9, 99.9}},  //D5 PS
         {{0.0, 1.8, 2.3, 2.5, 3.0, 3.9, 4.5, 5.2, 89.9, -5.2, -4.5, -3.9, -3.0, -2.5, -2.3, -1.8}},      //D1 2S
         {{0.0, 2.0, 2.4, 2.9, 3.2, 4.0, 4.8, 5.2, 89.9, -5.2, -4.8, -4.0, -3.2, -2.9, -2.4, -2.0}},      //D2 2S
         {{0.0, 2.0, 2.4, 2.7, 3.6, 3.7, 4.4, 4.6, 89.9, -4.6, -4.4, -3.7, -3.6, -2.7, -2.4, -2.0}},      //D3 2S
         {{0.0, 2.0, 2.6, 3.2, 3.8, 4.0, 4.4, 4.4, 89.9, -4.4, -4.4, -4.0, -3.8, -3.2, -2.6, -2.0}},      //D4 2S
         {{0.0, 2.0, 3.2, 3.4, 3.9, 3.9, 4.4, 4.4, 89.9, -4.4, -4.4, -3.9, -3.9, -3.4, -3.2, -2.0}}}};    //D5 2S

    //returns the bend 'cut' (in strips at a 1.8 mm separation) for bendcode
    std::array<std::array<double, 16>, 16> bendcut_{
        {{{1.5, 1.2, 0.8, 0.8, 99.9, 0.8, 0.8, 1.2, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0}},  //L1 PS
         {{1.5, 1.3, 1.0, 1.0, 99.9, 1.0, 1.0, 1.3, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0}},  //L2 PS
         {{1.6, 1.5, 1.0, 1.0, 99.9, 1.0, 1.0, 1.5, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0}},  //L3 PS
         {{1.6, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 99.9, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0}},          //L4 2S
         {{1.6, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 99.9, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0}},          //L5 2S
         {{1.6, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 99.9, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0}},          //L6 2S
         {{1.8, 1.6, 1.6, 1.6, 99.9, 1.6, 1.6, 1.6, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0}},  //D1 PS
         {{1.8, 1.6, 1.6, 1.6, 99.9, 1.6, 1.6, 1.6, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0}},  //D2 PS
         {{1.8, 1.6, 1.6, 1.6, 99.9, 1.6, 1.6, 1.6, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0}},  //D3 PS
         {{2.2, 1.6, 1.6, 1.6, 99.9, 1.6, 1.6, 1.6, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0}},  //D4 PS
         {{2.2, 1.6, 1.6, 1.6, 99.9, 1.6, 1.6, 1.6, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0}},  //D5 PS
         {{2.0, 1.2, 1.2, 1.2, 1.5, 1.5, 1.5, 1.5, 99.9, 1.5, 1.5, 1.5, 1.5, 1.2, 1.2, 1.2}},          //D1 2S
         {{2.0, 1.2, 1.2, 1.2, 1.5, 1.5, 1.5, 1.5, 99.9, 1.5, 1.5, 1.5, 1.5, 1.2, 1.2, 1.2}},          //D2 2S
         {{2.2, 1.5, 1.5, 1.5, 2.0, 2.0, 2.0, 2.0, 99.9, 2.0, 2.0, 2.0, 2.0, 1.5, 1.5, 1.5}},          //D3 2S
         {{2.5, 1.5, 1.5, 2.0, 2.0, 2.0, 2.0, 2.0, 99.9, 2.0, 2.0, 2.0, 2.0, 2.0, 1.5, 1.5}},          //D4 2S
         {{2.5, 1.5, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 99.9, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.5}}}};        //D5 2S

    double FEbendcut = sqrt(1 / 6.0);

    double bendcutTE_[N_SEED][2] = {{2.2 * FEbendcut, 2.5 * FEbendcut},   //L1L2
                                    {2.0 * FEbendcut, 2.0 * FEbendcut},   //L2L3
                                    {2.0 * FEbendcut, 2.6 * FEbendcut},   //L3L4
                                    {2.4 * FEbendcut, 2.4 * FEbendcut},   //L5L6
                                    {2.5 * FEbendcut, 2.2 * FEbendcut},   //D1D2 PS
                                    {2.0 * FEbendcut, 2.0 * FEbendcut},   //D3D4 PS
                                    {2.0 * FEbendcut, 2.4 * FEbendcut},   //L1D1 PS
                                    {2.2 * FEbendcut, 2.2 * FEbendcut},   //L2D1 PS
                                    {2.5 * FEbendcut, 2.5 * FEbendcut},   //L2L3L4
                                    {2.5 * FEbendcut, 2.5 * FEbendcut},   //L4L5L6
                                    {2.5 * FEbendcut, 2.5 * FEbendcut},   //L2L3D1
                                    {100 * FEbendcut, 100 * FEbendcut}};  //D1D2L2

    double bendcutME_[N_LAYER + 2 * N_DISK] = {2.0 * FEbendcut,   //0  L1
                                               2.5 * FEbendcut,   //1  L2
                                               2.0 * FEbendcut,   //2  L3
                                               2.5 * FEbendcut,   //3  L4
                                               2.2 * FEbendcut,   //4  L5
                                               2.3 * FEbendcut,   //5  L6
                                               4.0 * FEbendcut,   //6  D1 PS
                                               3.5 * FEbendcut,   //7  D2 PS
                                               3.5 * FEbendcut,   //8  D3 PS
                                               3.5 * FEbendcut,   //9  D4 PS
                                               2.7 * FEbendcut,   //10 D5 PS
                                               3.5 * FEbendcut,   //11 D1 2S
                                               3.4 * FEbendcut,   //12 D2 2S
                                               3.5 * FEbendcut,   //13 D3 2S
                                               3.7 * FEbendcut,   //14 D4 2S
                                               3.5 * FEbendcut};  //15 D5 2S

    // Offset to the maximum number of steps in each processing step:
    // Set to 0 (default) means standard truncation
    // Set to large value, e.g. 10000, to disable truncation
    unsigned int maxstepoffset_{0};
    // turn off truncation for displaced tracking (not implemented properly for displaced seeding)
    unsigned int maxstepoffset_extended_{10000};

    //Number of processing steps for one event (108=18TM*240MHz/40MHz)

    //IR should be set to 108 to match the FW for the summer chain, but ultimately should be at 156
    std::unordered_map<std::string, unsigned int> maxstep_{
        {"IR", 156},  //IR will run at a higher clock speed to handle
                      //input links running at 25 Gbits/s
        //Set to 108 to match firmware project 240 MHz clock
        {"VMR", 108},
        {"TB", 108},
        {"PC", 108},
        {"MP", 108},
        {"TP", 108},
        {"TPD", 108},
        {"TRE", 108},
        {"DR", 108}};  //Specifies how many tracks allowed per bin in DR

    // If set to true this will generate debub printout in text files
    std::unordered_map<std::string, bool> writeMonitorData_{{"IL", false},
                                                            {"TE", false},
                                                            {"CT", false},
                                                            {"HitPattern", false},
                                                            {"ChiSq", false},
                                                            {"Seeds", false},
                                                            {"FT", false},
                                                            {"Residuals", false},
                                                            {"StubBend", false},
                                                            {"MC", false},
                                                            {"MP", false},
                                                            {"ME", false},
                                                            {"AP", false},
                                                            {"VMP", false},
                                                            {"TrackProjOcc", false},
                                                            {"TC", false},
                                                            {"Pars", false},
                                                            {"TPars", false},
                                                            {"TPD", false},
                                                            {"TrackletPars", false},
                                                            {"ProjectionCalculator", false},
                                                            {"MPDiskProjection", false},
                                                            {"TED", false},
                                                            {"TP", false},
                                                            {"PC", false},
                                                            {"TRE", false},
                                                            {"VMR", false},
                                                            {"StubsLayer", false},
                                                            {"StubsLayerSector", false},
                                                            {"HitEff", false},
                                                            {"MatchEff", false},
                                                            {"IFit", false},
                                                            {"AS", false},
                                                            {"WriteEmptyProj", false}};

    std::array<double, N_DSS_MOD> rDSSinner_mod_{{68.9391, 78.7750, 85.4550, 96.3150, 102.3160}};
    std::array<double, N_DSS_MOD> rDSSouter_mod_{{66.4903, 76.7750, 84.4562, 94.9920, 102.3160}};

    //we want the center of the two strip positions in a module, not just the center of a module
    double halfstrip_{2.5};

    // various printouts for debugging and warnings
    bool printDebugKF_{false};   // if true print lots of debugging statements related to the KF fit
    bool debugTracklet_{false};  //Print detailed debug information about tracklet tracking
    bool writetrace_{false};     //Print out details about parsing configuration files

    bool warnNoMem_{false};  //If true will print out warnings about missing projection memories
    bool warnNoDer_{false};  //If true will print out warnings about missing track fit derivatives

    //--- These used to create files needed by HLS code.
    bool writeMem_{false};     //If true will print out content of memories (between algo steps) to files
    bool writeTable_{false};   //If true will print out content of LUTs to files
    bool writeConfig_{false};  //If true will print out the autogenerated configuration as files
    std::string memPath_{"L1Trigger/TrackFindingTracklet/data/MemPrints/"};  //path for writing memories
    std::string tablePath_{"L1Trigger/TrackFindingTracklet/data/LUTs/"};     //path for writing LUTs

    int writememsect_{3};         //writemem only for this sector (note that the files will have _4 extension);
                                  //negative values will cause all sectors to be written
    bool splitmembysect_{false};  //If true will write each sector to separate files when writememsect_ is negative

    bool writeoutReal_{false};

    //set to true/false to turn on/off histogram booking internal to the tracking (class "HistBase/HistImp", does nothing in central CMSSW)
    bool bookHistos_{false};

    // pt constants
    double ptcut_{1.91};  //Minimum pt cut

    // Parameters for bit sizes
    int alphashift_{12};
    int nbitsalpha_{4};      //bits used to store alpha
    int alphaBitsTable_{2};  //For number of bits in track derivative table
    int nrinvBitsTable_{3};  //number of bits for tabulating rinv dependence

    unsigned int MEBinsBits_{3};
    unsigned int MEBinsDisks_{8};      //on each side
    unsigned int maxStubsPerBin_{15};  //16 causes overflow!

    // Options for chisq fit
    bool exactderivatives_{false};
    bool exactderivativesforfloating_{true};  //only for the floating point
    bool useapprox_{true};          //use approximate postion based on integer representation for floating point
    bool usephicritapprox_{false};  //use floating point approximate version of phicrit cut if true

    // Duplicate Removal
    // "merge" (hybrid dup removal)
    // "ichi" (pairwise kill, keep track with best ichisq)
    // "nstub" (pairwise kill, keep track with more stubs)
    // "grid" (TMTT-like removal),
    // "" (no removal)
    unsigned int minIndStubs_{3};  // not used with merge removal

#ifdef USEHYBRID
    // Duplicate track removal algo. VALUE HERE OVERRIDDEN BY PYTHON CFG
    std::string removalType_{"merge"};
    // "CompareBest" (recommended) Compares only the best stub in each track for each region (best = smallest phi residual)
    // and will merge the two tracks if stubs are shared in three or more regions
    // "CompareAll" Compares all stubs in a region, looking for matches, and will merge the two tracks if stubs are shared in three or more regions
    std::string mergeComparison_{"CompareBest"};
    bool doKF_{true};
#else
    std::string removalType_{"ichi"};
    std::string mergeComparison_{""};
    bool doKF_{false};
#endif

    // VALUE OVERRIDDEN BY PYTHON CFG
    // When false, match calculator does not save multiple matches per layer per track, even when doKF=true.
    // This corresponds to what the FW currently does.
    bool doMultipleMatches_{false};

    // NEXT 2 VALUES OVERRIDDEN BY PYTHON CFG
    // if true, run a dummy fit, producing TTracks directly from output of tracklet pattern reco stage
    bool fakefit_{false};
    // if true, EDProducer fills additional bit & clock accurate TrackBuilder EDProduct
    bool storeTrackBuilderOutput_{false};

    // NEXT 3 VALUES OVERRIDDEN BY PYTHON CFG
    unsigned int nHelixPar_{4};  // 4 or 5 param helix fit
    bool extended_{false};       // turn on displaced tracking
    bool reduced_{false};        // use reduced (Summer Chain) config
    bool inventStubs_{false};    // invent seeding stub coordinates based on tracklet traj

    // Use chain with duplicated MPs for L3,L4 to reduce truncation issue
    // Balances load from projections roughly in half for each of the two MPs
    bool duplicateMPs_{true};

    // Determines which layers, disks the MatchProcessor is duplicated for
    // (note: in TCB by default always duplicated for phi B, C as truncation is significantly worse than A, D)
    // All layers, disks disabled by default, also is overwritten by above duplicateMPs bool

    // EqualProjBalancing is for layers for which the projections to each duplicated MP are split in half sequentially
    std::array<bool, N_LAYER + N_DISK> layersDisksDuplicatedEqualProjBalance_{
        {false, false, true, true, true, true, false, false, true, true, false}};

    // Weighted proj balancing is for specifically L4, L5 where the split of the projections is weighted to account for
    // Higher occupancy in the L1L2 seed to minimize truncation
    std::array<bool, N_LAYER + N_DISK> layersDisksDuplicatedWeightedProjBalance_{
        {false, false, true, true, true, true, false, false, true, true, false}};

    // Example use where for L3, L4, L5, D2, D3, the layers/disks where truncation is worst
    //std::array<bool, N_LAYER + N_DISK> layersDisksDuplicatedEqualProjBalance_{{0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0}};
    //std::array<bool, N_LAYER + N_DISK> layersDisksDuplicatedWeightedProjBalance_{{0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0}};

    std::string skimfile_{""};  //if not empty events will be written out in ascii format to this file

    double bfield_{3.8112};  //B-field in T
    double c_{0.299792458};  //speed of light m/ns

    unsigned int nStrips_PS_{960};
    unsigned int nStrips_2S_{1016};

    double stripPitch_PS_{0.01};
    double stripPitch_2S_{0.009};

    double stripLength_PS_{0.1467};
    double stripLength_2S_{5.0250};

    //Following values are used for duplicate removal
    //Only one bin currently used.
    std::vector<double> rinvBins_{-999.9, 999.9};
    std::vector<double> phiBins_{-999.9, 999.9};
    //Overlap size for the overlap rinv bins in DR
    double rinvOverlapSize_{0.0};
    //Overlap size for the overlap phi bins in DR
    double phiOverlapSize_{0.0};
    //The maximum number of tracks that are compared to all the other tracks per rinv bin
    //VALUE AUTOMATICALLY SET TO INFINITY FOR EXTENDED TRACKING
    int numTracksComparedPerBin_{32};

    double sensorSpacing_2S_{0.18};
  };

  constexpr unsigned int N_TILTED_RINGS = 12;  // # of tilted rings per half-layer in TBPS layers
  constexpr std::array<unsigned int, N_PSLAYER> N_MOD_PLANK = {{7, 11, 15}};  // # of flat barrel modules/plank in TBPS

  constexpr unsigned int N_TRKLSEED = 7;  // # of tracklet seeds
  constexpr unsigned int N_PROJ = 4;      // # of projections (beyond stubs from tracklet seed)

  // chi2 fitting
  constexpr unsigned int N_FITPARAM = 4;  // # of fit parameters for chi2 fit
  constexpr unsigned int N_FITSTUB = 6;   // max # of number of stubs used

  constexpr unsigned int N_TRACKDER_PTBIN = 4;
  constexpr unsigned int N_TRACKDER_INDEX = 1000;

}  // namespace trklet

#endif
