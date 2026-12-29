#include "L1Trigger/TrackFindingTracklet/interface/TrackletProcessorDisplaced.h"
#include "L1Trigger/TrackFindingTracklet/interface/Settings.h"
#include "L1Trigger/TrackFindingTracklet/interface/Globals.h"
#include "L1Trigger/TrackFindingTracklet/interface/AllStubsMemory.h"
#include "L1Trigger/TrackFindingTracklet/interface/AllInnerStubsMemory.h"
#include "L1Trigger/TrackFindingTracklet/interface/Tracklet.h"
#include "L1Trigger/TrackFindingTracklet/interface/Util.h"

#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "DataFormats/Math/interface/deltaPhi.h"

#include <utility>
#include <tuple>
#include <cmath>
#include <algorithm>

using namespace std;
using namespace trklet;

// TrackletProcessorDisplaced
//
// This module takes in collections of stubs within a phi region and a
// displaced seed name and tries to create that displaced seed out of the stubs
//
// Update: Claire Savard, Nov. 2024

TrackletProcessorDisplaced::TrackletProcessorDisplaced(string name, Settings const& settings, Globals* globals)
    : TrackletCalculatorDisplaced(name, settings, globals),
      trpbuffer_(CircularBuffer<TrpEData>(3), 0, 0, 0, 0),
      innerTable_(settings),
      innerThirdTable_(settings),
      innerFromPairTable_(settings),
      useOuterRegiontable_(settings),
      useInnerRegiontable_(settings),
      pttablemiddle_(settings),
      pttableouter_(settings),
      pttablemiddlein_(settings),
      pttableinner_(settings),
      pttablemiddle_region_out_(settings),
      pttablemiddle_region_in_(settings),
      pairphiwindow_(settings) {
  innerallstubs_.clear();
  middleallstubs_.clear();
  outerallstubs_.clear();
  innervmstubs_.clear();
  outervmstubs_.clear();
  innervmrow_.clear();
  outervmrow_.clear();

  // set layer/disk types based on input seed name
  initLayerDisksandISeedDisp(layerdisk1_, layerdisk2_, layerdisk3_, iSeed_);

  // rmin and rmax correspond to the radius of the two layers/disks of the seed
  // based on that, find the maximum deltaPhi (assuming max d0 of XX) expected for stubs in the seed.
  // For layers the r range is a single value (rmean); for disks it is a range.
  const double rinv = settings_.rinvmaxDisplaced();  // assuming charge = 1
  double rmid_min = -1.0, rmid_max = -1.0;           // middle (layerdisk1_)
  double rout_min = -1.0, rout_max = -1.0;           // outer  (layerdisk2_)
  double rin_min = -1.0, rin_max = -1.0;             // inner  (layerdisk3_)

  if (iSeed_ == Seed::L3L4L2 || iSeed_ == Seed::L5L6L4) {
    rmid_min = rmid_max = settings_.rmean(layerdisk1_);
    rout_min = rout_max = settings_.rmean(layerdisk2_);
    rin_min = rin_max = settings_.rmean(layerdisk3_);
  } else if (iSeed_ == Seed::L2L3D1) {
    rmid_min = rmid_max = settings_.rmean(layerdisk1_);  // L2
    rout_min = rout_max = settings_.rmean(layerdisk2_);  // L3
    // D1: same r range as the VM binning used for L2L3D1 in TrackletLUT::getVMRLookup
    //     constexpr double rminspec = settings_.rmindiskl2overlapvm();  // keep in sync with rminspec in TrackletLUT
    rin_min = settings_.rmindiskl2overlapvm();  // keep in sync with rminspec in TrackletLUT
    rin_max = settings_.rmaxdisk();
  } else if (iSeed_ == Seed::D1D2L2) {
    // D1: use the full disk r range (incl. 2S) for the phi window, so the window is safe also for 2S stubs
    rmid_min = settings_.rmindiskvm();
    rmid_max = settings_.rmaxdisk();
    // D2: pointing to the origin r_D2 = r_D1 * zD2 / zD1 (d0 effects are in the d0 scan of compute_dphimax)
    const double zratio = settings_.zmean(layerdisk2_ - N_LAYER) / settings_.zmean(layerdisk1_ - N_LAYER);
    rout_min = rmid_min * zratio;
    rout_max = std::min(rmid_max * zratio, settings_.rmaxdisk());
    rin_min = rin_max = settings_.rmean(layerdisk3_);  // L2
  } else {
    throw cms::Exception("BadConfig") << __FILE__ << " " << __LINE__ << " unknown displaced seed " << iSeed_;
  }

  // dphimax (in radians) is the max delta phi between the two stubs of the pair to form that seed in order to satisfy the min pt cut (maxrinv)
  // in order to satisfy the min pt cut (maxrinv), scanning d0 and the r ranges of the two stubs
  std::vector<float> d0_vals = linspace(-settings_.d0maxDisplaced(), settings_.d0maxDisplaced(), 101);
  double ndphimax_out = compute_dphimax(d0_vals, rinv, rmid_min, rmid_max, rout_min, rout_max);
  double ndphimax_in = compute_dphimax(d0_vals, rinv, rin_min, rin_max, rmid_min, rmid_max);

  // number of fine phi bins in sector for the outer/inner layer
  nbitsfinephiouterdiff_ = compute_nfinephibins(layerdisk2_, iSeed_, ndphimax_out);
  nbitsfinephiinnerdiff_ = compute_nfinephibins(layerdisk3_, iSeed_, ndphimax_in);

  nbitsfinephi_ = settings_.nbitsallstubs(layerdisk2_) + settings_.nbitsvmte(1, iSeed_) + settings_.nfinephi(1, iSeed_);

  // get projection tables
  unsigned int region = name.back() - 'A';
  innerTable_.initVMRTable(
      layerdisk1_, TrackletLUT::VMRTableType::inner, region, false, true);  //projection to next layer/disk
  innerThirdTable_.initVMRTable(
      layerdisk1_, TrackletLUT::VMRTableType::innerthird, region, false, true);  //projection to third layer/disk
  innerFromPairTable_.initVMRTableTripletCoarse(layerdisk1_,
                                                layerdisk2_,
                                                TrackletLUT::VMRTableType::innerfrompair,
                                                region,
                                                false);  //projection to outer layer/disk from inner pair
  if (iSeed_ == Seed::L3L4L2 || iSeed_ == Seed::L5L6L4)
    pairphiwindow_.initPairPhiBendWindow(iSeed_,
                                         layerdisk1_,
                                         layerdisk2_,
                                         layerdisk3_,
                                         nbitsfinephiouterdiff_,
                                         nbitsfinephiinnerdiff_,
                                         region,
                                         settings_.d0maxDisplaced(),
                                         1,
                                         1.);
  nbitszfinebintable_ = settings_.vmrlutzbits(layerdisk1_);
  nbitsrfinebintable_ = settings_.vmrlutrbits(layerdisk1_);

  // set TC index
  iTC_ = region;
  TCIndex_ = (iSeed_ << settings.nbitsseed()) + iTC_;

  maxStep_ = settings_.maxStep("TPD");
}

void TrackletProcessorDisplaced::addOutputProjection(TrackletProjectionsMemory*& outputProj, MemoryBase* memory) {
  outputProj = dynamic_cast<TrackletProjectionsMemory*>(memory);
  assert(outputProj != nullptr);
}

void TrackletProcessorDisplaced::addOutput(MemoryBase* memory, string output) {
  if (settings_.writetrace()) {
    edm::LogVerbatim("Tracklet") << "In " << name_ << " adding output to " << memory->getName() << " to output "
                                 << output;
  }

  if (output == "trackpar") {
    auto* tmp = dynamic_cast<TrackletParametersMemory*>(memory);
    assert(tmp != nullptr);
    trackletpars_ = tmp;
    return;
  }

  if (output.substr(0, 7) == "projout") {
    //output is on the form 'projoutL2PHIC' or 'projoutD3PHIB'
    auto* tmp = dynamic_cast<TrackletProjectionsMemory*>(memory);
    assert(tmp != nullptr);

    constexpr unsigned layerdiskPosInprojout = 8;
    constexpr unsigned phiPosInprojout = 12;

    unsigned int layerdisk = output[layerdiskPosInprojout] - '1';  //layer or disk counting from 0
    unsigned int phiregion = output[phiPosInprojout] - 'A';        //phiregion counting from 0

    if (output[7] == 'L') {
      assert(layerdisk < N_LAYER);
      assert(phiregion < trackletprojlayers_[layerdisk].size());
      //check that phiregion not already initialized
      assert(trackletprojlayers_[layerdisk][phiregion] == nullptr);
      trackletprojlayers_[layerdisk][phiregion] = tmp;
      return;
    }

    if (output[7] == 'D') {
      assert(layerdisk < N_DISK);
      assert(phiregion < trackletprojdisks_[layerdisk].size());
      //check that phiregion not already initialized
      assert(trackletprojdisks_[layerdisk][phiregion] == nullptr);
      trackletprojdisks_[layerdisk][phiregion] = tmp;
      return;
    }
  }

  throw cms::Exception("BadConfig") << __FILE__ << " " << __LINE__ << " Could not find output : " << output;
}

void TrackletProcessorDisplaced::addInput(MemoryBase* memory, string input) {
  if (settings_.writetrace()) {
    edm::LogVerbatim("Tracklet") << "In " << name_ << " adding input from " << memory->getName() << " to input "
                                 << input;
  }

  if (input == "thirdallstubin") {
    auto* tmp = dynamic_cast<AllStubsMemory*>(memory);
    assert(tmp != nullptr);
    innerallstubs_.push_back(tmp);
    return;
  }
  if (input == "firstallstubin") {
    auto* tmp = dynamic_cast<AllStubsMemory*>(memory);
    assert(tmp != nullptr);
    middleallstubs_.push_back(tmp);

    iAllStub_ = tmp->getName()[8] - 'A';
    unsigned int iTP = iAllStub_;

    pttablemiddle_region_out_.initTPlut(true, iSeed_, layerdisk1_, layerdisk2_, nbitsfinephiouterdiff_, iTP, false);
    useOuterRegiontable_.initTPregionlut(iSeed_,
                                         layerdisk1_,
                                         layerdisk2_,
                                         iAllStub_,
                                         nbitsfinephiouterdiff_,
                                         nbitsfinephi_,
                                         pttablemiddle_region_out_,
                                         iTP);
    // iTP is only used in the name of the LUT table, if written out
    // iAllStub is used to define the outerfinephi
    pttablemiddle_region_in_.initTPlut(true, iSeed_, layerdisk1_, layerdisk3_, nbitsfinephiinnerdiff_, iTP, true);
    useInnerRegiontable_.initTPregionlut(iSeed_,
                                         layerdisk1_,
                                         layerdisk3_,
                                         iAllStub_,
                                         nbitsfinephiinnerdiff_,
                                         nbitsfinephi_,
                                         pttablemiddle_region_in_,
                                         iTP);
    return;
  }
  if (input == "secondallstubin") {
    auto* tmp = dynamic_cast<AllStubsMemory*>(memory);
    assert(tmp != nullptr);
    outerallstubs_.push_back(tmp);
    return;
  }

  if (input == "thirdvmstubin") {
    auto* tmp = dynamic_cast<VMStubsTEMemory*>(memory);
    assert(tmp != nullptr);
    innervmstubs_.push_back(tmp);
    innervmrow_.push_back(vmteRow(tmp, layerdisk3_));  // Settings row used by VMRouterCM to bin this memory

    unsigned int iTP = getName()[7] - 'A';
    pttablemiddlein_.initTPlut(true, iSeed_, layerdisk1_, layerdisk3_, nbitsfinephiinnerdiff_, iTP, true);
    pttableinner_.initTPlut(false, iSeed_, layerdisk1_, layerdisk3_, nbitsfinephiinnerdiff_, iTP, true);
    return;
  }
  if (input == "secondvmstubin") {
    auto* tmp = dynamic_cast<VMStubsTEMemory*>(memory);
    assert(tmp != nullptr);
    outervmstubs_.push_back(tmp);
    outervmrow_.push_back(vmteRow(tmp, layerdisk2_));  // Settings row used by VMRouterCM to bin this memory

    unsigned int iTP = getName()[7] - 'A';
    pttablemiddle_.initTPlut(true, iSeed_, layerdisk1_, layerdisk2_, nbitsfinephiouterdiff_, iTP, false);
    pttableouter_.initTPlut(false, iSeed_, layerdisk1_, layerdisk2_, nbitsfinephiouterdiff_, iTP, false);
    return;
  }

  throw cms::Exception("BadConfig") << __FILE__ << " " << __LINE__ << " Could not find input : " << input;
}

void TrackletProcessorDisplaced::execute(unsigned int iSector, double phimin, double phimax) {
  phimin_ = phimin;
  phimax_ = phimax;
  iSector_ = iSector;

  unsigned int countall = 0;
  unsigned int countsel = 0;
  int donecount = 0;

  // set the triplet engine units and buffer
  TripletEngineUnit trpunit(&settings_,
                            layerdisk1_,
                            layerdisk2_,
                            layerdisk3_,
                            iSeed_,
                            iAllStub_,
                            nbitsfinephi_,
                            nbitsfinephiouterdiff_,
                            nbitsfinephiinnerdiff_,
                            &pttablemiddle_,
                            &pttableouter_,
                            &pttablemiddlein_,
                            &pttableinner_,
                            &pairphiwindow_,
                            innervmstubs_,
                            outervmstubs_,
                            innervmrow_);
  trpunits_.resize(settings_.trpunits(iSeed_), trpunit);
  trpbuffer_ = tuple<CircularBuffer<TrpEData>, unsigned int, unsigned int, unsigned int, unsigned int>(
      CircularBuffer<TrpEData>(3), 0, 0, 0, middleallstubs_.size());

  // reset the trpunits
  for (auto& trpunit : trpunits_) {
    trpunit.reset();
  }

  // reset the tebuffer
  std::get<0>(trpbuffer_).reset();
  std::get<1>(trpbuffer_) = 0;
  std::get<2>(trpbuffer_) = std::get<3>(trpbuffer_);

  TrpEData trpdata;
  TrpEData trpdata__;
  TrpEData trpdata___;
  bool goodtrpdata = false;
  bool goodtrpdata__ = false;
  bool goodtrpdata___ = false;

  bool trpbuffernearfull;

  for (unsigned int istep = 0; istep < maxStep_; istep++) {
    CircularBuffer<TrpEData>& trpdatabuffer = std::get<0>(trpbuffer_);
    trpbuffernearfull = trpdatabuffer.nearfull();

    //
    // First block here checks if there is a trpunit with data that should be used
    // to calculate the tracklet parameters
    //

    // set pointer to the last filled trpunit
    TripletEngineUnit* trpunitptr = nullptr;
    for (auto& trpunit : trpunits_) {
      trpunit.setNearFull();
      if (!trpunit.empty()) {
        trpunitptr = &trpunit;
      }
    }

    if (trpunitptr != nullptr) {
      auto stubtriplet = trpunitptr->read();

      countall++;

      const Stub* innerFPGAStub = std::get<0>(stubtriplet);
      const Stub* middleFPGAStub = std::get<1>(stubtriplet);
      const Stub* outerFPGAStub = std::get<2>(stubtriplet);

      const L1TStub* innerStub = innerFPGAStub->l1tstub();
      const L1TStub* middleStub = middleFPGAStub->l1tstub();
      const L1TStub* outerStub = outerFPGAStub->l1tstub();

      if (settings_.debugTracklet()) {
        edm::LogVerbatim("Tracklet") << "TrackletProcessorDisplaced execute " << getName() << "[" << iSector_ << "]";
      }

      // check if the seed made from the 3 stubs is valid
      bool accept = false;
      if (iSeed_ == Seed::L3L4L2 || iSeed_ == Seed::L5L6L4)
        accept = LLLSeeding(innerFPGAStub, innerStub, middleFPGAStub, middleStub, outerFPGAStub, outerStub);
      else if (iSeed_ == Seed::L2L3D1)
        accept = LLDSeeding(innerFPGAStub, innerStub, middleFPGAStub, middleStub, outerFPGAStub, outerStub);
      else if (iSeed_ == Seed::D1D2L2)
        accept = DDLSeeding(innerFPGAStub, innerStub, middleFPGAStub, middleStub, outerFPGAStub, outerStub);

      if (accept) {
        countsel++;
      }

      if (trackletpars_->nTracklets() >= settings_.ntrackletmax()) {
        edm::LogVerbatim("Tracklet") << "Will break on number of tracklets in " << getName();
        assert(0);
        break;
      }

      if (settings_.debugTracklet()) {
        edm::LogVerbatim("Tracklet") << "TrackletProcessor execute done";
      }
    }

    //
    // The second block fills the trpunit if data in buffer and process TripletEngineUnit step.
    // Each TEU step() pushes the last candidate triplet into the output buffer and tests one (outer, inner) stub pair for the current middle stub.
    // The outer stub is checked first, then the inner stub against its own cuts and the outer stub's r/z/phi/bend windows (to be extended to all seeds).
    //

    bool notemptytrpbuffer = !trpdatabuffer.empty();
    int count_trpunits = 0;
    for (auto& trpunit : trpunits_) {
      if (trpunit.idle() && notemptytrpbuffer) {  // only fill one idle unit every step
        trpunit.init(std::get<0>(trpbuffer_).read());
        notemptytrpbuffer = false;  //prevent initializing another triplet engine unit
      }
      trpunit.step();
      count_trpunits++;
    }

    //
    // The third block here checks if we have input stubs to process
    // On each clock it reads one middle stub and builds the TrpEData package that a TripletEngineUnit then loops over in Block 2.
    //

    // the TrpEData package made two clocks ago (trpdata___) is pushed into trpdatabuffer
    if (goodtrpdata___)
      trpdatabuffer.store(trpdata___);
    goodtrpdata = false;

    // if the buffer isn't nearly full, the next middle stub is read from middleallstubs_[midmem] from the position kept in trpbuffer_
    unsigned int& istub = std::get<1>(trpbuffer_);
    unsigned int& midmem = std::get<2>(trpbuffer_);
    unsigned int midmemend = std::get<4>(trpbuffer_);

    if ((!trpbuffernearfull) && midmem < midmemend && istub < middleallstubs_[midmem]->nStubs()) {
      const Stub* stub = middleallstubs_[midmem]->getStub(istub);

      if (settings_.debugTracklet()) {
        edm::LogVerbatim("Tracklet") << "In " << getName() << " have middle stub";
      }

      bool negdisk = (stub->disk().value() < 0);  // check if disk in negative z region

      // get r/z index of the middle stub, needed to read the r/z LUTs
      int indexz = (((1 << (stub->z().nbits() - 1)) + stub->z().value()) >> (stub->z().nbits() - nbitszfinebintable_));
      int indexr = -1;
      if (layerdisk1_ >= LayerDisk::D1) {  // if projecting from a disk
        if (negdisk)
          indexz = (1 << nbitszfinebintable_) - indexz;
        indexr = stub->rvalue();
        if (stub->isPSmodule()) {
          indexr = stub->rvalue() >> (stub->r().nbits() + 1 - nbitsrfinebintable_);
        }
      } else {  // else if from a layer
        indexr = (((1 << (stub->r().nbits() - 1)) + stub->rvalue()) >> (stub->r().nbits() - nbitsrfinebintable_));
      }

      // retrieve the LUTs for r/z projections from the middle stub
      // Each LUT provides a window through these values:
      // start: the first coarse r/z bin
      // next: 0 or 1, whether the window spills into the next coarse bin
      // rzbinfirst and rzdiffmax: where the window starts and how wide it is in fine bins
      int lutval = -1;
      const auto& lutshift = innerTable_.nbits();
      // LUT for the r/z window on the outer layer
      lutval = innerTable_.lookup((indexz << nbitsrfinebintable_) + indexr);
      // LUT for the r/z window on the inner layer
      int lutval2 = innerThirdTable_.lookup((indexz << nbitsrfinebintable_) + indexr);
      // the two LUTs are combined into one word
      if (lutval != -1 && lutval2 != -1)
        lutval += (lutval2 << lutshift);
      else  // skip this middle stub if any of the two luts is returning -1
        lutval = -1;

      if (lutval != -1) {
        unsigned int lutwidth = settings_.lutwidthtabextended(0, iSeed_);
        FPGAWord lookupbits(lutval, lutwidth, true, __LINE__, __FILE__);

        // get r/z bins for projection into outer layer/disk
        int nbitsrzbin_out = N_RZBITS;  //number of bits for the r/z bins
        if (iSeed_ == Seed::D1D2L2)
          nbitsrzbin_out--;
        int rzbinfirst_out = lookupbits.bits(0, NFINERZBITS);              // first fine rz-bin projection
        int next_out = lookupbits.bits(NFINERZBITS, 1);                    // should look at the next coarse rz-bin
        int start_out = lookupbits.bits(NFINERZBITS + 1, nbitsrzbin_out);  // first coarse rz-bin projection
        int rzdiffmax_out =
            lookupbits.bits(NFINERZBITS + 1 + nbitsrzbin_out, NFINERZBITS);  // window width in number of fine rz-bins
        if (iSeed_ == Seed::D1D2L2 && negdisk)  // convention to propagate to an outer disk when in the negative region
          start_out += (1 << nbitsrzbin_out);
        int last_out = start_out + next_out;  // last rz bin projection

        // get r/z bins for projection into third (inner) layer/disk
        int nbitsrzbin_in = N_RZBITS;
        int rzbinfirst_in = lookupbits.bits(lutshift, NFINERZBITS);  // first fine rz-bin projection
        int next_in = lookupbits.bits(lutshift + NFINERZBITS, 1);    // should look at the next coarse rz-bin
        int start_in = lookupbits.bits(lutshift + NFINERZBITS + 1, nbitsrzbin_in);  // first coarse rz-bin projection
        int rzdiffmax_in = lookupbits.bits(lutshift + NFINERZBITS + 1 + nbitsrzbin_in,
                                           NFINERZBITS);  // window width in number of fine rz-bins
        // LUT doesn't know about z sign, so, we should mirror the inner layer (L2) bins
        if (iSeed_ == Seed::D1D2L2 && negdisk)
          mirrorRZWindowNegZ(settings_.NLONGVMBINS(), start_in, next_in, rzbinfirst_in, rzdiffmax_in);
        int last_in = start_in + next_in;  // last large rz-bin projection

        // find the phi region where outer / inner stubs are expected, based on middle stub phi
        // and on the LUTs
        FPGAWord phicorr = stub->phicorr();
        int middlefinephi = phicorr.bits(phicorr.nbits() - nbitsfinephi_, nbitsfinephi_);
        FPGAWord middlebend = stub->bend();

        // retrieve the middle stub index in the LUTs for the phi region and pt consistency
        // nbits of the bend depend on the stub being PS (3b) or 2S (4b)
        // seeds L3L4L2 and L2L3D1 have a middle stub on PS layers
        // seed L5L6L4 has middle stub on 2S layer
        // seed D1D2L2 does not have an equivalent LUT implemented yet, as its middle stub couls
        // in principle be PS or 2S -> case is not yet covered here
        unsigned int nbendbitsmiddle = 3;
        if (iSeed_ == Seed::L5L6L4) {
          nbendbitsmiddle = 4;
        }
        unsigned int useregindex = (middlefinephi << nbendbitsmiddle) + middlebend.value();

        int usereg_out = -1;
        int usereg_in = -1;
        if (iSeed_ == Seed::L3L4L2 || iSeed_ == Seed::L5L6L4 || iSeed_ == Seed::L2L3D1)
          usereg_out = useOuterRegiontable_.lookup(useregindex);
        if (iSeed_ == Seed::L3L4L2 || iSeed_ == Seed::L5L6L4)
          usereg_in = useInnerRegiontable_.lookup(useregindex);
        else if (iSeed_ == Seed::L2L3D1) {  // new
          // D1 projection: the inner region table has 3 r bits (8 bins over [40, rmaxdisk], same binning as the VM router).
          // similar to what is done in the prompt, only consider the first r bin
          constexpr unsigned int nrbits = 3;
          const int ir = ((start_in & ((1 << (nrbits - 1)) - 1)) << 1) + (rzbinfirst_in >> (NFINERZBITS - 1));
          usereg_in = useInnerRegiontable_.lookup((useregindex << nrbits) + ir);
        }

        // fill trpdata with projection info of middle stub
        trpdata.stub_ = stub;
        trpdata.rzbinfirst_out_ = rzbinfirst_out;
        trpdata.rzdiffmax_out_ = rzdiffmax_out;
        trpdata.rzbinfirst_in_ = rzbinfirst_in;
        trpdata.rzdiffmax_in_ = rzdiffmax_in;
        trpdata.start_out_ = start_out;
        trpdata.start_in_ = start_in;
        trpdata.middlefinephi_ = middlefinephi;
        trpdata.middlebend_ = middlebend;

        // fill projection bins info for single engine unit
        trpdata.projbin_out_.clear();
        trpdata.projbin_in_.clear();
        trpdata.bad_inner_stub_.clear();

        trpdata.rzbinfirst_in_pair_.clear();
        trpdata.rzstart_in_pair_.clear();
        trpdata.rzdiffmax_in_pair_.clear();
        trpdata.rznext_in_pair_.clear();

        // For each fine outer r/z bin in the outer window, innerFromPairTable_ gives an inner r/z window,
        // conditioned on the (middle, outer) pair. Same info as in the previous r/z LUTs.
        // A width saturated at 7 is opened to the end of the last coarse bin, then mirrored for negative z.
        // If the LUT has nothing, the window is left fully open.
        // Results go into the rz*_in_pair_ vectors, which the TEU indexes with rel_pos.
        int lutval_pair = -1;
        unsigned int nbitsrzbin_out_pairlut = N_RZBITS;
        if (iSeed_ == Seed::D1D2L2)
          nbitsrzbin_out_pairlut--;  // must match initVMRTableTriplet's isD1D2L2 adjustment
        unsigned int shift_outercoarse = nbitsrzbin_out_pairlut + NFINERZBITS;

        const int nouterslots_pairlut = (1 << shift_outercoarse);
        const int negoffset_out = (iSeed_ == Seed::D1D2L2 && negdisk) ? ((1 << nbitsrzbin_out) << NFINERZBITS) : 0;

        // here loop from (start + first) to (start + maxdiff).
        for (int irz_out = start_out * (1 << NFINERZBITS) + rzbinfirst_out;
             irz_out <= start_out * (1 << NFINERZBITS) + rzbinfirst_out + rzdiffmax_out;
             irz_out++) {
          const int irz_out_lut = irz_out - negoffset_out;
          lutval_pair = -1;
          if (irz_out_lut >= 0 && irz_out_lut < nouterslots_pairlut)  // never read into the next middle cell
            lutval_pair = innerFromPairTable_.lookup((indexz << (nbitsrfinebintable_ + shift_outercoarse)) +
                                                     (indexr << shift_outercoarse) + irz_out_lut);
          if (lutval_pair != -1) {
            FPGAWord lookupbits_pair(lutval_pair, lutwidth, true, __LINE__, __FILE__);
            int rzbinfirst_in_pair = lookupbits_pair.bits(0, NFINERZBITS);
            int next_in_pair = lookupbits_pair.bits(NFINERZBITS, 1);
            int start_in_pair = lookupbits_pair.bits(NFINERZBITS + 1, nbitsrzbin_in);  // first rz bin projection
            int rzdiffmax_in_pair = lookupbits_pair.bits(NFINERZBITS + 1 + nbitsrzbin_in, NFINERZBITS);

            // the LUT caps the fine width at 7: when saturated, the true window may extend further,
            // so open it up to the end of the last coarse bin (must be done before mirroring)
            if (rzdiffmax_in_pair >= (1 << NFINERZBITS) - 1)
              rzdiffmax_in_pair = ((next_in_pair + 1) << NFINERZBITS) - 1 - rzbinfirst_in_pair;

            if (iSeed_ == Seed::D1D2L2 && negdisk)
              mirrorRZWindowNegZ(
                  settings_.NLONGVMBINS(), start_in_pair, next_in_pair, rzbinfirst_in_pair, rzdiffmax_in_pair);

            trpdata.rzstart_in_pair_.push_back(start_in_pair);
            trpdata.rznext_in_pair_.push_back(next_in_pair);
            trpdata.rzbinfirst_in_pair_.push_back(rzbinfirst_in_pair);
            trpdata.rzdiffmax_in_pair_.push_back(rzdiffmax_in_pair);

          } else {
            // no window from the pair LUT: leave the inner side unconstrained
            // (coarse bins [0, NLONGVMBINS-1], fine bins [0, NLONGVMBINS*8-1])
            trpdata.rzstart_in_pair_.push_back(0);
            trpdata.rzbinfirst_in_pair_.push_back(0);
            trpdata.rzdiffmax_in_pair_.push_back((settings_.NLONGVMBINS() << NFINERZBITS) - 1);
            trpdata.rznext_in_pair_.push_back(settings_.NLONGVMBINS() - 1);
          }
        }

        // now finally loop on the VM memories for the outer stubs within the allowed (start,last) range
        // For every coarse bin in the outer window and every outer VM memory:
        //  - label "out_phi_region" based on its phi region, and compute the distance wrt the AllStubMem of the middle stub.
        //  - memory is dropped if usereg_out excludes that region
        for (int ibin_out = start_out; ibin_out <= last_out; ibin_out++) {
          for (unsigned int outmem = 0; outmem < outervmstubs_.size(); outmem++) {
            const unsigned int nbitsvm_out = settings_.nbitsvmte(outervmrow_[outmem], iSeed_);
            const unsigned int nvm_out = 1u << nbitsvm_out;
            const int ivm = static_cast<int>(outervmstubs_[outmem]->phibin()) - 1;  // global VM bin in sector
            const int diff_reg = (ivm >> nbitsvm_out) - static_cast<int>(iAllStub_);
            unsigned int out_phi_region = ivm & (nvm_out - 1);
            if (diff_reg == 1)
              out_phi_region += nvm_out;
            else if (diff_reg == -1)
              out_phi_region += 2 * nvm_out;
            if (iSeed_ == Seed::L3L4L2 || iSeed_ == Seed::L5L6L4 || iSeed_ == Seed::L2L3D1) {
              if (std::abs(diff_reg) < 2 && usereg_out != -1 && !(usereg_out & (1 << out_phi_region))) {
                continue;
              }
            }

            // check: if the memory is not empty, emplace it into the trpdata vector for this middle stub
            unsigned int nstubs_out = outervmstubs_[outmem]->nVMStubsBinned(ibin_out);
            if (nstubs_out > 0)
              trpdata.projbin_out_.emplace_back(
                  tuple<int, int, int, int>(ibin_out - start_out, outmem, nstubs_out, out_phi_region));
          }
        }

        unsigned int max_nstubs = 0;
        unsigned int max_nbins = 0;
        // now loop on the VM memories for the inner stubs within the allowed (start,last) range
        // with the ame procedure as for the outer stub memories.
        // In this case also save the max nstubs and nbins per mem, needed in the TEU to set the shape of the vector
        // flagging inner stubs as bad if not passing cuts
        for (int ibin_in = start_in; ibin_in <= last_in; ibin_in++) {
          for (unsigned int inmem = 0; inmem < innervmstubs_.size(); inmem++) {
            // for each memory, check if its phi region is compatible
            const unsigned int nbitsvm_in = settings_.nbitsvmte(innervmrow_[inmem], iSeed_);
            const unsigned int nvm_in = 1u << nbitsvm_in;
            const int ivm = static_cast<int>(innervmstubs_[inmem]->phibin()) - 1;  // global VM bin in sector
            const int diff_reg = (ivm >> nbitsvm_in) - static_cast<int>(iAllStub_);
            unsigned int in_phi_region = ivm & (nvm_in - 1);
            if (diff_reg == 1)
              in_phi_region += nvm_in;
            else if (diff_reg == -1)
              in_phi_region += 2 * nvm_in;
            if (iSeed_ == Seed::L3L4L2 || iSeed_ == Seed::L5L6L4 || iSeed_ == Seed::L2L3D1) {
              if (std::abs(diff_reg) < 2) {
                if (usereg_in != -1 && !(usereg_in & (1 << in_phi_region))) {
                  continue;
                }
              }
            }
            unsigned int nstubs_in = innervmstubs_[inmem]->nVMStubsBinned(ibin_in);
            if (nstubs_in > 0) {
              trpdata.projbin_in_.emplace_back(
                  tuple<int, int, int, int>(ibin_in - start_in, inmem, nstubs_in, in_phi_region));
              if (nstubs_in > max_nstubs)
                max_nstubs = nstubs_in;
              if (innervmstubs_[inmem]->nBin() > max_nbins)
                max_nbins = innervmstubs_[inmem]->nBin();
            }
          }
        }

        size_t total_inn_stubs = innervmstubs_.size() * max_nbins * max_nstubs;
        trpdata.bad_inner_stub_.assign(total_inn_stubs, false);
        trpdata.max_nbins_ = max_nbins;
        trpdata.max_nstubs_ = max_nstubs;

        if (!trpdata.projbin_in_.empty() && !trpdata.projbin_out_.empty()) {
          goodtrpdata = true;
        }
      }

      istub++;
      if (istub >= middleallstubs_[midmem]->nStubs()) {
        istub = 0;
        midmem++;
      }

    } else if ((!trpbuffernearfull) && midmem < midmemend && istub == 0)
      midmem++;

    goodtrpdata___ = goodtrpdata__;
    goodtrpdata__ = goodtrpdata;

    trpdata___ = trpdata__;
    trpdata__ = trpdata;

    //
    // stop looping over istep if done
    //

    bool done = true;

    if (midmem < midmemend || (!trpdatabuffer.empty())) {
      done = false;
    }

    for (auto& trpunit : trpunits_) {
      if (!(trpunit.idle() && trpunit.empty()))
        done = false;
    }

    if (done) {
      donecount++;
    }

    //FIXME This should be done cleaner... Not too hard, but need to check fully the TEBuffer and TEUnit buffer.
    if (donecount > 4) {
      break;
    }
  }

  if (settings_.writeMonitorData("TPD")) {
    globals_->ofstream("trackletprocessordisplaced.txt")
        << getName() << " " << countall << " " << countsel << std::endl;
  }
}

// find the correct row of the vmte mems
// in settings, row (0 = inner, 1 = outer, 2 = third) that VMRouterCM used to bin a TE VM memory.
// Same decision as in VMRouterCM::addOutput, based on the letter at position 11 of the memory name
// (e.g. VMSTE_L2PHIA1n1, VMSTE_L3PHIa1n1, VMSTE_D1PHIx1n1):
// with the current wiring, row 1 for all outer memories and for the L3L4L2/L5L6L4 third layers,
// row 2 for the L2L3D1 (D1: x,y,z,w) and D1D2L2 (L2: x,y,z,w) third layers.
unsigned int TrackletProcessorDisplaced::vmteRow(const VMStubsTEMemory* mem, unsigned int layerdisk) {
  const char t = mem->getName()[11];
  if (t > 'o' && t <= 'z')
    return 2;
  if (t < 'I')
    return (layerdisk == LayerDisk::L1 || layerdisk == LayerDisk::L3 || layerdisk == LayerDisk::L5 ||
            layerdisk == LayerDisk::D1 || layerdisk == LayerDisk::D3)
               ? 0
               : 1;
  if (t < 'M')
    return (layerdisk == LayerDisk::L2) ? 0 : 1;
  if (t <= 'Z')
    return (layerdisk == LayerDisk::L1 || layerdisk == LayerDisk::L2) ? 0 : 1;
  if (t >= 'a' && t < 'o')
    return (layerdisk == LayerDisk::L2) ? 0 : 1;
  throw cms::Exception("LogicError") << __FILE__ << " " << __LINE__ << " cannot decode seed type of " << mem->getName();
}

// max abs(dphi) between two stubs with radii in [r1min, r1max] and [r2min, r2max] (a single value for layers).
// for each (r1, r2) pair the stub at smaller r is passed first to compute_deltaPhi.
double TrackletProcessorDisplaced::compute_dphimax(
    const std::vector<float>& d0_vals, const double rinv, double r1min, double r1max, double r2min, double r2max) {
  constexpr int nrscan = 11;
  const int n1 = (r1max > r1min) ? nrscan : 1;
  const int n2 = (r2max > r2min) ? nrscan : 1;
  double dphimax = 0.0;
  for (int i1 = 0; i1 < n1; i1++) {
    const double r1 = (n1 == 1) ? r1min : r1min + (r1max - r1min) * i1 / (n1 - 1);
    for (int i2 = 0; i2 < n2; i2++) {
      const double r2 = (n2 == 1) ? r2min : r2min + (r2max - r2min) * i2 / (n2 - 1);
      if (std::abs(r1 - r2) < 1e-6)
        continue;  // no lever arm, dphi = 0
      const double r_low = std::min(r1, r2);
      const double r_high = std::max(r1, r2);
      for (double d0 : d0_vals) {
        for (double sign : {1.0, -1.0}) {
          const double dphi = compute_deltaPhi(sign * rinv, d0, r_low, r_high);
          if (std::isfinite(dphi) && std::abs(dphi) > dphimax)
            dphimax = std::abs(dphi);
        }
      }
    }
  }
  return dphimax;
}

// computes approximate value of phi at radius r for a displaced helix of signed curvature radius rho and impact parameter d0
double TrackletProcessorDisplaced::compute_phi(double r, double rho, double d0) {
  return (-r / 2. / rho + d0 / r + d0 * d0 / 2. / r / rho - 2 * d0 * r / 4. / rho / rho +
          1.0 / 6.0 * pow(-r / 2 / rho + d0 / r, 3));
}

double TrackletProcessorDisplaced::compute_deltaPhi(const double rinv, double d0, double r1, double r2) {
  if (r1 <= 0 || r2 <= 0 || r1 >= r2 || std::abs(rinv) < 1e-12)
    return std::numeric_limits<double>::quiet_NaN();

  double rho = 1.0 / rinv;
  double phi1 = compute_phi(r1, rho, d0);
  double phi2 = compute_phi(r2, rho, d0);
  double delta_phi = phi2 - phi1;
  return delta_phi;
}

// returns how many bits the finephi bin difference needs to cover a window of +/- dphimax
int TrackletProcessorDisplaced::compute_nfinephibins(int layerdisk, int iSeed_, double dphimax) {
  int nfinephibins = settings_.nallstubs(layerdisk) * settings_.nvmte(1, iSeed_) * (1 << settings_.nfinephi(1, iSeed_));
  double dfinephi = settings_.dphisectorHG() / nfinephibins;
  int nbins_out = 2.0 * (dphimax / dfinephi + 1.0);
  // find the number of bits needed to represent nbins
  int bits = log(nbins_out) / log(2.0) + 1;
  return bits;
}

// returns N evenly spaced floats from A to B (A and B included)
std::vector<float> TrackletProcessorDisplaced::linspace(float A, float B, int N) {
  std::vector<float> v(N);
  if (N == 1)
    return {A};
  float step = (B - A) / (N - 1);
  float val = A;
  std::generate(v.begin(), v.end(), [&] {
    float tmp = val;
    val += step;
    return tmp;
  });
  return v;
}

// LUT doesn't know about z sign, so, for negative z, mirrors the r/z search window (coarse start bin and fine bin first inside it)
// across the middle of the nlongvmbins long-VM bins, so the window built for positive z can be reused
// - first, mirror index of large z bin wrt center (as 0-3 bins are for negative z, 4 to 7 on the positive z)
// - then subtract next_in so that we take that into account
void TrackletProcessorDisplaced::mirrorRZWindowNegZ(int nlongvmbins, int& start, int next, int& first, int diff) {
  const int nfine = 1 << NFINERZBITS;
  int lastfine = (nlongvmbins * nfine - 1) - (start * nfine + first);  // mirror of old first fine bin
  start = nlongvmbins - 1 - start - next;
  first = lastfine - diff - start * nfine;
  if (first < 0)
    first = 0;
}
