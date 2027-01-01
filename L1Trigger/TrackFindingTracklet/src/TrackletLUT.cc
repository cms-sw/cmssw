#include "L1Trigger/TrackFindingTracklet/interface/TrackletLUT.h"
#include "L1Trigger/TrackFindingTracklet/interface/Util.h"
#include "L1Trigger/TrackFindingTracklet/interface/Settings.h"
#include "L1Trigger/TrackFindingTracklet/interface/TrackletConfigBuilder.h"
#include "L1Trigger/TrackFindingTracklet/interface/Setup.h"

#include <filesystem>

using namespace std;
using namespace trklet;

TrackletLUT::TrackletLUT(const Settings& settings)
    : settings_(settings), setup_(settings.setup()), nbits_(0), positive_(true) {}

std::vector<const trackerDTC::SensorModule*> TrackletLUT::getSensorModules(unsigned int layerdisk,
                                                                           bool isPS,
                                                                           bool isExtendedSeed,
                                                                           std::array<double, 2> tan_range,
                                                                           unsigned int nzbins,
                                                                           unsigned int zbin) {
  //Returns a vector of SensorModules using T. Schuh's Setup and SensorModule classes.
  //Can be used 3 ways:
  //Default: No specified tan_range or nzbins, returns all SensorModules in specified layerdisk (unique in |z|)
  //tan_range: Returns modules in given tan range, where the min and max tan(theta) are measured from 0 -/+ z0 to account for displaced tracks
  //zbins: Returns modules in specified z bin (2 zbins = (Flat, Tilted), 13 zbins = (Flat, TR1, ..., TR12). Only for tilted barrel

  bool use_tan_range = !(tan_range[0] == -1 and tan_range[1] == -1);
  bool use_zbins = (nzbins > 1);

  bool barrel = layerdisk < N_LAYER;

  int layerId = barrel ? layerdisk + 1 : layerdisk + N_LAYER - 1;

  std::vector<const trackerDTC::SensorModule*> sensorModules;

  double z0 = settings_.z0cut();
  if (isExtendedSeed)  // not using settings_.isExtended as we want to have different z0 cuts for prompt and displaced seeds
    z0 = settings_.disp_z0cut();

  for (auto& sm : setup_->sensorModules()) {
    if (sm.layerId() != layerId || sm.z() < 0 || sm.psModule() != isPS) {
      continue;
    }

    if (use_tan_range) {
      const double term = (sm.numColumns() / 2 - 0.5) * sm.pitchCol();
      double rmin = sm.r() - term * std::abs(sm.sinTilt());
      double rmax = sm.r() + term * std::abs(sm.sinTilt());

      double zmin = std::abs(sm.z()) - term * std::abs(sm.cosTilt());
      double zmax = std::abs(sm.z()) + term * std::abs(sm.cosTilt());

      //z0_max is swapped here so that the comparison down 3 lines is from same origin (+/- z0)
      double mod_tan_max = tan_theta(rmin, zmax, z0, false);
      double mod_tan_min = tan_theta(rmax, zmin, z0, true);

      if (mod_tan_max >= tan_range[0] && mod_tan_min <= tan_range[1]) {
        sensorModules.push_back(&sm);
      }
    } else if (use_zbins) {
      assert(layerdisk < 3);

      if (nzbins == 2) {
        bool useFlat = (zbin == 0);
        bool isFlat = (sm.tilt() == 0);

        if (useFlat and isFlat)
          sensorModules.push_back(&sm);
        else if (!useFlat and !isFlat)
          sensorModules.push_back(&sm);
      } else if (nzbins == 13) {
        if (ringId(sm.detId()) == zbin)
          sensorModules.push_back(&sm);
      } else {
        throw cms::Exception("Unspecified number of z bins");
      }
    } else {
      sensorModules.push_back(&sm);
    }
  }

  //Remove Duplicate Modules
  static constexpr double delta = 1.e-3;
  auto smallerR = [](const trackerDTC::SensorModule* lhs, const trackerDTC::SensorModule* rhs) {
    return lhs->r() < rhs->r();
  };
  auto smallerZ = [](const trackerDTC::SensorModule* lhs, const trackerDTC::SensorModule* rhs) {
    return lhs->z() < rhs->z();
  };
  auto equalRZ = [](const trackerDTC::SensorModule* lhs, const trackerDTC::SensorModule* rhs) {
    return abs(lhs->r() - rhs->r()) < delta && abs(lhs->z() - rhs->z()) < delta;
  };
  stable_sort(sensorModules.begin(), sensorModules.end(), smallerR);
  stable_sort(sensorModules.begin(), sensorModules.end(), smallerZ);
  sensorModules.erase(unique(sensorModules.begin(), sensorModules.end(), equalRZ), sensorModules.end());

  return sensorModules;
}

std::array<double, 2> TrackletLUT::getTanRange(const std::vector<const trackerDTC::SensorModule*>& sensorModules) {
  //Given a set of modules returns a range in tan(theta), the angle is measured in the r-z(+/-z0) plane from the r-axis

  std::array<double, 2> tan_range = {{2147483647, 0}};  //(tan_min, tan_max)

  double z0 = settings_.z0cut();

  for (auto sm : sensorModules) {
    const double term = (sm->numColumns() / 2 - 0.5) * sm->pitchCol();
    double rmin = sm->r() - term * std::abs(sm->sinTilt());
    double rmax = sm->r() + term * std::abs(sm->sinTilt());

    double zmin = std::abs(sm->z()) - term * sm->cosTilt();
    double zmax = std::abs(sm->z()) + term * sm->cosTilt();

    double mod_tan_max = tan_theta(rmin, zmax, z0, true);  //(r, z, z0, bool z0_max), z0_max measures from +/- z0
    double mod_tan_min = tan_theta(rmax, zmin, z0, false);

    if (mod_tan_min < tan_range[0])
      tan_range[0] = mod_tan_min;
    if (mod_tan_max > tan_range[1])
      tan_range[1] = mod_tan_max;
  }
  return tan_range;
}

std::vector<std::array<double, 2>> TrackletLUT::getBendCut(
    unsigned int layerdisk,
    const std::vector<const trackerDTC::SensorModule*>& sensorModules,
    bool isPS,
    double FEbendcut) {
  //Finds range of bendstrip for given SensorModules as a function of the encoded bend. Returns in format (mid, half_range).
  //This uses the stub windows provided by T. Schuh's SensorModule class to determine the bend encoding. TODO test changes in stub windows
  //Any other change to the bend encoding requires changes here, perhaps a function that given (FEbend, isPS, stub window) and outputs an encoded bend
  //would be useful for consistency.

  unsigned int bendbits = isPS ? 3 : 4;

  std::vector<std::array<double, 2>> bendpars;    // mid, cut
  std::vector<std::array<double, 2>> bendminmax;  // min, max

  //Initialize array
  for (int i = 0; i < 1 << bendbits; i++) {
    bendpars.push_back({{99, 0}});
    bendminmax.push_back({{99, -99}});
  }

  //Loop over modules
  for (auto sm : sensorModules) {
    int window = sm->windowSize();  //Half-strip units

    //Loop over FEbends
    for (int ibend = 0; ibend <= 2 * window; ibend++) {
      int FEbend = ibend - window;              //Half-strip units
      double BEbend = sm->degradeBend(FEbend);  //Full strip units

      int bend = sm->decodeBend(BEbend) + (BEbend < 0 ? (1 << bendbits) : 0);  //Encoded bend

      double bendmin = FEbend / 2.0 - FEbendcut;  //Full Strip units
      double bendmax = FEbend / 2.0 + FEbendcut;

      //Convert to bendstrip, calculate at module edges (z min, r max) and  (z max, r min)
      double z_mod[2];
      double r_mod[2];

      z_mod[0] = std::abs(sm->z()) + (sm->numColumns() / 2 - 0.5) * sm->pitchCol() * sm->cosTilt();  //z max
      z_mod[1] = std::abs(sm->z()) - (sm->numColumns() / 2 - 0.5) * sm->pitchCol() * sm->cosTilt();  //z min

      r_mod[0] = sm->r() - (sm->numColumns() / 2 - 0.5) * sm->pitchCol() * std::abs(sm->sinTilt());  //r min
      r_mod[1] = sm->r() + (sm->numColumns() / 2 - 0.5) * sm->pitchCol() * std::abs(sm->sinTilt());  //r max

      for (int i = 0; i < 2; i++) {  // 2 points to cover range in tan(theta) = z/r
        double CF = std::abs(sm->sinTilt()) * (z_mod[i] / r_mod[i]) + sm->cosTilt();

        double cbendmin =
            convertFEBend(bendmin, sm->sep(), settings_.sensorSpacing2S(), CF, (layerdisk < N_LAYER), r_mod[i]);
        double cbendmax =
            convertFEBend(bendmax, sm->sep(), settings_.sensorSpacing2S(), CF, (layerdisk < N_LAYER), r_mod[i]);

        if (cbendmin < bendminmax[bend][0])
          bendminmax.at(bend)[0] = cbendmin;
        if (cbendmax > bendminmax[bend][1])
          bendminmax.at(bend)[1] = cbendmax;
      }
    }
  }
  //Convert min, max to mid, cut for ease of use
  for (int i = 0; i < 1 << bendbits; i++) {
    double mid = (bendminmax[i][1] + bendminmax[i][0]) / 2;
    double cut = (bendminmax[i][1] - bendminmax[i][0]) / 2;

    bendpars[i][0] = mid;
    bendpars[i][1] = cut;
  }

  return bendpars;
}

void TrackletLUT::initmatchcut(unsigned int layerdisk, MatchType type, unsigned int region) {
  char cregion = 'A' + region;

  for (unsigned int iSeed = 0; iSeed < N_SEED; iSeed++) {
    if (type == barrelphi) {
      table_.push_back(settings_.rphimatchcut(iSeed, layerdisk) / (settings_.kphi1() * settings_.rmean(layerdisk)));
    }
    if (type == barrelz) {
      table_.push_back(settings_.zmatchcut(iSeed, layerdisk) / settings_.kz());
    }
    if (type == diskPSphi) {
      table_.push_back(settings_.rphicutPS(iSeed, layerdisk - N_LAYER) / (settings_.kphi() * settings_.kr()));
    }
    if (type == disk2Sphi) {
      table_.push_back(settings_.rphicut2S(iSeed, layerdisk - N_LAYER) / (settings_.kphi() * settings_.kr()));
    }
    if (type == disk2Sr) {
      table_.push_back(settings_.rcut2S(iSeed, layerdisk - N_LAYER) / settings_.kr());
    }
    if (type == diskPSr) {
      table_.push_back(settings_.rcutPS(iSeed, layerdisk - N_LAYER) / settings_.kr());
    }
  }
  if (type == alphainner) {
    for (unsigned int i = 0; i < N_DSS_MOD * 2; i++) {
      table_.push_back((1 << settings_.alphashift()) * settings_.kr() * settings_.half2SmoduleWidth() /
                       (1 << (settings_.nbitsalpha() - 1)) / (settings_.rDSSinner(i) * settings_.rDSSinner(i)) /
                       settings_.kphi());
    }
  }
  if (type == alphaouter) {
    for (unsigned int i = 0; i < N_DSS_MOD * 2; i++) {
      table_.push_back((1 << settings_.alphashift()) * settings_.kr() * settings_.half2SmoduleWidth() /
                       (1 << (settings_.nbitsalpha() - 1)) / (settings_.rDSSouter(i) * settings_.rDSSouter(i)) /
                       settings_.kphi());
    }
  }
  if (type == rSSinner) {
    for (unsigned int i = 0; i < N_DSS_MOD * 2; i++) {
      table_.push_back(settings_.rDSSinner(i) / settings_.kr());
    }
  }
  if (type == rSSouter) {
    for (unsigned int i = 0; i < N_DSS_MOD * 2; i++) {
      table_.push_back(settings_.rDSSouter(i) / settings_.kr());
    }
  }

  name_ = "MP_";

  if (type == barrelphi) {
    nbits_ = 10;
    name_ += TrackletConfigBuilder::LayerName(layerdisk) + "PHI" + cregion + "_phicut.tab";
  }
  if (type == barrelz) {
    nbits_ = 9;
    name_ += TrackletConfigBuilder::LayerName(layerdisk) + "PHI" + cregion + "_zcut.tab";
  }
  if (type == diskPSphi) {
    nbits_ = 19;
    name_ += TrackletConfigBuilder::LayerName(layerdisk) + "PHI" + cregion + "_PSphicut.tab";
  }
  if (type == disk2Sphi) {
    nbits_ = 19;
    name_ += TrackletConfigBuilder::LayerName(layerdisk) + "PHI" + cregion + "_2Sphicut.tab";
  }
  if (type == disk2Sr) {
    nbits_ = 7;
    name_ += TrackletConfigBuilder::LayerName(layerdisk) + "PHI" + cregion + "_2Srcut.tab";
  }
  if (type == diskPSr) {
    nbits_ = 2;
    name_ += TrackletConfigBuilder::LayerName(layerdisk) + "PHI" + cregion + "_PSrcut.tab";
  }
  if (type == alphainner) {
    nbits_ = 8;
    name_ += TrackletConfigBuilder::LayerName(layerdisk) + "PHI" + cregion + "_alphainner.tab";
  }
  if (type == alphaouter) {
    nbits_ = 8;
    name_ += TrackletConfigBuilder::LayerName(layerdisk) + "PHI" + cregion + "_alphaouter.tab";
  }
  if (type == rSSinner) {
    nbits_ = 15;
    name_ += TrackletConfigBuilder::LayerName(layerdisk) + "PHI" + cregion + "_rDSSinner.tab";
  }
  if (type == rSSouter) {
    nbits_ = 15;
    name_ += TrackletConfigBuilder::LayerName(layerdisk) + "PHI" + cregion + "_rDSSouter.tab";
  }

  positive_ = false;

  writeTable();
}

// changed inner to orig
// changed outer to proj
void TrackletLUT::initTPlut(bool fillOrig,
                            unsigned int iSeed,
                            unsigned int layerdisk1,  // orig
                            unsigned int layerdisk2,  // proj
                            unsigned int nbitsfinephidiff,
                            unsigned int iTP,
                            bool isThirdStub) {
  //number of fine phi bins in sector
  int nfinephibins = settings_.nallstubs(layerdisk2) * settings_.nvmte(1, iSeed) * (1 << settings_.nfinephi(1, iSeed));
  double dfinephi = settings_.dphisectorHG() / nfinephibins;

  int projrbits = 3;
  if (iSeed == Seed::L1L2 || iSeed == Seed::L2L3 || iSeed == Seed::L3L4 || iSeed == Seed::L5L6 ||
      iSeed == Seed::L3L4L2 || iSeed == Seed::L5L6L4 || (iSeed == Seed::L2L3D1 && !isThirdStub) ||
      (iSeed == Seed::D1D2L2 && isThirdStub)) {
    projrbits = 0;
  }

  int projrbins = (1 << projrbits);

  double dphi[2];
  double rproj[2];

  bool isPSorig;
  bool isPSproj;

  if (iSeed == Seed::L3L4) {
    isPSorig = true;
    isPSproj = false;
  } else if (iSeed == Seed::L5L6 || iSeed == Seed::L5L6L4) {
    isPSorig = false;
    isPSproj = false;
  } else if (iSeed == Seed::L3L4L2) {
    isPSorig = true;
    isPSproj = false;
  } else {
    isPSorig = true;
    isPSproj = true;
  }
  if (isThirdStub) {
    if (iSeed == Seed::L3L4L2) {
      isPSorig = true;
      isPSproj = true;
    } else if (iSeed == Seed::L5L6L4) {  // already covered above
      isPSorig = false;
      isPSproj = false;
    } else if (iSeed == Seed::L2L3D1) {
      isPSorig = true;
      isPSproj = false;
    } else {  // to double check for L2L3D1 and D1D2L2
      isPSorig = true;
      isPSproj = true;
    }
  }

  bool isExtendedSeed =
      (iSeed == Seed::L3L4L2 || iSeed == Seed::L5L6L4 || iSeed == Seed::L2L3D1 || iSeed == Seed::D1D2L2);

  unsigned int nbendbitsorig = isPSorig ? N_BENDBITS_PS : N_BENDBITS_2S;

  double z0 = settings_.z0cut();
  if (isExtendedSeed)
    z0 = settings_.disp_z0cut();

  int nbinsfinephidiff = (1 << nbitsfinephidiff);

  for (int iphibin = 0; iphibin < nbinsfinephidiff; iphibin++) {
    int iphidiff = iphibin;
    // if iphibin larger than half the range,
    // convert the upper half of the phi bins into negative indices
    // making the phi difference signed and symmetric wrt zero
    if (iphibin >= nbinsfinephidiff / 2) {
      iphidiff = iphibin - nbinsfinephidiff;
    }
    // min and max dphi
    // range of dphi to consider due to resolution
    // add a factor of \pm 1.5 times the width of the fine delta phi bin (dfinephi)
    double deltaphi = 1.5;
    dphi[0] = (iphidiff - deltaphi) * dfinephi;
    dphi[1] = (iphidiff + deltaphi) * dfinephi;

    for (int irprojbin = 0; irprojbin < projrbins; irprojbin++) {
      // if disks in the seed, consider a radial range (min r value depends on seed)
      if (isThirdStub && iSeed == Seed::L2L3D1) {
        // L2L3D1 third stub (D1): follow the VM binning of getVMRLookup for L2L3D1:
        // 8 r-bins over [rminspec, rmaxdisk]
        double rminspec =
            settings_.rmindiskl2overlapvm();  // keep in sync with rminspec in getVMRLookup / getVMRLookupTriplet
        rproj[0] = rminspec + irprojbin * (settings_.rmaxdisk() - rminspec) / projrbins;
        rproj[1] = rminspec + (irprojbin + 1) * (settings_.rmaxdisk() - rminspec) / projrbins;
      } else if (iSeed == Seed::D1D2 || iSeed == Seed::D3D4 || iSeed == Seed::L1D1 || iSeed == Seed::L2D1 ||
                 (!isThirdStub && iSeed == Seed::D1D2L2)) {
        rproj[0] = settings_.rmindiskvm() + irprojbin * (settings_.rmaxdiskvm() - settings_.rmindiskvm()) / projrbins;
        rproj[1] =
            settings_.rmindiskvm() + (irprojbin + 1) * (settings_.rmaxdiskvm() - settings_.rmindiskvm()) / projrbins;
      } else {
        rproj[0] = settings_.rmean(layerdisk2);
        rproj[1] = settings_.rmean(layerdisk2);
      }

      // Projections into a disk for the extended seeds (L2L3D1 third stub in D1, D1D2L2 outer stub in D2):
      // the disk has both PS and 2S modules, so the projected-stub table (fillOrig = false) is filled
      // for both sensor types, with the PS flag as an extra index bit and a 4-bit bend slot:
      //   index = ((((idphi << projrbits) + ir) << 1) + isPS) << N_BENDBITS_2S) + bend
      // PS entries use bend codes 0..7 only, the other 8 slots are false.
      const bool splitPS = isExtendedSeed && !fillOrig && layerdisk2 >= N_LAYER;
      for (int ips = 0; ips < (splitPS ? 2 : 1); ips++) {
        const bool psproj = splitPS ? (ips == 1) : isPSproj;
        const unsigned int nbendbitsprojps = psproj ? N_BENDBITS_PS : N_BENDBITS_2S;

        //Determine bend cuts using geometry
        std::vector<std::array<double, 2>> bend_cuts_orig;
        std::vector<std::array<double, 2>> bend_cuts_proj;

        if (settings_.useCalcBendCuts) {
          std::vector<const trackerDTC::SensorModule*> smorig;
          std::vector<const trackerDTC::SensorModule*> smproj;

          if (iSeed == Seed::L1L2 || iSeed == Seed::L2L3 || iSeed == Seed::L3L4 || iSeed == Seed::L5L6 ||
              iSeed == Seed::L3L4L2 || iSeed == Seed::L5L6L4 || (iSeed == Seed::L2L3D1 && !isThirdStub) ||
              (iSeed == Seed::D1D2L2 && isThirdStub)) {
            double proj_tan_max = tan_theta(settings_.rmean(layerdisk2), settings_.zlength(), z0, true);
            std::array<double, 2> tan_range = {{0, proj_tan_max}};

            // find all the sensor modules lying between 0 and tan_theta = tan_max
            smproj = getSensorModules(layerdisk2, psproj, isExtendedSeed, tan_range);
            smorig = getSensorModules(layerdisk1, isPSorig, isExtendedSeed, tan_range);

          } else {
            // projection into a disk: L1D1, L2D1, D1D2, D3D4,
            // L2L3D1 third stub (L2 -> D1), D1D2L2 outer stub (D1 -> D2)
            double proj_tan_min = tan_theta(rproj[1], settings_.zmindisk(layerdisk2 - N_LAYER), z0, false);
            double proj_tan_max = tan_theta(rproj[0], settings_.zmaxdisk(layerdisk2 - N_LAYER), z0, true);

            if (isExtendedSeed && fillOrig) {
              // orig table: the projected disk holds PS and 2S modules, use both to define the tan(theta) range
              smproj = getSensorModules(layerdisk2, true, isExtendedSeed, {{proj_tan_min, proj_tan_max}});
              auto sm2S = getSensorModules(layerdisk2, false, isExtendedSeed, {{proj_tan_min, proj_tan_max}});
              smproj.insert(smproj.end(), sm2S.begin(), sm2S.end());
            } else {
              smproj = getSensorModules(layerdisk2, psproj, isExtendedSeed, {{proj_tan_min, proj_tan_max}});
            }

            std::array<double, 2> tan_range = getTanRange(smproj);
            smorig = getSensorModules(layerdisk1, isPSorig, isExtendedSeed, tan_range);
          }

          bend_cuts_orig = getBendCut(layerdisk1, smorig, isPSorig, settings_.bendcutTE(iSeed, true));
          bend_cuts_proj = getBendCut(layerdisk2, smproj, psproj, settings_.bendcutTE(iSeed, false));

        } else {
          for (int ibend = 0; ibend < (1 << nbendbitsorig); ibend++) {
            double mid = settings_.benddecode(ibend, layerdisk1, isPSorig);
            double cut = settings_.bendcutte(ibend, layerdisk1, isPSorig);
            bend_cuts_orig.push_back({{mid, cut}});
          }
          for (int ibend = 0; ibend < (1 << nbendbitsprojps); ibend++) {
            double mid = settings_.benddecode(ibend, layerdisk2, psproj);
            double cut = settings_.bendcutte(ibend, layerdisk2, psproj);
            bend_cuts_proj.push_back({{mid, cut}});
          }
        }

        double bendorigmin = 20.0;
        double bendorigmax = -20.0;
        double bendprojmin = 20.0;
        double bendprojmax = -20.0;
        double rinvmin = 1.0;
        double rinvmax = -1.0;
        double absrinvmin = 1.0;

        double rinvcutte = isExtendedSeed ? settings_.rinvmaxDisplaced() : settings_.rinvcutte();
        double d0max = settings_.d0maxDisplaced();

        // for displaced seeds: scan d0 so that the pt and bend cuts are valid for |d0| <= d0max.
        // same calculation as in TrackletProcessorDisplaced::compute_phi: phi(r) ~ -r*rinv/2 + d0/r
        //   -> dphi-implied curvature (d0=0 circle) : rinv0 = rinv + 2*d0/(r1*r2)
        //   -> local crossing angle at radius r     : equivalent curvature rinv + 2*d0/r^2
        const int nd0 =
            isExtendedSeed ? 21 : 1;  // scanning on 21 values, TBD: can I just take min and max within the range?
        bool anypass = false;         // at least one (corner, d0) point satisfies the pt cut

        for (int i2 = 0; i2 < 2; i2++) {
          for (int i3 = 0; i3 < 2; i3++) {
            double rorig = 0.0;
            if (iSeed == Seed::D1D2 || iSeed == Seed::D3D4 || (iSeed == Seed::D1D2L2 && !isThirdStub)) {
              rorig = rproj[i3] * settings_.zmean(layerdisk1 - N_LAYER) / settings_.zmean(layerdisk2 - N_LAYER);
            } else if (iSeed == Seed::D1D2L2 && isThirdStub) {
              rorig = (i3 == 0) ? settings_.rmindiskvm() : settings_.rmaxdiskvm();
            } else {
              rorig = settings_.rmean(layerdisk1);
            }
            if (settings_.useCalcBendCuts && !isThirdStub && rorig >= rproj[i3])
              continue;
            if (rorig == rproj[i3])
              continue;

            // curvature of the d0 = 0 circle through the two points
            const double rinv0 =
                (rorig < rproj[i3]) ? rinv(0.0, -dphi[i2], rorig, rproj[i3]) : rinv(0.0, dphi[i2], rproj[i3], rorig);

            const double pitchorig =
                (rorig < settings_.rcrit()) ? settings_.stripPitch(true) : settings_.stripPitch(false);
            // disk projection split by sensor type: pitch from the module type, not from r < rcrit
            const double pitchproj =
                splitPS ? settings_.stripPitch(psproj)
                        : ((rproj[i3] < settings_.rcrit()) ? settings_.stripPitch(true) : settings_.stripPitch(false));

            for (int id0 = 0; id0 < nd0; id0++) {
              const double d0 = (nd0 == 1) ? 0.0 : -d0max + 2.0 * d0max * id0 / (nd0 - 1);
              const double rinvtrue = rinv0 - 2.0 * d0 / (rorig * rproj[i3]);
              if (isExtendedSeed && std::abs(rinvtrue) > rinvcutte)
                continue;  // this (dphi, d0) needs pt < ptmin -> not valid
              anypass = true;

              const double rinvbendorig = rinvtrue + 2.0 * d0 / (rorig * rorig);
              const double rinvbendproj = rinvtrue + 2.0 * d0 / (rproj[i3] * rproj[i3]);
              const double abendorig = bendstrip(rorig, rinvbendorig, pitchorig, settings_.sensorSpacing2S());
              const double abendproj = bendstrip(rproj[i3], rinvbendproj, pitchproj, settings_.sensorSpacing2S());

              bendorigmin = std::min(bendorigmin, abendorig);
              bendorigmax = std::max(bendorigmax, abendorig);
              bendprojmin = std::min(bendprojmin, abendproj);
              bendprojmax = std::max(bendprojmax, abendproj);
              absrinvmin = std::min(absrinvmin, std::abs(rinvtrue));
              rinvmax = std::max(rinvmax, rinvtrue);
              rinvmin = std::min(rinvmin, rinvtrue);
            }
          }
        }

        bool passptcut;
        double bendfac;
        if (isExtendedSeed) {
          passptcut = anypass;  // pt cut already applied per (corner, d0) point
          bendfac = (absrinvmin < rinvcutte / 3) ? 1.05 : 1.0;
        } else if (settings_.useCalcBendCuts) {
          double lowrinvcutte = rinvcutte / 3;
          passptcut = rinvmin < rinvcutte and rinvmax > -rinvcutte;
          bendfac = (rinvmin < lowrinvcutte and rinvmax > -lowrinvcutte)
                        ? 1.05
                        : 1.0;  //Somewhat arbirary value, bend cuts are 5% larger in bins with low rinv (high pt)
        } else {
          passptcut = absrinvmin < rinvcutte;
          bendfac = 1.0;
        }

        if (fillOrig) {
          for (int ibend = 0; ibend < (1 << nbendbitsorig); ibend++) {
            double bendminfac = (isPSorig and (ibend == 2 or ibend == 3)) ? bendfac : 1.0;
            double bendmaxfac = (isPSorig and (ibend == 6 or ibend == 5)) ? bendfac : 1.0;

            double mid = bend_cuts_orig.at(ibend)[0];
            double cut = bend_cuts_orig.at(ibend)[1];

            bool passorig = mid + cut * bendmaxfac > bendorigmin && mid - cut * bendminfac < bendorigmax;

            table_.push_back(passorig && passptcut);
          }
        } else {
          // bend slot: always 4 bits when split by sensor type, otherwise the natural width
          const unsigned int nbendslots = splitPS ? N_BENDBITS_2S : nbendbitsprojps;
          for (int ibend = 0; ibend < (1 << nbendslots); ibend++) {
            if (ibend >= (1 << nbendbitsprojps)) {  // unused PS slots
              table_.push_back(false);
              continue;
            }
            double bendminfac = (psproj and (ibend == 2 or ibend == 3)) ? bendfac : 1.0;
            double bendmaxfac = (psproj and (ibend == 6 or ibend == 5)) ? bendfac : 1.0;

            // no module of this type in this r bin: getBendCut returns cut < 0, so passproj is false
            double mid = bend_cuts_proj.at(ibend)[0];
            double cut = bend_cuts_proj.at(ibend)[1];

            bool passproj = mid + cut * bendmaxfac > bendprojmin && mid - cut * bendminfac < bendprojmax;

            table_.push_back(passproj && passptcut);
          }
        }
      }  // end loop on PS / 2S
    }
  }

  positive_ = false;
  nbits_ = 1;
  char cTP = 'A' + iTP;

  name_ = "TP_" + TrackletConfigBuilder::LayerName(layerdisk1) + TrackletConfigBuilder::LayerName(layerdisk2) + cTP;

  if (fillOrig) {
    name_ += "_stubptorigcut.tab";
  } else {
    name_ += "_stubptprojcut.tab";
  }

  writeTable();
}

void TrackletLUT::initTPregionlut(unsigned int iSeed,
                                  unsigned int layerdisk1,
                                  unsigned int layerdisk2,
                                  unsigned int iAllStub,
                                  unsigned int nbitsfinephidiff,
                                  unsigned int nbitsfinephi,
                                  const TrackletLUT& tplutinner,
                                  unsigned int iTP) {
  // r bits exist in tplutinner (initTPlut) only when the PROJECTED layer/disk is a disk:
  int nirbits = (layerdisk2 >= N_LAYER) ? 3 : 0;

  unsigned int nbendbitsinner = 3;

  if (iSeed == Seed::L5L6 || iSeed == Seed::L5L6L4) {
    nbendbitsinner = 4;
  }

  bool isExtendedSeed =
      (iSeed == Seed::L3L4L2 || iSeed == Seed::L5L6L4 || iSeed == Seed::L2L3D1 || iSeed == Seed::D1D2L2);

  // loop on all phi regions of that seed (as from vm router) and check, for each of them,
  // if there's at least one outer stub which combined with the inner one has dphi and dbend values
  // that are compatible
  // consider also the neighbouring regions, this motivates the times 3 factor for the displaced seeds
  unsigned int max_n_regions = isExtendedSeed ? 3 * settings_.nvmte(1, iSeed) : settings_.nvmte(1, iSeed);

  for (int innerfinephi = 0; innerfinephi < (1 << nbitsfinephi); innerfinephi++) {
    for (int innerbend = 0; innerbend < (1 << nbendbitsinner); innerbend++) {
      // loop on all possible inner stub radius (could be just one value for barrel)
      for (int ir = 0; ir < (1 << nirbits); ir++) {
        unsigned int usereg = 0;
        for (unsigned int ireg = 0; ireg < max_n_regions; ireg++) {
          bool match = false;
          for (int ifinephiouter = 0; ifinephiouter < (1 << settings_.nfinephi(1, iSeed)); ifinephiouter++) {
            int outerfinephi = iAllStub * (1 << (nbitsfinephi - settings_.nbitsallstubs(layerdisk2))) +
                               ireg * (1 << settings_.nfinephi(1, iSeed)) + ifinephiouter;

            // case for the left neighbouring region, only for displaced tracking
            if (ireg >= 2 * settings_.nvmte(1, iSeed))
              outerfinephi = iAllStub * (1 << (nbitsfinephi - settings_.nbitsallstubs(layerdisk2))) +
                             ((int)ireg - 3 * (int)settings_.nvmte(1, iSeed)) * (1 << settings_.nfinephi(1, iSeed)) +
                             ifinephiouter;

            // here the actual cut, defined by dphi < XX and dphi > -XX
            // XX value defined by nbitsfinephidiff  that in tracklet processor is
            // nbitsfinephidiff_ = log(nbins) / log(2.0) + 1;
            int idphi = outerfinephi - innerfinephi;
            bool inrange = (idphi < (1 << (nbitsfinephidiff - 1))) && (idphi >= -(1 << (nbitsfinephidiff - 1)));
            if (idphi < 0)
              idphi = idphi + (1 << nbitsfinephidiff);
            int idphi1 = idphi;
            //             if (iSeed >= 4 && iSeed < 8) // to be checked for displaced seeds. now replaced by the two lines below
            //               idphi1 = (idphi << 3) + ir;
            if (nirbits > 0)  // disk projections, prompt and displaced
              idphi1 = (idphi << nirbits) + ir;
            int ptinnerindexnew = (idphi1 << nbendbitsinner) + innerbend;
            // match is the AND of the phi window cut and the pt consistency check
            match = match || (inrange && tplutinner.lookup(ptinnerindexnew));
          }
          if (match) {
            usereg = usereg | (1 << ireg);
          }
        }

        table_.push_back(usereg);
      }
    }
  }

  positive_ = false;
  nbits_ = isExtendedSeed ? max_n_regions : 8;  // extended table carries 3*nvmte region bits (prompt unchanged)
  char cTP = 'A' + iTP;

  name_ = "TP_" + TrackletConfigBuilder::LayerName(layerdisk1) + TrackletConfigBuilder::LayerName(layerdisk2) + cTP +
          "_usereg.tab";
  if (isExtendedSeed)
    name_ = "TP_" + TrackletConfigBuilder::LayerName(layerdisk1) + TrackletConfigBuilder::LayerName(layerdisk2) + cTP +
            "_ext" + "_usereg.tab";

  writeTable();
}

void TrackletLUT::initteptlut(bool fillInner,
                              bool fillTEMem,
                              unsigned int iSeed,
                              unsigned int layerdisk1,
                              unsigned int layerdisk2,
                              unsigned int innerphibits,
                              unsigned int outerphibits,
                              double innerphimin,
                              double innerphimax,
                              double outerphimin,
                              double outerphimax,
                              const std::string& innermem,
                              const std::string& outermem) {
  int outerrbits = 0;
  if (iSeed == Seed::D1D2 || iSeed == Seed::D3D4 || iSeed == Seed::L1D1 || iSeed == Seed::L2D1) {
    outerrbits = 3;
  }

  int outerrbins = (1 << outerrbits);
  int innerphibins = (1 << innerphibits);
  int outerphibins = (1 << outerphibits);

  double phiinner[2];
  double phiouter[2];
  double router[2];

  bool isPSinner;
  bool isPSouter;

  if (iSeed == Seed::L3L4) {
    isPSinner = true;
    isPSouter = false;
  } else if (iSeed == Seed::L5L6) {
    isPSinner = false;
    isPSouter = false;
  } else {
    isPSinner = true;
    isPSouter = true;
  }

  unsigned int nbendbitsinner = isPSinner ? N_BENDBITS_PS : N_BENDBITS_2S;
  unsigned int nbendbitsouter = isPSouter ? N_BENDBITS_PS : N_BENDBITS_2S;

  if (fillTEMem) {
    if (fillInner) {
      table_.resize((1 << nbendbitsinner), false);
    } else {
      table_.resize((1 << nbendbitsouter), false);
    }
  }

  double z0 = settings_.z0cut();

  for (int irouterbin = 0; irouterbin < outerrbins; irouterbin++) {
    if (iSeed == Seed::D1D2 || iSeed == Seed::D3D4 || iSeed == Seed::L1D1 || iSeed == Seed::L2D1) {
      router[0] = settings_.rmindiskvm() + irouterbin * (settings_.rmaxdiskvm() - settings_.rmindiskvm()) / outerrbins;
      router[1] =
          settings_.rmindiskvm() + (irouterbin + 1) * (settings_.rmaxdiskvm() - settings_.rmindiskvm()) / outerrbins;
    } else {
      router[0] = settings_.rmean(layerdisk2);
      router[1] = settings_.rmean(layerdisk2);
    }

    //Determine bend cuts using geometry
    std::vector<std::array<double, 2>> bend_cuts_inner;
    std::vector<std::array<double, 2>> bend_cuts_outer;
    bool isExtendedSeed =
        (iSeed == Seed::L3L4L2 || iSeed == Seed::L5L6L4 || iSeed == Seed::L2L3D1 || iSeed == Seed::D1D2L2) ? true
                                                                                                           : false;

    if (settings_.useCalcBendCuts) {
      std::vector<const trackerDTC::SensorModule*> sminner;
      std::vector<const trackerDTC::SensorModule*> smouter;

      if (iSeed == Seed::L1L2 || iSeed == Seed::L2L3 || iSeed == Seed::L3L4 || iSeed == Seed::L5L6) {
        double outer_tan_max = tan_theta(settings_.rmean(layerdisk2), settings_.zlength(), z0, true);
        std::array<double, 2> tan_range = {{0, outer_tan_max}};

        smouter = getSensorModules(layerdisk2, isPSouter, isExtendedSeed, tan_range);
        sminner = getSensorModules(layerdisk1, isPSinner, isExtendedSeed, tan_range);

      } else if (iSeed == Seed::L1D1 || iSeed == Seed::L2D1) {
        double outer_tan_min = tan_theta(router[1], settings_.zmindisk(layerdisk2 - N_LAYER), z0, false);
        double outer_tan_max = tan_theta(router[0], settings_.zmaxdisk(layerdisk2 - N_LAYER), z0, true);

        smouter = getSensorModules(layerdisk2, isPSouter, isExtendedSeed, {{outer_tan_min, outer_tan_max}});
        std::array<double, 2> tan_range = getTanRange(smouter);
        sminner = getSensorModules(layerdisk1, isPSinner, isExtendedSeed, tan_range);

      } else {  // D1D2 D3D4

        double outer_tan_min = tan_theta(router[1], settings_.zmindisk(layerdisk2 - N_LAYER), z0, false);
        double outer_tan_max = tan_theta(router[0], settings_.zmaxdisk(layerdisk2 - N_LAYER), z0, true);

        smouter = getSensorModules(layerdisk2, isPSouter, isExtendedSeed, {{outer_tan_min, outer_tan_max}});

        std::array<double, 2> tan_range = getTanRange(smouter);
        sminner = getSensorModules(layerdisk1, isPSinner, isExtendedSeed, tan_range);
      }

      bend_cuts_inner = getBendCut(layerdisk1, sminner, isPSinner, settings_.bendcutTE(iSeed, true));
      bend_cuts_outer = getBendCut(layerdisk2, smouter, isPSouter, settings_.bendcutTE(iSeed, false));

    } else {
      for (int ibend = 0; ibend < (1 << nbendbitsinner); ibend++) {
        double mid = settings_.benddecode(ibend, layerdisk1, nbendbitsinner == 3);
        double cut = settings_.bendcutte(ibend, layerdisk1, nbendbitsinner == 3);
        bend_cuts_inner.push_back({{mid, cut}});
      }
      for (int ibend = 0; ibend < (1 << nbendbitsouter); ibend++) {
        double mid = settings_.benddecode(ibend, layerdisk2, nbendbitsouter == 3);
        double cut = settings_.bendcutte(ibend, layerdisk2, nbendbitsouter == 3);
        bend_cuts_outer.push_back({{mid, cut}});
      }
    }

    for (int iphiinnerbin = 0; iphiinnerbin < innerphibins; iphiinnerbin++) {
      phiinner[0] = innerphimin + iphiinnerbin * (innerphimax - innerphimin) / innerphibins;
      phiinner[1] = innerphimin + (iphiinnerbin + 1) * (innerphimax - innerphimin) / innerphibins;
      for (int iphiouterbin = 0; iphiouterbin < outerphibins; iphiouterbin++) {
        phiouter[0] = outerphimin + iphiouterbin * (outerphimax - outerphimin) / outerphibins;
        phiouter[1] = outerphimin + (iphiouterbin + 1) * (outerphimax - outerphimin) / outerphibins;

        double bendinnermin = 20.0;
        double bendinnermax = -20.0;
        double bendoutermin = 20.0;
        double bendoutermax = -20.0;
        double rinvmin = 1.0;
        double rinvmax = -1.0;
        double absrinvmin = 1.0;

        for (int i1 = 0; i1 < 2; i1++) {
          for (int i2 = 0; i2 < 2; i2++) {
            for (int i3 = 0; i3 < 2; i3++) {
              double rinner = 0.0;
              if (iSeed == Seed::D1D2 || iSeed == Seed::D3D4) {
                rinner = router[i3] * settings_.zmean(layerdisk1 - N_LAYER) / settings_.zmean(layerdisk2 - N_LAYER);
              } else {
                rinner = settings_.rmean(layerdisk1);
              }

              if (settings_.useCalcBendCuts) {
                if (rinner >= router[i3])
                  continue;
              }

              double rinv1 = (rinner < router[i3]) ? -rinv(phiinner[i1], phiouter[i2], rinner, router[i3]) : -20.0;
              double pitchinner =
                  (rinner < settings_.rcrit()) ? settings_.stripPitch(true) : settings_.stripPitch(false);
              double pitchouter =
                  (router[i3] < settings_.rcrit()) ? settings_.stripPitch(true) : settings_.stripPitch(false);

              double abendinner = bendstrip(rinner, rinv1, pitchinner, settings_.sensorSpacing2S());
              double abendouter = bendstrip(router[i3], rinv1, pitchouter, settings_.sensorSpacing2S());

              if (abendinner < bendinnermin)
                bendinnermin = abendinner;
              if (abendinner > bendinnermax)
                bendinnermax = abendinner;
              if (abendouter < bendoutermin)
                bendoutermin = abendouter;
              if (abendouter > bendoutermax)
                bendoutermax = abendouter;
              if (std::abs(rinv1) < absrinvmin)
                absrinvmin = std::abs(rinv1);
              if (rinv1 > rinvmax)
                rinvmax = rinv1;
              if (rinv1 < rinvmin)
                rinvmin = rinv1;
            }
          }
        }

        double lowrinvcutte = 0.002;

        bool passptcut;
        double bendfac;

        if (settings_.useCalcBendCuts) {
          passptcut = rinvmin < settings_.rinvcutte() and rinvmax > -settings_.rinvcutte();
          bendfac = (rinvmin < lowrinvcutte and rinvmax > -lowrinvcutte) ? 1.05 : 1.0;  // Better acceptance for high pt
        } else {
          passptcut = absrinvmin < settings_.rinvcutte();
          bendfac = 1.0;
        }

        if (fillInner) {
          for (int ibend = 0; ibend < (1 << nbendbitsinner); ibend++) {
            double bendminfac = (isPSinner and (ibend == 2 or ibend == 3)) ? bendfac : 1.0;
            double bendmaxfac = (isPSinner and (ibend == 6 or ibend == 5)) ? bendfac : 1.0;

            double mid = bend_cuts_inner.at(ibend)[0];
            double cut = bend_cuts_inner.at(ibend)[1];

            bool passinner = mid + cut * bendmaxfac > bendinnermin && mid - cut * bendminfac < bendinnermax;

            if (fillTEMem) {
              if (passinner)
                table_[ibend] = 1;
            } else {
              table_.push_back(passinner && passptcut);
            }
          }
        } else {
          for (int ibend = 0; ibend < (1 << nbendbitsouter); ibend++) {
            double bendminfac = (isPSouter and (ibend == 2 or ibend == 3)) ? bendfac : 1.0;
            double bendmaxfac = (isPSouter and (ibend == 6 or ibend == 5)) ? bendfac : 1.0;

            double mid = bend_cuts_outer.at(ibend)[0];
            double cut = bend_cuts_outer.at(ibend)[1];

            bool passouter = mid + cut * bendmaxfac > bendoutermin && mid - cut * bendminfac < bendoutermax;

            if (fillTEMem) {
              if (passouter)
                table_[ibend] = 1;
            } else {
              table_.push_back(passouter && passptcut);
            }
          }
        }
      }
    }
  }

  positive_ = false;
  nbits_ = 1;

  if (fillTEMem) {
    if (fillInner) {
      name_ = "VMSTE_" + innermem + "_vmbendcut.tab";
    } else {
      name_ = "VMSTE_" + outermem + "_vmbendcut.tab";
    }
  } else {
    name_ = "TE_" + innermem.substr(0, innermem.size() - 2) + "_" + outermem.substr(0, outermem.size() - 2);
    if (fillInner) {
      name_ += "_stubptinnercut.tab";
    } else {
      name_ += "_stubptoutercut.tab";
    }
  }
  writeTable();
}

void TrackletLUT::initProjectionBend(double k_phider,
                                     unsigned int idisk,
                                     unsigned int nrbits,
                                     unsigned int nphiderbits) {
  unsigned int nsignbins = 2;
  unsigned int nrbins = 1 << (nrbits);
  unsigned int nphiderbins = 1 << (nphiderbits);

  for (unsigned int isignbin = 0; isignbin < nsignbins; isignbin++) {
    for (unsigned int irbin = 0; irbin < nrbins; irbin++) {
      int ir = irbin;
      if (ir > (1 << (nrbits - 1)))
        ir -= (1 << nrbits);
      ir = ir << (settings_.nrbitsstub(N_LAYER) - nrbits);
      for (unsigned int iphiderbin = 0; iphiderbin < nphiderbins; iphiderbin++) {
        int iphider = iphiderbin;
        if (iphider > (1 << (nphiderbits - 1)))
          iphider -= (1 << nphiderbits);
        iphider = iphider << (settings_.nbitsphiprojderL123() - nphiderbits);

        double rproj = ir * settings_.kr();
        double phider = iphider * k_phider;
        double t = settings_.zmean(idisk) / rproj;

        if (isignbin)
          t = -t;

        double rinv = -phider * (2.0 * t);

        double stripPitch = (rproj < settings_.rcrit()) ? settings_.stripPitch(true) : settings_.stripPitch(false);
        double bendproj = bendstrip(rproj, rinv, stripPitch, settings_.sensorSpacing2S());

        constexpr double maxbend = (1 << NRINVBITS) - 1;

        int ibendproj = 2.0 * bendproj + 0.5 * maxbend;
        if (ibendproj < 0)
          ibendproj = 0;
        if (ibendproj > maxbend)
          ibendproj = maxbend;

        table_.push_back(ibendproj);
      }
    }
  }

  positive_ = false;
  nbits_ = 5;
  name_ = "MP_";
  name_ += "ProjectionBend_" + TrackletConfigBuilder::LayerName(N_LAYER + idisk) + ".tab";

  writeTable();
}

void TrackletLUT::initProjectionDiskRadius(int nrbits) {
  //When a projection to a disk is considered this offset and added and subtracted to calculate
  //the bin the projection is pointing to. This is to account for resolution effects such that
  //projections that are near a bin boundary will be assigned to both bins. The value (3 cm) should
  //cover the uncertanty in the resolution.
  double roffset = 3.0;

  for (unsigned int ir = 0; ir < (1u << nrbits); ir++) {
    double r = ir * settings_.rmaxdisk() / (1u << nrbits);

    int rbin1 =
        (1 << N_RZBITS) * (r - roffset - settings_.rmindiskvm()) / (settings_.rmaxdisk() - settings_.rmindiskvm());
    int rbin2 =
        (1 << N_RZBITS) * (r + roffset - settings_.rmindiskvm()) / (settings_.rmaxdisk() - settings_.rmindiskvm());

    if (rbin1 < 0) {
      rbin1 = 0;
    }
    rbin2 = clamp(rbin2, 0, ((1 << N_RZBITS) - 1));

    assert(rbin1 <= rbin2);
    assert(rbin2 - rbin1 <= 1);

    int d = rbin1 != rbin2;

    int finer =
        (1 << (N_RZBITS + NFINERZBITS)) *
        ((r - settings_.rmindiskvm()) - rbin1 * (settings_.rmaxdisk() - settings_.rmindiskvm()) / (1 << N_RZBITS)) /
        (settings_.rmaxdisk() - settings_.rmindiskvm());

    finer = clamp(finer, 0, ((1 << (NFINERZBITS + 1)) - 1));

    //Pack the data in a 8 bit word (ffffrrrd) where f is finer, r is rbin1, and d is difference
    int N_DIFF_FLAG = 1;  // Single bit for bool flag

    int word = (finer << (N_RZBITS + N_DIFF_FLAG)) + (rbin1 << N_DIFF_FLAG) + d;

    table_.push_back(word);
  }

  //Size of the data word from above (8 bits)
  nbits_ = NFINERZBITS + 1 + N_RZBITS + 1;
  positive_ = true;
  name_ = "ProjectionDiskRadius.tab";
  writeTable();
}

void TrackletLUT::initBendMatch(unsigned int layerdisk) {
  unsigned int nrinv = NRINVBITS;
  double rinvhalf = 0.5 * ((1 << nrinv) - 1);

  bool barrel = layerdisk < N_LAYER;

  if (barrel) {
    bool isPSmodule = layerdisk < N_PSLAYER;
    double stripPitch = settings_.stripPitch(isPSmodule);
    unsigned int nbits = isPSmodule ? N_BENDBITS_PS : N_BENDBITS_2S;

    std::vector<std::array<double, 2>> bend_cuts;

    if (settings_.useCalcBendCuts) {
      double bendcutFE = settings_.bendcutME(layerdisk, isPSmodule);
      std::vector<const trackerDTC::SensorModule*> sm = getSensorModules(layerdisk, isPSmodule, false);
      bend_cuts = getBendCut(layerdisk, sm, isPSmodule, bendcutFE);

    } else {
      for (unsigned int ibend = 0; ibend < (1u << nbits); ibend++) {
        double mid = settings_.benddecode(ibend, layerdisk, isPSmodule);
        double cut = settings_.bendcutte(ibend, layerdisk, isPSmodule);
        bend_cuts.push_back({{mid, cut}});
      }
    }

    for (unsigned int irinv = 0; irinv < (1u << nrinv); irinv++) {
      double rinv = (irinv - rinvhalf) * (1 << (settings_.nbitsrinv() - nrinv)) * settings_.krinvpars();

      double projbend = bendstrip(settings_.rmean(layerdisk), rinv, stripPitch, settings_.sensorSpacing2S());
      for (unsigned int ibend = 0; ibend < (1u << nbits); ibend++) {
        double mid = bend_cuts[ibend][0];
        double cut = bend_cuts[ibend][1];

        double pass = mid + cut > projbend && mid - cut < projbend;

        table_.push_back(pass);
      }
    }
  } else {
    std::vector<std::array<double, 2>> bend_cuts_2S;
    std::vector<std::array<double, 2>> bend_cuts_PS;

    if (settings_.useCalcBendCuts) {
      double bendcutFE2S = settings_.bendcutME(layerdisk, false);
      std::vector<const trackerDTC::SensorModule*> sm2S = getSensorModules(layerdisk, false, false);
      bend_cuts_2S = getBendCut(layerdisk, sm2S, false, bendcutFE2S);

      double bendcutFEPS = settings_.bendcutME(layerdisk, true);
      std::vector<const trackerDTC::SensorModule*> smPS = getSensorModules(layerdisk, true, false);
      bend_cuts_PS = getBendCut(layerdisk, smPS, true, bendcutFEPS);

    } else {
      for (unsigned int ibend = 0; ibend < (1 << N_BENDBITS_2S); ibend++) {
        double mid = settings_.benddecode(ibend, layerdisk, false);
        double cut = settings_.bendcutme(ibend, layerdisk, false);
        bend_cuts_2S.push_back({{mid, cut}});
      }
      for (unsigned int ibend = 0; ibend < (1 << N_BENDBITS_PS); ibend++) {
        double mid = settings_.benddecode(ibend, layerdisk, true);
        double cut = settings_.bendcutme(ibend, layerdisk, true);
        bend_cuts_PS.push_back({{mid, cut}});
      }
    }

    for (unsigned int iprojbend = 0; iprojbend < (1u << nrinv); iprojbend++) {
      double projbend = 0.5 * (iprojbend - rinvhalf);
      for (unsigned int ibend = 0; ibend < (1 << N_BENDBITS_2S); ibend++) {
        double mid = bend_cuts_2S[ibend][0];
        double cut = bend_cuts_2S[ibend][1];

        double pass = mid + cut > projbend && mid - cut < projbend;

        table_.push_back(pass);
      }
    }
    for (unsigned int iprojbend = 0; iprojbend < (1u << nrinv); iprojbend++) {  //Should this be binned in r?
      double projbend = 0.5 * (iprojbend - rinvhalf);
      for (unsigned int ibend = 0; ibend < (1 << N_BENDBITS_PS); ibend++) {
        double mid = bend_cuts_PS[ibend][0];
        double cut = bend_cuts_PS[ibend][1];

        double pass = mid + cut > projbend && mid - cut < projbend;

        table_.push_back(pass);
      }
    }
  }

  positive_ = false;
  nbits_ = 1;

  name_ = "METable_" + TrackletConfigBuilder::LayerName(layerdisk) + ".tab";

  writeTable();
}

void TrackletLUT::initVMRTable(unsigned int layerdisk, VMRTableType type, int region, bool combined, bool extended) {
  unsigned int zbits = settings_.vmrlutzbits(layerdisk);
  unsigned int rbits = settings_.vmrlutrbits(layerdisk);

  unsigned int rbins = (1 << rbits);
  unsigned int zbins = (1 << zbits);

  double zmin, zmax, rmin, rmax;

  if (layerdisk < N_LAYER) {
    zmin = -settings_.zlength();
    zmax = settings_.zlength();
    rmin = settings_.rmean(layerdisk) - settings_.drmax();
    rmax = settings_.rmean(layerdisk) + settings_.drmax();
  } else {
    rmin = 0;
    rmax = settings_.rmaxdisk();
    zmin = settings_.zmean(layerdisk - N_LAYER) - settings_.dzmax();
    zmax = settings_.zmean(layerdisk - N_LAYER) + settings_.dzmax();
  }

  double dr = (rmax - rmin) / rbins;
  double dz = (zmax - zmin) / zbins;

  int NBINS = settings_.NLONGVMBINS() * settings_.NLONGVMBINS();

  for (unsigned int izbin = 0; izbin < zbins; izbin++) {
    for (unsigned int irbin = 0; irbin < rbins; irbin++) {
      double r = rmin + (irbin + 0.5) * dr;
      double z = zmin + (izbin + 0.5) * dz;

      // The extra "combined" flag is used to disable the flag from settings_
      // in special cases. In particular, in the case of the triplet seeds, the
      // VMRouterCM and TrackletProcessorDisplaced currently use the older LUTs
      // that were used with the non-combined modules. Once these modules are
      // updated, this extra flag can be removed.
      if (combined) {
        int iznew = izbin - (1 << (zbits - 1));
        if (iznew < 0)
          iznew += (1 << zbits);
        assert(iznew >= 0);
        assert(iznew < (1 << zbits));
        z = zmin + (iznew + 0.5) * dz;
        if (layerdisk < N_LAYER) {
          int irnew = irbin - (1 << (rbits - 1));
          if (irnew < 0)
            irnew += (1 << rbits);
          assert(irnew >= 0);
          assert(irnew < (1 << rbits));
          r = rmin + (irnew + 0.5) * dr;
        }
      }

      unsigned int NRING =
          5;  //number of 2S rings in disks. This is multiplied below by two since we have two halfs of a module
      if (layerdisk >= N_LAYER && irbin < 2 * NRING)  //special case for the tabulated radii in 2S disks
        r = (layerdisk < N_LAYER + 2) ? settings_.rDSSinner(irbin) : settings_.rDSSouter(irbin);

      int bin;
      if (layerdisk < N_LAYER) {
        double zproj = z * settings_.rmean(layerdisk) / r;
        bin = NBINS * (zproj + settings_.zlength()) / (2 * settings_.zlength());
      } else {
        double rproj = r * settings_.zmean(layerdisk - N_LAYER) / z;
        bin = NBINS * (rproj - settings_.rmindiskvm()) / (settings_.rmaxdisk() - settings_.rmindiskvm());
      }
      if (bin < 0)
        bin = 0;
      if (bin >= NBINS)
        bin = NBINS - 1;

      if (type == VMRTableType::me) {
        table_.push_back(bin);
      }

      if (type == VMRTableType::disk) {
        if (layerdisk >= N_LAYER) {
          double rproj = r * settings_.zmean(layerdisk - N_LAYER) / z;
          bin = 0.5 * NBINS * (rproj - settings_.rmindiskvm()) / (settings_.rmaxdiskvm() - settings_.rmindiskvm());
          //bin value of zero indicates that stub is out of range
          if (bin < 0)
            bin = 0;
          if (bin >= NBINS / 2)
            bin = 0;
          table_.push_back(bin);
        }
      }

      if (type == VMRTableType::inner) {
        if (layerdisk == LayerDisk::L1 || layerdisk == LayerDisk::L3 || layerdisk == LayerDisk::L5 ||
            layerdisk == LayerDisk::D1 || layerdisk == LayerDisk::D3) {
          table_.push_back(getVMRLookup(layerdisk + 1, z, r, dz, dr, -1, extended));
        }
        if (layerdisk == LayerDisk::L2) {
          //           table_.push_back(getVMRLookup(layerdisk + 1, z, r, dz, dr, Seed::L2L3));
          table_.push_back(getVMRLookup(layerdisk + 1, z, r, dz, dr, extended ? -1 : Seed::L2L3, extended));
        }
      }

      if (type == VMRTableType::inneroverlap) {
        if (layerdisk == LayerDisk::L1 || layerdisk == LayerDisk::L2) {
          table_.push_back(getVMRLookup(6, z, r, dz, dr, layerdisk + 6));
        }
      }

      if (type == VMRTableType::innerthird) {
        if (layerdisk == LayerDisk::L2) {  //projection from L2 to D1 for L2L3D1 seeding
          table_.push_back(getVMRLookup(LayerDisk::D1, z, r, dz, dr, Seed::L2L3D1));
        }

        if (layerdisk == LayerDisk::L5) {  //projection from L5 to L4 for L5L6L4 seeding
          table_.push_back(getVMRLookup(LayerDisk::L4, z, r, dz, dr, Seed::L5L6L4));
        }

        if (layerdisk == LayerDisk::L3) {  //projection from L3 to L2 for L3L4L2 seeding
          table_.push_back(getVMRLookup(LayerDisk::L2, z, r, dz, dr, Seed::L3L4L2));
        }

        if (layerdisk == LayerDisk::D1) {  //projection from D1 to L2 for D1D2L2 seeding
          table_.push_back(getVMRLookup(LayerDisk::L2, z, r, dz, dr, Seed::D1D2L2));
        }
      }
    }
  }

  // The extra "combined" flag is used to disable the flag from settings_ in
  // special cases. In particular, in the case of the triplet seeds, the
  // VMRouterCM and TrackletProcessorDisplaced currently use the older LUTs
  // that were used with the non-combined modules. Once these modules are
  // updated, this extra flag can be removed.
  if (combined) {
    if (type == VMRTableType::me) {
      nbits_ = 2 * settings_.NLONGVMBITS();
      positive_ = false;
      name_ = "VMRME_" + TrackletConfigBuilder::LayerName(layerdisk) + ".tab";
    }
    if (type == VMRTableType::disk) {
      nbits_ = 2 * settings_.NLONGVMBITS();
      positive_ = false;
      name_ = "VMRTE_" + TrackletConfigBuilder::LayerName(layerdisk) + ".tab";
    }
    if (type == VMRTableType::inner) {
      positive_ = true;
      nbits_ = 10;
      name_ = "TP_" + TrackletConfigBuilder::LayerName(layerdisk) + TrackletConfigBuilder::LayerName(layerdisk + 1) +
              ".tab";
    }

    if (type == VMRTableType::inneroverlap) {
      positive_ = true;
      nbits_ = 10;
      name_ = "TP_" + TrackletConfigBuilder::LayerName(layerdisk) + TrackletConfigBuilder::LayerName(N_LAYER) + ".tab";
    }

  } else {
    if (type == VMRTableType::me) {
      //This if a hack where the same memory is used in both ME and TE modules
      if (layerdisk == LayerDisk::L2 || layerdisk == LayerDisk::L3 || layerdisk == LayerDisk::L4 ||
          layerdisk == LayerDisk::L6) {
        nbits_ = 6;
        positive_ = false;
        name_ = "VMTableOuter" + TrackletConfigBuilder::LayerName(layerdisk) + ".tab";
        writeTable();
      }

      assert(region >= 0);
      char cregion = 'A' + region;
      name_ = "VMR_" + TrackletConfigBuilder::LayerName(layerdisk) + "PHI" + cregion + "_finebin.tab";
      nbits_ = 6;
      positive_ = false;
    }

    if (type == VMRTableType::inner) {
      positive_ = false;
      nbits_ = 10;
      name_ = "VMTableInner" + TrackletConfigBuilder::LayerName(layerdisk) +
              TrackletConfigBuilder::LayerName(layerdisk + 1) + ".tab";
    }

    if (type == VMRTableType::inneroverlap) {
      positive_ = false;
      nbits_ = 10;
      name_ = "VMTableInner" + TrackletConfigBuilder::LayerName(layerdisk) + TrackletConfigBuilder::LayerName(N_LAYER) +
              ".tab";
    }

    if (type == VMRTableType::disk) {
      positive_ = false;
      nbits_ = 10;
      name_ = "VMTableOuter" + TrackletConfigBuilder::LayerName(layerdisk) + ".tab";
    }
  }

  writeTable();
}

int TrackletLUT::getVMRLookup(
    unsigned int layerdisk, double z, double r, double dz, double dr, int iseed, bool extended) const {
  const bool displaced = (iseed >= Seed::L3L4L2 || extended);
  double z0cut = displaced ? settings_.disp_z0cut() : settings_.z0cut();

  if (layerdisk < N_LAYER) {
    double constexpr zcutL2L3 = 52.0;  //Stubs closer to IP in z will not be used for L2L3 seeds
    if (iseed == Seed::L2L3 && std::abs(z) < zcutL2L3)
      return -1;

    double rmean = settings_.rmean(layerdisk);

    double rratio1 = rmean / (r + 0.5 * dr);
    double rratio2 = rmean / (r - 0.5 * dr);

    double z1 = (z - 0.5 * dz) * rratio1 + z0cut * (rratio1 - 1.0);
    double z2 = (z + 0.5 * dz) * rratio1 + z0cut * (rratio1 - 1.0);
    double z3 = (z - 0.5 * dz) * rratio2 + z0cut * (rratio2 - 1.0);
    double z4 = (z + 0.5 * dz) * rratio2 + z0cut * (rratio2 - 1.0);
    double z5 = (z - 0.5 * dz) * rratio1 - z0cut * (rratio1 - 1.0);
    double z6 = (z + 0.5 * dz) * rratio1 - z0cut * (rratio1 - 1.0);
    double z7 = (z - 0.5 * dz) * rratio2 - z0cut * (rratio2 - 1.0);
    double z8 = (z + 0.5 * dz) * rratio2 - z0cut * (rratio2 - 1.0);

    double zmin = std::min({z1, z2, z3, z4, z5, z6, z7, z8});
    double zmax = std::max({z1, z2, z3, z4, z5, z6, z7, z8});

    int NBINS = settings_.NLONGVMBINS() * settings_.NLONGVMBINS();

    int zbin1 = NBINS * (zmin + settings_.zlength()) / (2 * settings_.zlength());
    int zbin2 = NBINS * (zmax + settings_.zlength()) / (2 * settings_.zlength());

    if (zbin1 >= NBINS)
      return -1;
    if (zbin2 < 0)
      return -1;

    if (zbin2 >= NBINS)
      zbin2 = NBINS - 1;
    if (zbin1 < 0)
      zbin1 = 0;

    // This is a 10 bit word:
    // xxx|yyy|z|rrr
    // xxx is the delta z window
    // yyy is the z bin
    // z is flag to look in next bin
    // rrr first fine z bin
    // NOTE : this encoding is not efficient z is one if xxx+rrr is greater than 8
    //        and xxx is only 1,2, or 3
    //        should also reject xxx=0 as this means projection is outside range

    int value = zbin1 / 8;
    value *= 2;
    if (zbin2 / 8 - zbin1 / 8 > 0)
      value += 1;
    value *= 8;
    value += (zbin1 & 7);
    assert(value / 8 < 15);
    int deltaz = zbin2 - zbin1;
    if (deltaz > 7) {
      deltaz = 7;
    }
    assert(deltaz < 8);
    value += (deltaz << 7);

    return value;

  } else {
    // protect the denominators of the formula below from being zero or changing sign:
    //  - prompt   : original cut, |z| >= 2*z0cut (extra margin; these stubs cannot reach the disk anyway).
    //               kept unchanged so that the prompt tables are not modified
    //  - displaced: minimal condition |z| > z0cut + dz/2 (a larger margin would remove tracks reaching the disk);
    //               projections that are too large are rejected by the rmaxdisk check below
    if (!displaced && std::abs(z) < 2.0 * z0cut)
      return -1;
    if (displaced && std::abs(z) <= z0cut + 0.5 * dz)  // all 8 denominators are positive
      return -1;

    double zmean = settings_.zmean(layerdisk - N_LAYER);
    if (z < 0.0)
      zmean = -zmean;

    double r1 = (r + 0.5 * dr) * (zmean + z0cut) / (z + 0.5 * dz + z0cut);
    double r2 = (r - 0.5 * dr) * (zmean - z0cut) / (z + 0.5 * dz - z0cut);
    double r3 = (r + 0.5 * dr) * (zmean + z0cut) / (z - 0.5 * dz + z0cut);
    double r4 = (r - 0.5 * dr) * (zmean - z0cut) / (z - 0.5 * dz - z0cut);
    double r5 = (r + 0.5 * dr) * (zmean - z0cut) / (z + 0.5 * dz - z0cut);
    double r6 = (r - 0.5 * dr) * (zmean + z0cut) / (z + 0.5 * dz + z0cut);
    double r7 = (r + 0.5 * dr) * (zmean - z0cut) / (z - 0.5 * dz - z0cut);
    double r8 = (r - 0.5 * dr) * (zmean + z0cut) / (z - 0.5 * dz + z0cut);

    double rmin = std::min({r1, r2, r3, r4, r5, r6, r7, r8});
    double rmax = std::max({r1, r2, r3, r4, r5, r6, r7, r8});

    int NBINS = settings_.NLONGVMBINS() * settings_.NLONGVMBINS() / 2;

    double rmindisk = settings_.rmindiskvm();
    double rmaxdisk = settings_.rmaxdiskvm();

    if (iseed == Seed::L1D1)
      rmaxdisk = settings_.rmaxdiskl1overlapvm();
    if (iseed == Seed::L2D1)
      rmindisk = settings_.rmindiskl2overlapvm();
    if (iseed == Seed::L2L3D1)
      rmaxdisk = settings_.rmaxdisk();

    if (rmin > rmaxdisk)
      return -1;
    if (rmax > rmaxdisk)
      rmax = rmaxdisk;

    if (rmax < rmindisk)
      return -1;
    if (rmin < rmindisk)
      rmin = rmindisk;

    int rbin1 = NBINS * (rmin - settings_.rmindiskvm()) / (settings_.rmaxdiskvm() - settings_.rmindiskvm());
    int rbin2 = NBINS * (rmax - settings_.rmindiskvm()) / (settings_.rmaxdiskvm() - settings_.rmindiskvm());

    if (iseed == Seed::L2L3D1) {
      double rminspec = settings_.rmindiskl2overlapvm();
      rbin1 = NBINS * (rmin - rminspec) / (settings_.rmaxdisk() - rminspec);
      rbin2 = NBINS * (rmax - rminspec) / (settings_.rmaxdisk() - rminspec);
    }

    if (rbin2 >= NBINS)
      rbin2 = NBINS - 1;
    if (rbin1 < 0)
      rbin1 = 0;

    // This is a 9 bit word:
    // xxx|yy|z|rrr
    // xxx is the delta r window
    // yy is the r bin yy is three bits for overlaps
    // z is flag to look in next bin
    // rrr fine r bin
    // NOTE : this encoding is not efficient z is one if xxx+rrr is greater than 8
    //        and xxx is only 1,2, or 3
    //        should also reject xxx=0 as this means projection is outside range

    bool overlap = iseed == Seed::L1D1 || iseed == Seed::L2D1 || iseed == Seed::L2L3D1;

    int value = rbin1 / 8;
    if (overlap) {
      if (z < 0.0)
        value += 4;
    }
    value *= 2;
    if (rbin2 / 8 - rbin1 / 8 > 0)
      value += 1;
    value *= 8;
    value += (rbin1 & 7);
    assert(value / 8 < 15);
    int deltar = rbin2 - rbin1;
    if (deltar > 7)
      deltar = 7;
    if (overlap) {
      value += (deltar << 7);
    } else {
      value += (deltar << 6);
    }

    return value;
  }
}

// Builds the "inner from pair" LUT used by TrackletProcessorDisplaced.
// For a given middle stub r/z values and a given outer-stub r/z bin, it returns the r/z window
// in the inner layer where the third stub of the triplet is expected.
// Compared to the innerThirdTable_ (which only uses the middle stub), knowing the outer stub
// fixes the slope of the track in r-z, so the inner window is narrower.
// Table layout:
//   index = (mzbin << (rbits_middle + nbits_outer)) + (mrbin << nbits_outer) + outbin
//   with nbits_outer = nbitsrzbin_out + NFINERZBITS
//   -> loops below are ordered mzbin (slowest), mrbin, outbin (fastest).
//
// Middle stub axes: the same (z, r) grid as the other VMR tables (vmrlutzbits / vmrlutrbits),
//   i.e. the indexz / indexr computed from the middle stub in the TPD.
//   - middle stub in layer: z in [-zlength, zlength], r in rmean +- drmax.
//   - middle stub in disk : r in [0, rmaxdisk], z in zmean +- dzmax; for 2S modules the r index is the
//     ring/module-half index, so the tabulated ring radii are used instead, as in initVMRTable.
//
// Outer stub axis: a 1D coordinate at the "coarse+fine" VM-bin resolution that is
//   available at the call site (irz_out = start_out*8 + fine bin, from innerTable_), NOT the
//   fine vmrlutzbits/vmrlutrbits grid:
//   - outer stub in layer: z is the binned coordinate, range [-zlength, zlength]
//   - outer stub in disk : r is the binned coordinate, range [rmindiskvm, rmaxdiskvm]
//   The other coordinate is not known from irz_out, so it is taken at the centre of the
//   layer/disk with its full extent as uncertainty (dr = 2*drmax or dz = 2*dzmax).
//
// The table will be defined by getVMRLookupTriplet() and has the same
// encoding as getVMRLookup: first fine bin | next flag | first coarse bin | fine width

void TrackletLUT::initVMRTableTripletCoarse(
    unsigned int layerdisk_middle, unsigned int layerdisk_outer, VMRTableType type, int region, bool combined) {
  unsigned int zbits_middle = settings_.vmrlutzbits(layerdisk_middle);
  unsigned int rbits_middle = settings_.vmrlutrbits(layerdisk_middle);
  unsigned int rbins_middle = (1 << rbits_middle);
  unsigned int zbins_middle = (1 << zbits_middle);

  // Outer stub is addressed at the coarse resolution actually available at the
  // call site in TrackletProcessorDisplaced::execute() -- the same VM-bin scale
  // as "irz_out" (built from the innerTable_ projection), not the fine
  // vmrlutzbits/vmrlutrbits grid.
  unsigned int nbitsrzbin_out = N_RZBITS;
  bool isD1D2L2 = (layerdisk_middle == LayerDisk::D1 && layerdisk_outer == LayerDisk::D2);
  if (isD1D2L2)
    nbitsrzbin_out--;  // matches the D1D2L2 adjustment in TrackletProcessorDisplaced::execute
  unsigned int outerbins_coarse = (1 << nbitsrzbin_out) * (1 << NFINERZBITS);

  double zmin_m, zmax_m, rmin_m, rmax_m;
  if (layerdisk_middle < N_LAYER) {
    zmin_m = -settings_.zlength();
    zmax_m = settings_.zlength();
    rmin_m = settings_.rmean(layerdisk_middle) - settings_.drmax();
    rmax_m = settings_.rmean(layerdisk_middle) + settings_.drmax();
  } else {
    rmin_m = 0;
    rmax_m = settings_.rmaxdisk();
    zmin_m = settings_.zmean(layerdisk_middle - N_LAYER) - settings_.dzmax();
    zmax_m = settings_.zmean(layerdisk_middle - N_LAYER) + settings_.dzmax();
  }

  bool outerIsDisk = layerdisk_outer >= N_LAYER;
  double zmin_o = 0, zmax_o = 0, rmin_o = 0, rmax_o = 0;  // the binned coordinate's full range
  double other_lo = 0, other_hi = 0;                      // the orthogonal, unbinned coordinate
  if (!outerIsDisk) {
    zmin_o = -settings_.zlength();
    zmax_o = settings_.zlength();
    other_lo = settings_.rmean(layerdisk_outer) - settings_.drmax();
    other_hi = settings_.rmean(layerdisk_outer) + settings_.drmax();
  } else {
    // irz_out in the TPD comes from innerTable_ -> getVMRLookup (disk branch), whose
    // NLONGVMBINS^2/2 bins span [rmindiskvm, rmaxdiskvm], not [0, rmaxdisk]
    rmin_o = settings_.rmindiskvm();
    rmax_o = settings_.rmaxdiskvm();
    other_lo = settings_.zmean(layerdisk_outer - N_LAYER) - settings_.dzmax();
    other_hi = settings_.zmean(layerdisk_outer - N_LAYER) + settings_.dzmax();
  }

  double dr_m = (rmax_m - rmin_m) / rbins_middle;
  double dz_m = (zmax_m - zmin_m) / zbins_middle;
  double dz_o_coarse = (zmax_o - zmin_o) / outerbins_coarse;  // only meaningful if !outerIsDisk
  double dr_o_coarse = (rmax_o - rmin_o) / outerbins_coarse;  // only meaningful if outerIsDisk

  for (unsigned int mzbin = 0; mzbin < zbins_middle; mzbin++) {
    for (unsigned int mrbin = 0; mrbin < rbins_middle; mrbin++) {
      double r_m = rmin_m + (mrbin + 0.5) * dr_m;
      double z_m = zmin_m + (mzbin + 0.5) * dz_m;

      // 2S disk stubs: indexr in the TPD is the ring/module index, not a radius.
      // same as in initVMRtable
      constexpr unsigned int NRING = 5;  // number of 2S rings in disks (x2 for the two module halves)
      if (layerdisk_middle >= N_LAYER && mrbin < 2 * NRING) {
        r_m = (layerdisk_middle < N_LAYER + 2) ? settings_.rDSSinner(mrbin) : settings_.rDSSouter(mrbin);
      }

      for (unsigned int outbin = 0; outbin < outerbins_coarse; outbin++) {
        double r_o, z_o, dr_o, dz_o;
        if (!outerIsDisk) {
          z_o = zmin_o + (outbin + 0.5) * dz_o_coarse;
          dz_o = dz_o_coarse;
          r_o = 0.5 * (other_lo + other_hi);
          dr_o = other_hi - other_lo;  // full r extent of the layer, unbinned
        } else {
          r_o = rmin_o + (outbin + 0.5) * dr_o_coarse;
          dr_o = dr_o_coarse;
          z_o = 0.5 * (other_lo + other_hi);
          dz_o = other_hi - other_lo;  // full z extent of the disk, unbinned
        }

        if (type == VMRTableType::innerfrompair) {
          if (layerdisk_middle == LayerDisk::L3 && layerdisk_outer == LayerDisk::L4)
            table_.push_back(
                getVMRLookupTriplet(LayerDisk::L2, z_o, r_o, dz_o, dr_o, z_m, r_m, dz_m, dr_m, Seed::L3L4L2));
          if (layerdisk_middle == LayerDisk::L5 && layerdisk_outer == LayerDisk::L6)
            table_.push_back(
                getVMRLookupTriplet(LayerDisk::L4, z_o, r_o, dz_o, dr_o, z_m, r_m, dz_m, dr_m, Seed::L5L6L4));
          if (layerdisk_middle == LayerDisk::L2 && layerdisk_outer == LayerDisk::L3)
            table_.push_back(
                getVMRLookupTriplet(LayerDisk::D1, z_o, r_o, dz_o, dr_o, z_m, r_m, dz_m, dr_m, Seed::L2L3D1));
          if (isD1D2L2)
            table_.push_back(
                getVMRLookupTriplet(LayerDisk::L2, z_o, r_o, dz_o, dr_o, z_m, r_m, dz_m, dr_m, Seed::D1D2L2));
        }
      }
    }
  }
}

// Inner r/z window from a (middle, outer) stub pair. Only used for triplet seeds.
// The outer and middle stubs are given as cells (centre +/- half-width in r and z).
// For each corner combinations, a straight r-z line through the outer and middle points is extrapolated
// to the inner layer. The min/max over the corners gives the window, which is converted to VM bins:
//   - layer: NLONGVMBINS^2 z bins over [-zlength, zlength]
//   - disk : NLONGVMBINS^2/2 r bins over [rmindiskvm, rmaxdiskvm];
//            L2L3D1 uses [rmindiskl2overlapvm, rmaxdisk] and adds a z-sign bit
// The result uses the same encoding as getVMRLookup.
int TrackletLUT::getVMRLookupTriplet(unsigned int layerdisk_inner,
                                     double z_outer,
                                     double r_outer,
                                     double dz_outer,
                                     double dr_outer,
                                     double z_middle,
                                     double r_middle,
                                     double dz_middle,
                                     double dr_middle,
                                     int iseed) const {
  double outer_radius_minus = r_outer - 0.5 * dr_outer;
  double outer_radius_plus = r_outer + 0.5 * dr_outer;
  double outer_z_minus = z_outer - 0.5 * dz_outer;
  double outer_z_plus = z_outer + 0.5 * dz_outer;

  double middle_radius_minus = r_middle - 0.5 * dr_middle;
  double middle_radius_plus = r_middle + 0.5 * dr_middle;
  double middle_z_minus = z_middle - 0.5 * dz_middle;
  double middle_z_plus = z_middle + 0.5 * dz_middle;

  if (layerdisk_inner < N_LAYER) {
    double rmean = settings_.rmean(layerdisk_inner);

    double z1 = Calc_proj_z_from_pair(rmean, outer_radius_minus, outer_z_minus, middle_radius_minus, middle_z_minus);
    double z2 = Calc_proj_z_from_pair(rmean, outer_radius_plus, outer_z_minus, middle_radius_minus, middle_z_minus);
    double z3 = Calc_proj_z_from_pair(rmean, outer_radius_minus, outer_z_plus, middle_radius_minus, middle_z_minus);
    double z4 = Calc_proj_z_from_pair(rmean, outer_radius_plus, outer_z_plus, middle_radius_minus, middle_z_minus);
    double z5 = Calc_proj_z_from_pair(rmean, outer_radius_minus, outer_z_minus, middle_radius_plus, middle_z_minus);
    double z6 = Calc_proj_z_from_pair(rmean, outer_radius_plus, outer_z_minus, middle_radius_plus, middle_z_minus);
    double z7 = Calc_proj_z_from_pair(rmean, outer_radius_minus, outer_z_plus, middle_radius_plus, middle_z_minus);
    double z8 = Calc_proj_z_from_pair(rmean, outer_radius_plus, outer_z_plus, middle_radius_plus, middle_z_minus);
    double z9 = Calc_proj_z_from_pair(rmean, outer_radius_minus, outer_z_minus, middle_radius_minus, middle_z_plus);
    double z10 = Calc_proj_z_from_pair(rmean, outer_radius_plus, outer_z_minus, middle_radius_minus, middle_z_plus);
    double z11 = Calc_proj_z_from_pair(rmean, outer_radius_minus, outer_z_plus, middle_radius_minus, middle_z_plus);
    double z12 = Calc_proj_z_from_pair(rmean, outer_radius_plus, outer_z_plus, middle_radius_minus, middle_z_plus);
    double z13 = Calc_proj_z_from_pair(rmean, outer_radius_minus, outer_z_minus, middle_radius_plus, middle_z_plus);
    double z14 = Calc_proj_z_from_pair(rmean, outer_radius_plus, outer_z_minus, middle_radius_plus, middle_z_plus);
    double z15 = Calc_proj_z_from_pair(rmean, outer_radius_minus, outer_z_plus, middle_radius_plus, middle_z_plus);
    double z16 = Calc_proj_z_from_pair(rmean, outer_radius_plus, outer_z_plus, middle_radius_plus, middle_z_plus);

    double zmin = minIgnoreSentinel({z1, z2, z3, z4, z5, z6, z7, z8, z9, z10, z11, z12, z13, z14, z15, z16});
    double zmax = maxIgnoreSentinel({z1, z2, z3, z4, z5, z6, z7, z8, z9, z10, z11, z12, z13, z14, z15, z16});

    int NBINS = settings_.NLONGVMBINS() * settings_.NLONGVMBINS();
    int zbin1 = NBINS * (zmin + settings_.zlength()) / (2 * settings_.zlength());
    int zbin2 = NBINS * (zmax + settings_.zlength()) / (2 * settings_.zlength());

    if (zbin1 >= NBINS)
      return -1;
    if (zbin2 < 0)
      return -1;

    if (zbin2 >= NBINS)
      zbin2 = NBINS - 1;
    if (zbin1 < 0) {
      zbin1 = 0;
    }

    // the encoding below can only describe a window over at most 2 coarse bins (one "next" flag).
    // A wider window cannot be represented: return -1, which the TPD treats as "no constraint".
    if (zbin2 / 8 - zbin1 / 8 > 1)
      return -1;

    // This is a 10 bit word:
    // xxx|yyy|z|rrr
    // xxx is the delta z window
    // yyy is the z bin
    // z is flag to look in next bin
    // rrr first fine z bin
    // NOTE : this encoding is not efficient z is one if xxx+rrr is greater than 8
    //        and xxx is only 1,2, or 3
    //        should also reject xxx=0 as this means projection is outside range

    int value = zbin1 / 8;  //right shift by 3
    value *= 2;
    if (zbin2 / 8 - zbin1 / 8 > 0)
      value += 1;
    value *= 8;  // left shift by 3 (equivalent of  value << 3 )
    value += (zbin1 & 7);
    assert(value / 8 < 15);
    int deltaz = zbin2 - zbin1;
    if (deltaz > 7) {
      deltaz = 7;
    }
    assert(deltaz < 8);
    value += (deltaz << 7);

    return value;

  } else {
    double zmean = settings_.zmean(layerdisk_inner - N_LAYER);
    if (z_middle < 0.0)
      zmean = -zmean;

    double r1 = Calc_proj_r_from_pair(zmean, outer_radius_minus, outer_z_minus, middle_radius_minus, middle_z_minus);
    double r2 = Calc_proj_r_from_pair(zmean, outer_radius_plus, outer_z_minus, middle_radius_minus, middle_z_minus);
    double r3 = Calc_proj_r_from_pair(zmean, outer_radius_minus, outer_z_plus, middle_radius_minus, middle_z_minus);
    double r4 = Calc_proj_r_from_pair(zmean, outer_radius_plus, outer_z_plus, middle_radius_minus, middle_z_minus);
    double r5 = Calc_proj_r_from_pair(zmean, outer_radius_minus, outer_z_minus, middle_radius_plus, middle_z_minus);
    double r6 = Calc_proj_r_from_pair(zmean, outer_radius_plus, outer_z_minus, middle_radius_plus, middle_z_minus);
    double r7 = Calc_proj_r_from_pair(zmean, outer_radius_minus, outer_z_plus, middle_radius_plus, middle_z_minus);
    double r8 = Calc_proj_r_from_pair(zmean, outer_radius_plus, outer_z_plus, middle_radius_plus, middle_z_minus);
    double r9 = Calc_proj_r_from_pair(zmean, outer_radius_minus, outer_z_minus, middle_radius_minus, middle_z_plus);
    double r10 = Calc_proj_r_from_pair(zmean, outer_radius_plus, outer_z_minus, middle_radius_minus, middle_z_plus);
    double r11 = Calc_proj_r_from_pair(zmean, outer_radius_minus, outer_z_plus, middle_radius_minus, middle_z_plus);
    double r12 = Calc_proj_r_from_pair(zmean, outer_radius_plus, outer_z_plus, middle_radius_minus, middle_z_plus);
    double r13 = Calc_proj_r_from_pair(zmean, outer_radius_minus, outer_z_minus, middle_radius_plus, middle_z_plus);
    double r14 = Calc_proj_r_from_pair(zmean, outer_radius_plus, outer_z_minus, middle_radius_plus, middle_z_plus);
    double r15 = Calc_proj_r_from_pair(zmean, outer_radius_minus, outer_z_plus, middle_radius_plus, middle_z_plus);
    double r16 = Calc_proj_r_from_pair(zmean, outer_radius_plus, outer_z_plus, middle_radius_plus, middle_z_plus);

    double rmin = std::min({r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15, r16});
    double rmax = std::max({r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15, r16});

    int NBINS = settings_.NLONGVMBINS() * settings_.NLONGVMBINS() / 2;

    double rmindisk = settings_.rmindiskvm();
    double rmaxdisk = settings_.rmaxdiskvm();

    if (iseed == Seed::L2L3D1)
      rmaxdisk = settings_.rmaxdisk();

    if (rmin > rmaxdisk)
      return -1;
    if (rmax > rmaxdisk)
      rmax = rmaxdisk;

    if (rmax < rmindisk)
      return -1;
    if (rmin < rmindisk)
      rmin = rmindisk;

    int rbin1 = NBINS * (rmin - settings_.rmindiskvm()) / (settings_.rmaxdiskvm() - settings_.rmindiskvm());
    int rbin2 = NBINS * (rmax - settings_.rmindiskvm()) / (settings_.rmaxdiskvm() - settings_.rmindiskvm());

    if (iseed == Seed::L2L3D1) {
      double rminspec = settings_.rmindiskl2overlapvm();
      rbin1 = NBINS * (rmin - settings_.rmindiskl2overlapvm()) / (settings_.rmaxdisk() - rminspec);
      rbin2 = NBINS * (rmax - settings_.rmindiskl2overlapvm()) / (settings_.rmaxdisk() - rminspec);
    }

    if (rbin2 >= NBINS)
      rbin2 = NBINS - 1;
    if (rbin1 < 0)
      rbin1 = 0;

    // at most 2 coarse bins can be encoded (see layer branch): too wide -> no constraint
    if (rbin2 / 8 - rbin1 / 8 > 1)
      return -1;

    // This is a 9 bit word:
    // xxx|yy|z|rrr
    // xxx is the delta r window
    // yy is the r bin yy is three bits for overlaps
    // z is flag to look in next bin
    // rrr fine r bin
    // NOTE : this encoding is not efficient z is one if xxx+rrr is greater than 8
    //        and xxx is only 1,2, or 3
    //        should also reject xxx=0 as this means projection is outside range

    bool overlap = iseed == Seed::L2L3D1;

    int value = rbin1 / 8;
    if (overlap) {
      if (z_middle < 0.0)
        value += 4;
    }
    value *= 2;
    if (rbin2 / 8 - rbin1 / 8 > 0)
      value += 1;
    value *= 8;
    value += (rbin1 & 7);
    assert(value / 8 < 15);
    int deltar = rbin2 - rbin1;
    if (deltar > 7)
      deltar = 7;
    if (overlap) {
      value += (deltar << 7);
    } else {
      value += (deltar << 6);
    }

    return value;
  }
}

// Straight-line r-z extrapolation of a (middle, outer) stub pair to the inner layer radius.
// The line through (r_outer, z_outer) and (r_middle, z_middle) is extended back to r = 0 to get z0.
// If |z0| > disp_z0cut the pair can't come from the luminous region: return -999
double TrackletLUT::Calc_proj_z_from_pair(
    double r_inner, double r_outer, double z_outer, double r_middle, double z_middle) const {
  double slope = (z_middle - z_outer) / (r_middle - r_outer);
  double z0 = z_middle - r_middle * slope;  // traj's z value at r = 0
  // Constrain the extrapolated z0 to the allowed luminous region
  if (std::abs(z0) > settings_.disp_z0cut())
    return -999.;

  double z_inner = z0 + r_inner * slope;
  return z_inner;
}

// Straight-line r-z extrapolation of a (middle, outer) stub pair to the inner disk z.
double TrackletLUT::Calc_proj_r_from_pair(
    double z_inner, double r_outer, double z_outer, double r_middle, double z_middle) const {
  double r_inner = (z_inner - z_outer) * (r_middle - r_outer) / (z_middle - z_outer) + r_outer;
  return r_inner;
}

// Pair phi + bend window
// NB: currently works only for the barrel seeds (L3L4L2, L5L6L4)
// Inputs are the middle-outer pair, described by phi_outer-phi_middle (idphi_out) AND the middle and outer bends.
// For each d0, each of the three measurements gives an rinv interval:
//   - dphi_out within the bin edges +-1.5 fine bins (as in initTPlut)
//   - middle bend within its bend window, outer bend within its bend window (windows as in initTPlut, scaled by bendfac)

// The three intervals are intersected (and clipped to |rinv| < rinvmaxDisplaced). From the surviving tracks:
//   - the allowed dphi_in range (fine-phi units, +-1.5 bins + margin)  -> inner memory skip and per-stub phi cut
//   - the allowed inner bend codes (mask)                              -> per-stub bend cut
//
// index = (idphi_out << (nbendbits_middle + nbendbits_outer)) + (middlebend << nbendbits_outer) + outerbend
// value = (innerbendmask << (2*nbitsfinephiinnerdiff)) + ((lo + half) << nbitsfinephiinnerdiff) + (hi + half)
//         half = 1 << (nbitsfinephiinnerdiff - 1); -1 if no track is compatible (reject the outer stub)
void TrackletLUT::initPairPhiBendWindow(unsigned int iSeed,
                                        unsigned int layerdisk_middle,
                                        unsigned int layerdisk_outer,
                                        unsigned int layerdisk_inner,
                                        unsigned int nbitsfinephiouterdiff,
                                        unsigned int nbitsfinephiinnerdiff,
                                        unsigned int iTP,
                                        double d0max,
                                        int margin,
                                        double bendfac) {
  assert(iSeed == Seed::L3L4L2 || iSeed == Seed::L5L6L4);
  int nfinephibins =
      settings_.nallstubs(layerdisk_outer) * settings_.nvmte(1, iSeed) * (1 << settings_.nfinephi(1, iSeed));
  double dfinephi = settings_.dphisectorHG() / nfinephibins;

  // 0 = middle, 1 = outer, 2 = inner
  const unsigned int layers[3] = {layerdisk_middle, layerdisk_outer, layerdisk_inner};
  double layer_radius[3];
  double pitch[3];
  unsigned int nbendbits[3];
  std::vector<std::array<double, 2>> bend_cuts[3];  // (mid, half-width) per encoded bend

  double z0 = settings_.disp_z0cut();
  // only use the outer layer to find tan_max, as it would be necessary and if we use inner layer we would be looser
  // but remove the seed later
  double tan_max = tan_theta(settings_.rmean(layerdisk_outer), settings_.zlength(), z0, true);
  std::array<double, 2> tan_range = {{0, tan_max}};

  for (int i = 0; i < 3; i++) {
    unsigned int layer_id = layers[i];
    bool isPS = layer_id < N_PSLAYER;
    nbendbits[i] = isPS ? N_BENDBITS_PS : N_BENDBITS_2S;
    layer_radius[i] = settings_.rmean(layer_id);
    pitch[i] = (layer_radius[i] < settings_.rcrit()) ? settings_.stripPitch(true) : settings_.stripPitch(false);
    bool isOrig = (i == 0);  // middle stub is "orig", as in initTPlut
    // bend window for each encoded bend value: either computed from the sensor modules
    // in the tan(theta) range, or taken from the static Settings tables
    if (settings_.useCalcBendCuts) {
      std::vector<const trackerDTC::SensorModule*> sm = getSensorModules(layer_id, isPS, true, tan_range);
      bend_cuts[i] = getBendCut(layer_id, sm, isPS, settings_.bendcutTE(iSeed, isOrig));
    } else {
      for (int ibend = 0; ibend < (1 << nbendbits[i]); ibend++)
        bend_cuts[i].push_back(
            {{settings_.benddecode(ibend, layer_id, isPS), settings_.bendcutte(ibend, layer_id, isPS)}});
    }
  }

  // phi(r) of a displaced track, same expansion as TrackletProcessorDisplaced::compute_phi
  auto phi_of_r = [](double r, double rinv, double d0) {
    double a = -r * rinv / 2. + d0 / r;
    return a + d0 * d0 * rinv / (2. * r) - d0 * r * rinv * rinv / 2. + a * a * a / 6.;
  };
  // expected bend at radius r: local curvature rinv_eff = -2 dphi/dr (same convention as initTPlut)
  auto bend_at = [&](int i, double rinv, double d0) {
    double r = layer_radius[i];
    double rinv_eff = rinv + 2.0 * d0 / (r * r);
    return bendstrip(r, rinv_eff, pitch[i], settings_.sensorSpacing2S());
  };
  // phi differences wrt the middle stub, as measured in the TEU (phi0 cancels)
  auto dphiout = [&](double rinv, double d0) {
    return phi_of_r(layer_radius[1], rinv, d0) - phi_of_r(layer_radius[0], rinv, d0);
  };
  auto dphiin = [&](double rinv, double d0) {
    return phi_of_r(layer_radius[2], rinv, d0) - phi_of_r(layer_radius[0], rinv, d0);
  };

  // given a deltaPhi value and a d0 value, gives sub-interval of allowed rinv values within [-rinvcut, rinvcut] range
  // TEU only sees encoded values of idphi_out and middle/outer/inner bends, so:
  //  first: for each possible encoded value of each measurement, find which tracks (rinv, d0) agree with it
  //  second: for each combination (idphi_out, middle_bend, outer_bend), keep the tracks that agree with all three,
  //          and store window from those tracks land on the inner layer (dphi_in window + allowed inner bends).
  // Returns false if no rinv value is compatible.
  const double rinvcut = settings_.rinvmaxDisplaced();
  constexpr int nrinvscan = 1001;                       // number of rinv scan points in [-rinvcut, rinvcut]
  constexpr int nd0 = 101;                              // number of d0 scan points in [-d0max, d0max]
  const double deltaphi = 1.5;                          // tolerance on dphi, in fine-phi bins (as in initTPlut)
  const int nout = 1 << nbitsfinephiouterdiff;          // number of idphi_out codes
  const int halfin = 1 << (nbitsfinephiinnerdiff - 1);  // offset to store signed dphi_in as unsigned
  const int nb_mid = nbendbits[0], nb_out = nbendbits[1], nb_inn = nbendbits[2];

  // vectors to hold predicted dphi_out and middle/outer bends vs rinv, for the current d0
  std::vector<double> gphi(nrinvscan), gbm(nrinvscan), gbo(nrinvscan);

  // allowed rinv interval [lo, hi] for each encoded value and each d0 ([1, -1] = no allowed rinv):
  auto empty = std::array<double, 2>{{1., -1.}};
  std::vector<std::vector<std::array<double, 2>>> int_phi(nout, std::vector<std::array<double, 2>>(nd0, empty));
  std::vector<std::vector<std::array<double, 2>>> int_bm(1 << nb_mid, std::vector<std::array<double, 2>>(nd0, empty));
  std::vector<std::vector<std::array<double, 2>>> int_bo(1 << nb_out, std::vector<std::array<double, 2>>(nd0, empty));

  // step 1: rinv interval allowed by each single measurement
  for (int id0 = 0; id0 < nd0; id0++) {
    double d0 = -d0max + 2. * d0max * id0 / (nd0 - 1);

    // predictions only depend on (rinv, d0), not on the measured values: compute once per d0
    for (int irinv = 0; irinv < nrinvscan; irinv++) {
      double rinv = -rinvcut + 2. * rinvcut * irinv / (nrinvscan - 1);
      gphi[irinv] = dphiout(rinv, d0);
      gbm[irinv] = bend_at(0, rinv, d0);
      gbo[irinv] = bend_at(1, rinv, d0);
    }

    // idphi_out: stored as two's complement (as in the TEU), so convert back to a signed bin first.
    // A track agrees if its predicted dphi_out is within this bin +- deltaphi bins.
    for (int iphibin = 0; iphibin < nout; iphibin++) {
      int iphidiff = (iphibin >= nout / 2) ? iphibin - nout : iphibin;
      double e0 = (iphidiff - deltaphi) * dfinephi;
      double e1 = (iphidiff + deltaphi) * dfinephi;
      double lo, hi;
      if (getRinvRange(gphi, e0, e1, rinvcut, lo, hi))
        int_phi[iphibin][id0] = {{lo, hi}};
    }
    // middle bend: a track agrees if its predicted bend is inside the bend window of this encoded bend
    for (int ib = 0; ib < (1 << nb_mid); ib++) {
      double mid = bend_cuts[0][ib][0];
      double cut = bend_cuts[0][ib][1] * bendfac;
      double lo, hi;
      if (getRinvRange(gbm, mid - cut, mid + cut, rinvcut, lo, hi))
        int_bm[ib][id0] = {{lo, hi}};
    }
    // outer bend: same as middle bend, for the outer layer
    for (int ib = 0; ib < (1 << nb_out); ib++) {
      double mid = bend_cuts[1][ib][0];
      double cut = bend_cuts[1][ib][1] * bendfac;
      double lo, hi;
      if (getRinvRange(gbo, mid - cut, mid + cut, rinvcut, lo, hi))
        int_bo[ib][id0] = {{lo, hi}};
    }
  }

  table_.clear();
  table_.reserve(nout << (nb_mid + nb_out));

  // step 2: create one table entry per (idphi_out, middle bend, outer bend)
  // for each (idphi_out, middle bend, outer bend) build the inner window
  // loop order defines the index layout: idphi_out, middle bend, outer bend
  for (int iphibin = 0; iphibin < nout; iphibin++) {
    for (int bm = 0; bm < (1 << nb_mid); bm++) {
      for (int bo = 0; bo < (1 << nb_out); bo++) {
        double dpimin = 20., dpimax = -20.;
        double bimin = 1e9, bimax = -1e9;
        bool found = false;

        for (int id0 = 0; id0 < nd0; id0++) {
          double d0 = -d0max + 2. * d0max * id0 / (nd0 - 1);
          // rinv compatible with ALL three measurements at this d0 = intersection of the three intervals
          double lo = std::max({int_phi[iphibin][id0][0], int_bm[bm][id0][0], int_bo[bo][id0][0]});
          double hi = std::min({int_phi[iphibin][id0][1], int_bm[bm][id0][1], int_bo[bo][id0][1]});
          if (lo > hi)  // empty: no track with this d0 fits the pair
            continue;
          found = true;
          // where these tracks land on the inner layer: lo, hi give the full range of rinv.
          for (double rinv : {lo, hi}) {
            double dpi = dphiin(rinv, d0);
            double bi = bend_at(2, rinv, d0);
            dpimin = std::min(dpimin, dpi);
            dpimax = std::max(dpimax, dpi);
            bimin = std::min(bimin, bi);
            bimax = std::max(bimax, bi);
          }
        }

        if (!found) {
          table_.push_back(-1);
          continue;
        }

        // dphi_in window in fine-phi bins: widen by deltaphi and margin, then clip to the signed range
        // that fits in nbitsfinephiinnerdiff bits
        int ilo = static_cast<int>(std::floor(dpimin / dfinephi - deltaphi)) - margin;
        int ihi = static_cast<int>(std::ceil(dpimax / dfinephi + deltaphi)) + margin;
        ilo = std::max(ilo, -halfin);
        ihi = std::min(ihi, halfin - 1);

        int mask = 0;
        for (int ib = 0; ib < (1 << nb_inn); ib++) {
          double mid = bend_cuts[2][ib][0], cut = bend_cuts[2][ib][1] * bendfac;
          if (mid + cut >= bimin && mid - cut <= bimax)
            mask |= (1 << ib);
        }

        if (ilo > ihi || mask == 0)
          table_.push_back(-1);
        else
          table_.push_back((mask << (2 * nbitsfinephiinnerdiff)) + ((ilo + halfin) << nbitsfinephiinnerdiff) +
                           (ihi + halfin));
      }
    }
  }

  positive_ = false;
  nbits_ = 2 * nbitsfinephiinnerdiff + nb_inn;
  char cTP = 'A' + iTP;

  name_ = "TP_" + TrackletConfigBuilder::LayerName(layerdisk_inner) +
          TrackletConfigBuilder::LayerName(layerdisk_middle) + TrackletConfigBuilder::LayerName(layerdisk_outer) + cTP +
          "_pairphibendwindow.tab";

  writeTable();
}

bool TrackletLUT::getRinvRange(
    const std::vector<double>& gvals, double tmin, double tmax, double rinvcut, double& lo, double& hi) const {
  // Keep the smallest and largest rinv on the grid for which g(rinv) is inside [tmin, tmax].
  // The range is widened by one grid step on each side to account for the scan granularity.
  const int nrinv = gvals.size();
  const double drinv = 2.0 * rinvcut / (nrinv - 1);

  double rinvmin = 1.0;
  double rinvmax = -1.0;
  for (int irinv = 0; irinv < nrinv; irinv++) {
    double rinv = -rinvcut + irinv * drinv;
    if (gvals[irinv] >= tmin && gvals[irinv] <= tmax) {
      if (rinv < rinvmin)
        rinvmin = rinv;
      if (rinv > rinvmax)
        rinvmax = rinv;
    }
  }
  if (rinvmin > rinvmax)
    return false;

  lo = std::max(rinvmin - drinv, -rinvcut);
  hi = std::min(rinvmax + drinv, rinvcut);
  return true;
}

void TrackletLUT::initPhiCorrTable(unsigned int layerdisk, unsigned int rbits) {
  bool psmodule = layerdisk < N_PSLAYER;

  unsigned int bendbits = psmodule ? N_BENDBITS_PS : N_BENDBITS_2S;

  unsigned int rbins = (1 << rbits);

  double rmean = settings_.rmean(layerdisk);
  double drmax = settings_.drmax();

  double dr = 2.0 * drmax / rbins;

  std::vector<std::array<double, 2>> bend_vals;

  if (settings_.useCalcBendCuts) {
    std::vector<const trackerDTC::SensorModule*> sm = getSensorModules(layerdisk, psmodule, false);
    bend_vals = getBendCut(layerdisk, sm, psmodule);

  } else {
    for (int ibend = 0; ibend < 1 << bendbits; ibend++) {
      bend_vals.push_back({{settings_.benddecode(ibend, layerdisk, layerdisk < N_PSLAYER), 0}});
    }
  }

  for (int ibend = 0; ibend < 1 << bendbits; ibend++) {
    for (unsigned int irbin = 0; irbin < rbins; irbin++) {
      double bend = -bend_vals[ibend][0];
      int value = getphiCorrValue(layerdisk, bend, irbin, rmean, dr, drmax);
      table_.push_back(value);
    }
  }

  name_ = "VMPhiCorrL" + std::to_string(layerdisk + 1) + ".tab";
  nbits_ = 14;
  positive_ = false;

  writeTable();
}

int TrackletLUT::getphiCorrValue(
    unsigned int layerdisk, double bend, unsigned int irbin, double rmean, double dr, double drmax) const {
  bool psmodule = layerdisk < N_PSLAYER;

  //for the rbin - calculate the distance to the nominal layer radius
  double Delta = (irbin + 0.5) * dr - drmax;

  //calculate the phi correction - this is a somewhat approximate formula
  double drnom = 0.18;  //This is the nominal module separation for which bend is referenced
  double dphi = (Delta / drnom) * bend * settings_.stripPitch(psmodule) / rmean;

  double kphi = psmodule ? settings_.kphi() : settings_.kphi1();

  int idphi = dphi / kphi;

  return idphi;
}

// Write LUT table.
void TrackletLUT::writeTable() const {
  if (name_.empty()) {
    return;
  }

  if (nbits_ == 0) {
    throw cms::Exception("LogicError") << "Error in " << __FILE__ << " nbits_ == 0 ";
  }

  if (!settings_.writeTable()) {
    return;
  }

  ofstream out = openfile(settings_.tablePath(), name_, __FILE__, __LINE__);

  out << "{" << endl;
  for (unsigned int i = 0; i < table_.size(); i++) {
    if (i != 0) {
      out << "," << endl;
    }

    int itable = table_[i];
    if (positive_) {
      if (table_[i] < 0) {
        itable = (1 << nbits_) - 1;
      }
    }

    out << itable;
  }
  out << endl << "};" << endl;
  out.close();

  string name = name_;

  name[name_.size() - 3] = 'd';
  name[name_.size() - 2] = 'a';
  name[name_.size() - 1] = 't';

  out = openfile(settings_.tablePath(), name, __FILE__, __LINE__);

  int width = (nbits_ + 3) / 4;

  for (unsigned int i = 0; i < table_.size(); i++) {
    int itable = table_[i];
    if (positive_) {
      if (table_[i] < 0) {
        itable = (1 << nbits_) - 1;
      }
    }

    out << uppercase << setfill('0') << setw(width) << hex << itable << dec << endl;
  }

  out.close();
}

int TrackletLUT::lookup(unsigned int index) const {
  if (index >= table_.size()) {
    throw cms::Exception("LogicError") << "Error in " << __FILE__ << " index >= size " << index << " " << table_.size()
                                       << " in " << name_;
  }
  assert(index < table_.size());
  return table_[index];
}

unsigned int TrackletLUT::ringId(const DetId& detId) const {
  // In barrel PS: Tilted module ring no. (Increasing 1 to 12 as |z| increases)
  // In barrel 2S: 0
  // In disk: Endcap module ring number (1-15) in endcap disks

  // See  https://github.com/cms-sw/cmssw/tree/master/Geometry/TrackerNumberingBuilder
  const bool barrel = detId.subdetId() == Phase2Tracker::Subdetector::Barrel;
  const TrackerTopology* trackerTopology = setup_->trackerTopology();
  const Phase2Tracker::BarrelModuleTilt type = trackerTopology->barrelTiltTypeP2(detId);
  bool tiltedBarrel = barrel && (type == Phase2Tracker::BarrelModuleTilt::tiltedZminus ||
                                 type == Phase2Tracker::BarrelModuleTilt::tiltedZplus);
  unsigned int ringId = 0;
  // Tilted module ring no. (Increasing 1 to 12 as |z| increases).
  if (tiltedBarrel) {
    ringId = trackerTopology->barrelRodP2(detId);
    if (type == Phase2Tracker::BarrelModuleTilt::tiltedZminus) {
      unsigned int layp1 = trackerTopology->layer(detId);
      unsigned int nTilted = setup_->numTiltedLayerRing(layp1);
      ringId = 1 + nTilted - ringId;
    }
  } else {
    ringId = barrel ? 0 : trackerTopology->endcapRingP2(detId);
  }
  return ringId;
}

double TrackletLUT::minIgnoreSentinel(std::initializer_list<double> values, double sentinel) const {
  double result = std::numeric_limits<double>::max();
  bool found = false;
  for (double v : values) {
    if (v != sentinel && v < result) {
      result = v;
      found = true;
    }
  }
  return found ? result : sentinel;
}

double TrackletLUT::maxIgnoreSentinel(std::initializer_list<double> values, double sentinel) const {
  double result = std::numeric_limits<double>::lowest();
  bool found = false;
  for (double v : values) {
    if (v != sentinel && v > result) {
      result = v;
      found = true;
    }
  }
  return found ? result : sentinel;
}
