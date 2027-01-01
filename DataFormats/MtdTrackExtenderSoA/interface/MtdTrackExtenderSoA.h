#ifndef DataFormats_MtdTrackExtenderSoA_interface_MtdTrackExtenderSoA_h
#define DataFormats_MtdTrackExtenderSoA_interface_MtdTrackExtenderSoA_h

#include "DataFormats/SoATemplate/interface/SoALayout.h"

namespace reco {

  // Result of the MTD track extension (TrackExtenderWithMTDPortable): one row per input track, in the order of the
  // input track collection.
  // Times in ns, lengths in cm. Defaults (no MTD time) follow the legacy TrackExtenderWithMTD:
  //   chi2 = -1, pathLength = -1, tmtd = 0, sigmatmtd = -1, tof = 0, sigmaTof = -1, t0 = 0, sigmat0 = -1,
  //   beta = 0, position = (0,0,0).
  GENERATE_SOA_LAYOUT(
      MtdTrackExtenderLayout,
      SOA_COLUMN(float, btlChi2),      // position chi2 of the chosen BTL hit
      SOA_COLUMN(float, btlTimeChi2),  // time chi2 of the chosen BTL hit
      SOA_COLUMN(float, etlChi2),      // best of the chosen ETL hits
      SOA_COLUMN(float, etlTimeChi2),
      SOA_COLUMN(int32_t, btlHit),   // index of the chosen hit in the input MTDTrackingDetSetVector data, -1 if none
      SOA_COLUMN(int32_t, etlHit1),  // inner ETL hit
      SOA_COLUMN(int32_t, etlHit2),  // outer ETL hit
      SOA_COLUMN(bool, timed),       // true if the track has an MTD time
      SOA_COLUMN(float, pathLength),
      SOA_COLUMN(float, tmtd),
      SOA_COLUMN(float, sigmatmtd),
      SOA_COLUMN(float, mtdPosX),
      SOA_COLUMN(float, mtdPosY),
      SOA_COLUMN(float, mtdPosZ),
      SOA_COLUMN(float, tofPi),
      SOA_COLUMN(float, tofK),
      SOA_COLUMN(float, tofP),
      SOA_COLUMN(float, sigmaTofPi),
      SOA_COLUMN(float, sigmaTofK),
      SOA_COLUMN(float, sigmaTofP),
      SOA_COLUMN(float, t0),
      SOA_COLUMN(float, sigmat0),
      SOA_COLUMN(float, beta),
      SOA_COLUMN(float, sigmaBeta))

  using MtdTrackExtenderSoA = MtdTrackExtenderLayout<>;
  using MtdTrackExtenderView = MtdTrackExtenderSoA::View;
  using MtdTrackExtenderConstView = MtdTrackExtenderSoA::ConstView;

}  // namespace reco

#endif
