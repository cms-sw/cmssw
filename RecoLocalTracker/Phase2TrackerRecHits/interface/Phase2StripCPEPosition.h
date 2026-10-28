#ifndef RecoLocalTracker_Phase2TrackerRecHits_interface_Phase2StripCPEPosition_h
#define RecoLocalTracker_Phase2TrackerRecHits_interface_Phase2StripCPEPosition_h

#include <cstdint>

#include "Geometry/TrackerGeometryBuilder/interface/RectangularPixelPhase2LocalCoordinate.h"

// The cluster position of Phase2StripCPE (RectangularPixelPhase2Topology::localX / localY) as constexpr functions for
// device code; testPhase2StripCPEPosition checks them against the topology.
namespace phase2StripCPE {

  // Per OT module: the RectangularPixelPhase2Topology constants used by localX and localY, and the Lorentz drift.
  struct ModuleParams {
    float pitchX;
    float pitchY;
    float bigPitchX;  // RectangularPixelPhase2Topology::pitchbigpixelX()
    float bigPitchY;
    float xOffset;  // RectangularPixelPhase2Topology::xoffset()
    float yOffset;
    int32_t rowsPerRoc;
    int32_t columnsPerRoc;
    int32_t bigPixelsPerRocX;  // RectangularPixelPhase2Topology::bigpixperrocX()
    int32_t bigPixelsPerRocY;
    bool bigPixelsOnTwoEdgesX;  // RectangularPixelPhase2Topology::twoedgesbigpixelX()
    bool bigPixelsOnTwoEdgesY;
    float coveredStrips;  // drift of the charge across the sensor thickness, in units of pitchX
  };

  struct LocalPosition {
    float x;
    float y;
  };

  // RectangularPixelPhase2Topology::localX
  constexpr float localX(ModuleParams const& params, float mpx) {
    return rectangularPixelPhase2Topology::localCoordinate(mpx,
                                                           params.rowsPerRoc,
                                                           params.xOffset,
                                                           params.pitchX,
                                                           params.bigPixelsPerRocX,
                                                           params.bigPitchX,
                                                           params.bigPixelsOnTwoEdgesX);
  }

  // RectangularPixelPhase2Topology::localY
  constexpr float localY(ModuleParams const& params, float mpy) {
    return rectangularPixelPhase2Topology::localCoordinate(mpy,
                                                           params.columnsPerRoc,
                                                           params.yOffset,
                                                           params.pitchY,
                                                           params.bigPixelsPerRocY,
                                                           params.bigPitchY,
                                                           params.bigPixelsOnTwoEdgesY);
  }

  // Phase2StripCPE::localParameters: the cluster centre (Phase2TrackerCluster1D::center()) shifted back by half the
  // Lorentz drift, and the middle of the column
  constexpr LocalPosition localPosition(ModuleParams const& params,
                                        uint32_t firstStrip,
                                        uint32_t column,
                                        uint16_t size) {
    const float center = float(firstStrip) + 0.5f * size;
    const float ix = center - 0.5f * params.coveredStrips;
    const float iy = float(column) + 0.5f;
    return {localX(params, ix), localY(params, iy)};
  }

}  // namespace phase2StripCPE

#endif  // RecoLocalTracker_Phase2TrackerRecHits_interface_Phase2StripCPEPosition_h
