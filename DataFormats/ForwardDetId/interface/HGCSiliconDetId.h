#ifndef DataFormats_ForwardDetId_HGCSiliconDetId_H
#define DataFormats_ForwardDetId_HGCSiliconDetId_H 1

#include <iosfwd>
#include <string>
#include <string_view>
#include "DataFormats/DetId/interface/DetId.h"
#include "DataFormats/ForwardDetId/interface/ForwardSubdetector.h"
#include "FWCore/Utilities/interface/Exception.h"

/* \brief description of the bit assigment
   [0:4]   u-coordinate of the cell (measured from the lower left
   [5:9]   v-coordinate of the cell  corner of the wafer)
   [10:13] abs(u) of the wafer (u-axis points along -x axis in +z endcap
           and along +x in -z endcap))
   [14:14] sign of u (0:+u; 1:-u) (u=0 is at the center of beam line)
   [15:18] abs(v) of the wafer (v-axis points 120-degree wrt u-axis)
   [19:19] sign of v (0:+v; 1:-v) (v=0 is at the center of beam line)
   [20:24] layer number 
   [25:25] z-side (0 for +z; 1 for -z)
   [26:27] Type (0 high density wafer with depltetion thickness of 120 mum
                 1 low density wafer with depletion thickness of 200 mum
                 2 low density wafer with depletion thickness of 300 mum
                 3 high density wafer with depletion thickness of 200 mum)
   [28:31] Detector type (HGCalEE or HGCalHSi)
*/
class HGCSiliconDetId : public DetId {
public:
  enum waferType { HGCalHD120 = 0, HGCalLD200 = 1, HGCalLD300 = 2, HGCalHD200 = 3 };
  static constexpr int32_t HGCalHighDensityN = 12;
  static constexpr int32_t HGCalLowDensityN = 8;
  static constexpr int32_t HGCalFineTrigger = 3;
  static constexpr int32_t HGCalCoarseTrigger = 2;
  static constexpr int32_t HGCal0Depletion = 120;
  static constexpr int32_t HGCal1Depletion = 200;
  static constexpr int32_t HGCal2Depletion = 300;

  /** Create a null cellid*/
  constexpr HGCSiliconDetId() : DetId() {}
  /** Create cellid from raw id (0=invalid tower id) */
  constexpr HGCSiliconDetId(uint32_t rawid) : DetId(rawid) {}
  /** Constructor from subdetector, zplus, layer, module, cell numbers */
  constexpr HGCSiliconDetId(DetId::Detector det,
                            int32_t zp,
                            int32_t type,
                            int32_t layer,
                            int32_t waferU,
                            int32_t waferV,
                            int32_t cellU,
                            int32_t cellV)
      : DetId(det, ForwardEmpty) {
    int32_t waferUabs(std::abs(waferU)), waferVabs(std::abs(waferV));
    int32_t waferUsign = (waferU >= 0) ? 0 : 1;
    int32_t waferVsign = (waferV >= 0) ? 0 : 1;
    int32_t zside = (zp < 0) ? 1 : 0;
    id_ |= (((cellU & kHGCalCellUMask) << kHGCalCellUOffset) | ((cellV & kHGCalCellVMask) << kHGCalCellVOffset) |
            ((waferUabs & kHGCalWaferUMask) << kHGCalWaferUOffset) |
            ((waferUsign & kHGCalWaferUSignMask) << kHGCalWaferUSignOffset) |
            ((waferVabs & kHGCalWaferVMask) << kHGCalWaferVOffset) |
            ((waferVsign & kHGCalWaferVSignMask) << kHGCalWaferVSignOffset) |
            ((layer & kHGCalLayerMask) << kHGCalLayerOffset) | ((zside & kHGCalZsideMask) << kHGCalZsideOffset) |
            ((type & kHGCalTypeMask) << kHGCalTypeOffset));
  }

  /** Constructor from a generic cell id */
  constexpr HGCSiliconDetId(const DetId& gen) {
    if (!gen.null()) {
      if ((gen.det() != HGCalEE) && (gen.det() != HGCalHSi)) {
        throw cms::Exception("Invalid DetId")
            << "Cannot initialize HGCSiliconDetId from " << std::hex << gen.rawId() << std::dec << " Det " << gen.det();
      }
    }
    id_ = gen.rawId();
  }

  /** Assignment from a generic cell id */
  constexpr HGCSiliconDetId& operator=(const DetId& gen) {
    if (!gen.null()) {
      if ((gen.det() != HGCalEE) && (gen.det() != HGCalHSi)) {
        throw cms::Exception("Invalid DetId")
            << "Cannot assign HGCSiliconDetId from " << std::hex << gen.rawId() << std::dec << " Det " << gen.det();
      }
    }
    id_ = gen.rawId();
    return (*this);
  }

  /** Converter for a geometry cell id */
  constexpr HGCSiliconDetId geometryCell() const {
    return HGCSiliconDetId(det(), zside(), 0, layer(), waferU(), waferV(), 0, 0);
  }
  constexpr HGCSiliconDetId moduleId() const {
    return HGCSiliconDetId(det(), zside(), type(), layer(), waferU(), waferV(), 0, 0);
  }

  /// get the subdetector
  constexpr DetId::Detector subdet() const { return det(); }

  /// get the type
  constexpr int32_t type() const { return (id_ >> kHGCalTypeOffset) & kHGCalTypeMask; }
  constexpr std::string_view waferTypeX() const { return waferTypes[type()]; }
  constexpr bool lowDensity() const { return ((type() == HGCalLD200) || (type() == HGCalLD300)); }
  constexpr bool highDensity() const { return ((type() == HGCalHD120) || (type() == HGCalHD200)); }
  constexpr int32_t depletion() const {
    return ((type() == HGCalHD120) ? HGCal0Depletion : ((type() == HGCalLD300) ? HGCal2Depletion : HGCal1Depletion));
  }

  /// get the z-side of the cell (1/-1)
  constexpr int32_t zside() const { return (((id_ >> kHGCalZsideOffset) & kHGCalZsideMask) ? -1 : 1); }
  static constexpr uint32_t zsideSet(const uint32_t id, const int32_t zp) {
    int32_t zside = (zp < 0) ? 1 : 0;
    return ((id & KHGCalZsideUnMask) | ((zside & kHGCalZsideMask) << kHGCalZsideOffset));
  }
  
  /// get the layer #
  constexpr int32_t layer() const { return (id_ >> kHGCalLayerOffset) & kHGCalLayerMask; }

  /// get the cell #'s in u,v or in x,y
  constexpr int32_t cellU() const { return (id_ >> kHGCalCellUOffset) & kHGCalCellUMask; }
  constexpr int32_t cellV() const { return (id_ >> kHGCalCellVOffset) & kHGCalCellVMask; }
  constexpr std::pair<int32_t, int32_t> cellUV() const { return std::pair<int32_t, int32_t>(cellU(), cellV()); }
  constexpr int32_t cellX() const {
    int32_t N = ((type() == HGCalHD120) || (type() == HGCalHD200)) ? HGCalHighDensityN : HGCalLowDensityN;
    return (3 * (cellV() - N) + 2);
  }
  constexpr int32_t cellY() const {
    int32_t N = ((type() == HGCalHD120) || (type() == HGCalHD200)) ? HGCalHighDensityN : HGCalLowDensityN;
    return (2 * cellU() - (N + cellV()));
  }
  constexpr std::pair<int32_t, int32_t> cellXY() const { return std::pair<int32_t, int32_t>(cellX(), cellY()); }

  /// get the wafer #'s in u,v or in x,y
  constexpr int32_t waferUAbs() const { return (id_ >> kHGCalWaferUOffset) & kHGCalWaferUMask; }
  constexpr int32_t waferVAbs() const { return (id_ >> kHGCalWaferVOffset) & kHGCalWaferVMask; }
  constexpr int32_t waferU() const {
    return (((id_ >> kHGCalWaferUSignOffset) & kHGCalWaferUSignMask) ? -waferUAbs() : waferUAbs());
  }
  constexpr int32_t waferV() const {
    return (((id_ >> kHGCalWaferVSignOffset) & kHGCalWaferVSignMask) ? -waferVAbs() : waferVAbs());
  }
  constexpr std::pair<int32_t, int32_t> waferUV() const { return std::pair<int32_t, int32_t>(waferU(), waferV()); }
  constexpr int32_t waferX() const { return (-2 * waferU() + waferV()); }
  constexpr int32_t waferY() const { return (2 * waferV()); }
  constexpr std::pair<int32_t, int32_t> waferXY() const { return std::pair<int32_t, int32_t>(waferX(), waferY()); }
  constexpr void unpack(
      int32_t& ty, int32_t& zs, int32_t& ly, int32_t& wU, int32_t& wV, int32_t& cU, int32_t& cV) const {
    ty = type();
    zs = zside();
    ly = layer();
    wU = waferU();
    wV = waferV();
    cU = cellU();
    cV = cellV();
  }
  static constexpr uint32_t waferUVset(const uint32_t id, const int32_t waferU, const int32_t waferV) {
    int32_t waferUabs(std::abs(waferU)), waferVabs(std::abs(waferV));
    int32_t waferUsign = (waferU >= 0) ? 0 : 1;
    int32_t waferVsign = (waferV >= 0) ? 0 : 1;
    uint32_t id0 = (id & KHGCalWaferUVMask);
    id0 |= (((waferUabs & kHGCalWaferUMask) << kHGCalWaferUOffset) |
            ((waferUsign & kHGCalWaferUSignMask) << kHGCalWaferUSignOffset) |
            ((waferVabs & kHGCalWaferVMask) << kHGCalWaferVOffset) |
            ((waferVsign & kHGCalWaferVSignMask) << kHGCalWaferVSignOffset));
    return id0;
  }

  // get trigger cell u,v
  constexpr int32_t triggerCellU() const {
    int32_t N = ((type() == HGCalHD120) || (type() == HGCalHD200)) ? HGCalHighDensityN : HGCalLowDensityN;
    int32_t NT = ((type() == HGCalHD120) || (type() == HGCalHD200)) ? HGCalFineTrigger : HGCalCoarseTrigger;
    return (cellU() >= N && cellV() >= N)
               ? cellU() / NT
               : ((cellU() < N && cellU() <= cellV()) ? cellU() / NT : (1 + (cellU() - (cellV() % NT + 1)) / NT));
  }
  constexpr int32_t triggerCellV() const {
    int32_t N = ((type() == HGCalHD120) || (type() == HGCalHD200)) ? HGCalHighDensityN : HGCalLowDensityN;
    int32_t NT = ((type() == HGCalHD120) || (type() == HGCalHD200)) ? HGCalFineTrigger : HGCalCoarseTrigger;
    return (cellU() >= N && cellV() >= N)
               ? cellV() / NT
               : ((cellU() < N && cellU() <= cellV()) ? ((cellV() - cellU()) / NT + cellU() / NT) : cellV() / NT);
  }
  constexpr std::pair<int32_t, int32_t> triggerCellUV() const {
    return std::pair<int32_t, int32_t>(triggerCellU(), triggerCellV());
  }

  /// consistency check : no bits left => no overhead
  constexpr bool isEE() const { return (det() == HGCalEE); }
  constexpr bool isHE() const { return (det() == HGCalHSi); }
  constexpr bool isForward() const { return true; }

  /// Printout
  constexpr std::string detType() const {
    return ((det() == HGCalEE) ? "EE" : ((det() == HGCalHSi) ? "HSi" : "Unknown"));
  }
  void print(std::ostream& s) const {
    s << " HGCSiliconDetId::EE:HE= " << isEE() << ":" << isHE() << " type= " << type() << " z= " << zside()
      << " layer= " << layer() << " wafer(u,v:x,y)= (" << waferU() << "," << waferV() << ":" << waferX() << ","
      << waferY() << ")" << " cell(u,v:x,y)= (" << cellU() << "," << cellV() << ":" << cellX() << "," << cellY()
      << ")\n";
  }

  static const HGCSiliconDetId Undefined;

public:
  static constexpr uint32_t kHGCalCellUOffset = 0;
  static constexpr uint32_t kHGCalCellUMask = 0x1F;
  static constexpr uint32_t kHGCalCellVOffset = 5;
  static constexpr uint32_t kHGCalCellVMask = 0x1F;
  static constexpr uint32_t kHGCalWaferUOffset = 10;
  static constexpr uint32_t kHGCalWaferUMask = 0xF;
  static constexpr uint32_t kHGCalWaferUSignOffset = 14;
  static constexpr uint32_t kHGCalWaferUSignMask = 0x1;
  static constexpr uint32_t kHGCalWaferVOffset = 15;
  static constexpr uint32_t kHGCalWaferVMask = 0xF;
  static constexpr uint32_t kHGCalWaferVSignOffset = 19;
  static constexpr uint32_t kHGCalWaferVSignMask = 0x1;
  static constexpr uint32_t kHGCalLayerOffset = 20;
  static constexpr uint32_t kHGCalLayerMask = 0x1F;
  static constexpr uint32_t kHGCalZsideOffset = 25;
  static constexpr uint32_t kHGCalZsideMask = 0x1;
  static constexpr uint32_t kHGCalTypeOffset = 26;
  static constexpr uint32_t kHGCalTypeMask = 0x3;
  static constexpr uint32_t KHGCalWaferUVMask = 0xFFF003FF;
  static constexpr uint32_t KHGCalZsideUnMask = 0xFDFFFFFF;

private:
  static constexpr std::string_view waferTypes[4] = {"HD120", "LD200", "LD300", "HD200"};
};

std::ostream& operator<<(std::ostream&, const HGCSiliconDetId& id);

#endif
