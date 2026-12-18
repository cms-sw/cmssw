#ifndef Geometry_TrackerGeometryBuilder_RectangularPixelPhase2LocalCoordinate_h
#define Geometry_TrackerGeometryBuilder_RectangularPixelPhase2LocalCoordinate_h

// The measurement-to-local conversion of RectangularPixelPhase2Topology::localX / localY, constexpr for device code.
namespace rectangularPixelPhase2Topology {

  constexpr float localCoordinate(const float mp_pos,
                                  const int n_rocrowsorcols,
                                  const float m_offset,
                                  const float pitch,
                                  const int big_pix_per_roc,
                                  const float big_pix_pitch,
                                  const bool big_pix_twoedges) {
    float roc_size = (n_rocrowsorcols - big_pix_per_roc) * pitch + big_pix_per_roc * big_pix_pitch;

    int index_roc = (int)(mp_pos / n_rocrowsorcols);          // roc number (strating from 0)
    float mp_pos_roc = mp_pos - index_roc * n_rocrowsorcols;  // pixel index in the individual ROC

    int big_pix_1 = 0;
    int big_pix_2 = 0;

    if (!big_pix_twoedges) {
      // Big Pixels on one edge of the ROC only
      if (index_roc % 2 == 0) {
        big_pix_2 = big_pix_per_roc;
      } else {
        big_pix_1 = big_pix_per_roc;
      }
    } else {
      big_pix_1 = big_pix_per_roc / 2;
      big_pix_2 = big_pix_per_roc / 2;
    }

    float lp_pos = index_roc * roc_size;
    if (mp_pos_roc > n_rocrowsorcols - big_pix_2) {
      // big pixel
      lp_pos += (mp_pos_roc - (n_rocrowsorcols - big_pix_2)) * big_pix_pitch +
                (n_rocrowsorcols - big_pix_per_roc) * pitch + big_pix_1 * big_pix_pitch;
    } else if (mp_pos_roc > big_pix_1) {
      // standard pixel
      lp_pos += (mp_pos_roc - big_pix_1) * pitch + big_pix_1 * big_pix_pitch;
    } else {
      // big pixel
      lp_pos += mp_pos_roc * big_pix_pitch;
    }

    lp_pos += m_offset;

    return lp_pos;
  }

}  // namespace rectangularPixelPhase2Topology

#endif  // Geometry_TrackerGeometryBuilder_RectangularPixelPhase2LocalCoordinate_h
