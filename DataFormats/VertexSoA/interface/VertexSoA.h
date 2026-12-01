#ifndef DataFormats_VertexSoA_interface_VertexSoA_h
#define DataFormats_VertexSoA_interface_VertexSoA_h

#include "DataFormats/SoATemplate/interface/SoACommon.h"
#include "DataFormats/SoATemplate/interface/SoALayout.h"

namespace reco {
  GENERATE_SOA_LAYOUT(
      VertexSoALayout,
      SOA_COLUMN(float, x),
      SOA_COLUMN(float, y),
      SOA_COLUMN(float, z),
      SOA_COLUMN(float, t),

      SOA_COLUMN(float, errx),
      SOA_COLUMN(float, erry),
      SOA_COLUMN(float, errz),
      SOA_COLUMN(float, errt),

      SOA_COLUMN(float, chi2),
      SOA_COLUMN(float, ndof),
      SOA_COLUMN(int, ntracks),

      SOA_COLUMN(bool, isGood),
      SOA_COLUMN(int, order),

      // Tracks associated to the vertex are first_track to first_track+ntracks explicit indexes are now a separate class so we don't carry it over among copies when not needed
      SOA_COLUMN(int, first_track),
      // Use entries for blocks
      // When running in paralell, i.e. DA in blocks, the entries in the column can be used to save the number of vertex on each block during clustering
      SOA_COLUMN(int32_t, nV))

  using VertexSoA = VertexSoALayout<>;
}  // namespace reco
#endif  // DataFormats_VertexSoA_interface_VertexSoA_h
