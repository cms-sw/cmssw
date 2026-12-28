#ifndef DataFormats_HLTScouting_ScoutingTrackVertexLink_h
#define DataFormats_HLTScouting_ScoutingTrackVertexLink_h

#include <cstdint>

namespace hlt {
  // Link from a track to the primary vertex it belongs to, one per track, in the order of
  // the tracks. In the reconstruction a track is used by at most one primary vertex.
  // The tracks of a vertex are those with its index: the opposite direction (a list of track
  // indices per vertex) was measured to be larger.
  struct ScoutingTrackVertexLink {
    int16_t vertexIndex = -1;  // index into the primary vertices, -1 if the track is in none
    // 1 if the weight of the track in the vertex fit is at least the minWeight of the
    // producer (0.5: the tracks counted by reco::Vertex::nTracks()). The weight is not stored.
    uint8_t inFit = 0;
  };
}  // namespace hlt

#endif
