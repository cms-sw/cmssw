#ifndef DataFormats_HLTScouting_ScoutingElectron_h
#define DataFormats_HLTScouting_ScoutingElectron_h

#include <cstdint>
#include <vector>

namespace hlt {
  // hltElectron (all floats 10 bits), plus the GSF tracks of the electron, which the table
  // does not have.
  struct ScoutingElectron {
    float pt = 0;
    float eta = 0;
    float phi = 0;
    float m = 0;
    float dEtaIn = 0;
    float dPhiIn = 0;
    float sigmaIetaIeta = 0;
    float hOverE = 0;
    float ooEMOop = 0;
    int32_t missingHits = 0;
    float ecalIso = 0;
    float hcalIso = 0;
    float trackIso = 0;
    float r9 = 0;
    float sMin = 0;
    float sMaj = 0;
    uint32_t seedId = 0;
    // indices into the GSF tracks (hlt::ScoutingGsfTrack) of the tracks seeded by the
    // supercluster of the electron, in the order of the tracks
    std::vector<uint16_t> gsfTrackIndices;
  };
}  // namespace hlt

#endif
