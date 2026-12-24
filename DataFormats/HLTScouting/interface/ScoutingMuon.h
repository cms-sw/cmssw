#ifndef DataFormats_HLTScouting_ScoutingMuon_h
#define DataFormats_HLTScouting_ScoutingMuon_h

#include <cstdint>
#include <vector>

namespace hlt {
  // hltMuon (all floats full precision), plus the charge and the hit pattern of the track,
  // which the table does not have.
  struct ScoutingMuon {
    float pt = 0;
    float eta = 0;
    float phi = 0;
    float dXY = 0;
    float dZ = 0;
    float t0 = 0;
    int16_t nPixelHits = 0;
    int16_t nTrkLays = 0;
    int16_t nMuHits = 0;
    int8_t charge = 0;
    // The hits of the track, one reco::HitPattern code each (sub-detector, station or layer,
    // hit type: decoded by the static functions of reco::HitPattern, such as
    // getMuonStation, muonDTHitFilter or validHitFilter). In the order of reco::HitPattern:
    // the hits of the track (TRACK_HITS), then the last nMissingInnerHits + nMissingOuterHits
    // codes, the MISSING_INNER_HITS and then the MISSING_OUTER_HITS.
    std::vector<uint16_t> hitPattern;
    uint8_t nMissingInnerHits = 0;
    uint8_t nMissingOuterHits = 0;
  };
}  // namespace hlt

#endif
