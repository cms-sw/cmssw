#ifndef DataFormats_HLTScouting_ScoutingPFJet_h
#define DataFormats_HLTScouting_ScoutingPFJet_h

#include <cstdint>

namespace hlt {
  // hltAK4PuppiJet
  struct ScoutingPFJet {
    float pt = 0;      // full
    float phi = 0;     // 12
    float eta = 0;     // 12
    float mass = 0;    // 10
    float area = 0;    // 10
    float chHEF = 0;   // 6
    float neHEF = 0;   // 6
    float chEmEF = 0;  // 6
    float neEmEF = 0;  // 6
    float muEF = 0;    // 6
    int32_t nCh = 0;
    int32_t nNh = 0;
    int32_t nMuons = 0;
    int32_t nElectrons = 0;
    int32_t nPhotons = 0;
    int16_t nConstituents = 0;
    // taggers, all 10 bits
    float DeepFlavour_prob_b = 0;
    float DeepFlavour_prob_bb = 0;
    float DeepFlavour_prob_c = 0;
    float DeepFlavour_prob_uds = 0;
    float DeepFlavour_prob_g = 0;
    float DeepFlavour_prob_lepb = 0;
    float ParT_prob_b = 0;
    float ParT_prob_c = 0;
    float ParT_prob_uds = 0;
    float ParT_prob_g = 0;
    float ParT_prob_taup = 0;
    float ParT_prob_taum = 0;
    float ParT_TauvsAll = 0;
  };
}  // namespace hlt

#endif
