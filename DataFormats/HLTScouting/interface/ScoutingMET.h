#ifndef DataFormats_HLTScouting_ScoutingMET_h
#define DataFormats_HLTScouting_ScoutingMET_h

#include <cstdint>

namespace hlt {
  // hltPFPuppiMET and hltPFPuppiHT (singletons, all floats full precision).
  // For HT: sumEt is HT, the other members describe MHT.
  struct ScoutingMET {
    float pt = 0;
    float phi = 0;
    float px = 0;
    float py = 0;
    float sumEt = 0;
    float mEtSig = 0;
  };
}  // namespace hlt

#endif
