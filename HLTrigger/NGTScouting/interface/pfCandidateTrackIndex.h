#ifndef HLTrigger_NGTScouting_pfCandidateTrackIndex_h
#define HLTrigger_NGTScouting_pfCandidateTrackIndex_h

#include "DataFormats/ParticleFlowCandidate/interface/PFCandidate.h"
#include "DataFormats/Provenance/interface/ProductID.h"

namespace ngtScouting {

  // Index of the track of a PF candidate in the track collection with the given ProductID,
  // -1 if there is none.
  //
  // PFCandidate::trackRef().key() cannot be used blindly: the track of a candidate is not
  // necessarily a general track. A muon candidate can carry the muon's own track, which comes
  // from a separate tracking and lives in another collection (always, before the muons given
  // to particle flow were re-linked to the general tracks), and its key is then not an index
  // into the general tracks. The key is returned only when trackRef() points to the requested
  // collection.
  inline int pfCandidateTrackIndex(const reco::PFCandidate& cand, const edm::ProductID& tracksId) {
    const auto& tk = cand.trackRef();
    return (tk.isNonnull() and tk.id() == tracksId) ? static_cast<int>(tk.key()) : -1;
  }

}  // namespace ngtScouting

#endif
