#ifndef HLTrigger_HLTScouting_plugins_candidateOnTrack_h
#define HLTrigger_HLTScouting_plugins_candidateOnTrack_h

// Which PF candidates the packed layout stores on their general track.

#include "DataFormats/Math/interface/deltaPhi.h"
#include "DataFormats/ParticleFlowCandidate/interface/PFCandidate.h"
#include "DataFormats/Provenance/interface/ProductID.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "HLTrigger/NGTScouting/interface/pfCandidateTrackIndex.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

namespace hlt {

  struct CandidatesOnTrack {
    std::vector<int> track;         // per candidate: index of the track it is stored on, or -1
    unsigned int offDirection = 0;  // candidates kept off their track because of their direction
    unsigned int shared = 0;        // candidates kept off their track because it was already taken
    unsigned int notStorable = 0;   // candidates kept off their track because of their pdgId or of the track pt
  };

  // A candidate is stored on its general track if the track exists, if no earlier candidate
  // is stored on it, and if eta and phi of the candidate are those of the track within
  // maxDirectionDiff. Any other candidate keeps its own kinematics, and loses the link.
  // So does a candidate that the layout cannot represent on a track: pdgId 0 (the packed
  // track uses it for "no candidate") or beyond 16 bits, or a track without pt (the
  // candidate pt is stored as a ratio to it).
  // The track of a candidate is the one of ngtScouting::pfCandidateTrackIndex, as in the
  // hltPFCandidate table of HLT-NANO: a muon whose track is not a general track has none.
  inline CandidatesOnTrack candidatesOnTrack(const std::vector<reco::PFCandidate>& cands,
                                             const std::vector<reco::Track>& tracks,
                                             const edm::ProductID& tracksId,
                                             double maxDirectionDiff) {
    CandidatesOnTrack out;
    out.track.assign(cands.size(), -1);
    std::vector<bool> taken(tracks.size(), false);
    for (size_t ic = 0; ic < cands.size(); ++ic) {
      auto const& c = cands[ic];
      const int index = ngtScouting::pfCandidateTrackIndex(c, tracksId);
      if (index < 0 or index >= static_cast<int>(tracks.size()))
        continue;
      auto const& t = tracks[index];
      if (c.pdgId() == 0 or std::abs(c.pdgId()) > std::numeric_limits<int16_t>::max() or not(t.pt() > 0.)) {
        ++out.notStorable;
      } else if (std::abs(c.eta() - t.eta()) > maxDirectionDiff or
                 std::abs(reco::deltaPhi(c.phi(), t.phi())) > maxDirectionDiff) {
        ++out.offDirection;
      } else if (taken[index]) {
        ++out.shared;
      } else {
        taken[index] = true;
        out.track[ic] = index;
      }
    }
    return out;
  }

}  // namespace hlt

#endif
