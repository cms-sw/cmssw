# DataFormats/HLTScouting

EDM objects of the Phase-2 HLT scouting format, in the namespace `hlt`. One header per class
in `interface/`. They are plain structs with public data members, filled by the producers of
`HLTrigger/HLTScouting` directly from the HLT collections (no PAT).

## Objects that mirror a table of HLT-NANO

One class per table of `NANO:@NGTScouting`, one data member per column, with the type of the
column and the mantissa reduction the table declares (quoted in the headers). In addition,
the muons have the charge and the hit pattern of their track, as one `reco::HitPattern` code
per hit (decoded by the static functions of `reco::HitPattern`), and the electrons the
indices of their GSF tracks.

| Class | HLT-NANO table |
|---|---|
| `hlt::ScoutingVertex` | `hltPrimaryVertex`, `hltPixelVertex` |
| `hlt::ScoutingSecondaryVertex` | `hltSecondaryVertex` |
| `hlt::ScoutingGsfTrack` | `hltGsfTrackUnseeded` |
| `hlt::ScoutingPhoton`, `hlt::ScoutingElectron` | `hltPhoton`, `hltElectron` |
| `hlt::ScoutingMuon` | `hltMuon` |
| `hlt::ScoutingPFJet` | `hltAK4PuppiJet` |
| `hlt::ScoutingMET` | `hltPFPuppiMET`, `hltPFPuppiHT` (one object each) |
| `hlt::ScoutingV0` | `hltKshort`, `hltLambda` |

## Tracks and PF candidates: the packed layout

These do not mirror the `hltGeneralTrack` and `hltPFCandidate` tables: redundant members are
dropped and the precision is chosen per member. `ScoutingPackedTrack.h` lists every difference.
chi2 / ndof is stored as an integer with a fixed step, saturated; the step and the functions
that pack and unpack are in `ScoutingPacking.h`, and the track has accessors
(`normalizedChi2()`, `chi2()`) that return the unpacked value.

| Class | Content |
|---|---|
| `hlt::ScoutingPackedTrack` | a general track and, folded in, the PF candidate built on it |
| `hlt::ScoutingCandidate` | a PF candidate not stored on a general track (neutrals, and a few charged ones) |
| `hlt::ScoutingBeamSpot` | beam spot position, once per event: the impact parameters refer to it |
| `hlt::ScoutingTrackVertexLink` | per track: index of its primary vertex and whether it is in the fit |
| `hlt::ScoutingTrackCovCholD` | covariance matrix of a track in Cholesky form |
| `hlt::ScoutingIndex` | index of the track each stored covariance belongs to |

`ScoutingCovariance.h` holds `hlt::unpackCovariance`, which returns the covariance matrix from
its Cholesky form. It needs two numbers that are not stored with the data: the bits of the
off-diagonal elements and the floor of the diagonal, set in the configuration of the producer
(`HLTrigger/HLTScouting/python/hltScouting_cff.py`: 16 and 0.001).
