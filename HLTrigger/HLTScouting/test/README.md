# EDM scouting format for the Phase-2 HLT

`HLTrigger/HLTScouting` writes the content of the scouting stream (`DST_NGTScouting`) as EDM
objects (`DataFormats/HLTScouting`, namespace `hlt`) instead of the flat tables of HLT-NANO
(`NANO:@NGTScouting`). The file stays readable by the framework, and can be converted back
to flat tables with the names of HLT-NANO.

## Content

- Vertices, secondary vertices, GSF tracks, photons, electrons, muons, jets, MET, HT and V0
  candidates: the same quantities as the HLT-NANO tables, with the same types and precision.
  In addition: the charge of the muons and the hit pattern of their track (one `reco::HitPattern`
  code per hit), and for each electron the indices of its GSF tracks.
- General tracks and PF candidates in a packed layout (`hlt::ScoutingPackedTrack`,
  `hlt::ScoutingCandidate`): a PF candidate built on a general track is stored inside that
  track as a particle type and a pt ratio; impact parameters are given with respect to the
  beam spot, stored once per event; members that follow from others are not stored.
- For each general track, the primary vertex it belongs to and whether it is in its fit.
- The covariance matrix, in Cholesky form, of the general tracks of the first five primary
  vertices, of those above 10 GeV whatever their vertex, and of the muon PF candidates, and
  of all the muons.
- `edm::TriggerResults`.

Not stored: the `hltHpsPFTau` and `TriggerObject` tables of HLT-NANO (the tau information of
the scouting stream is in the ParticleTransformer scores of the jets).

## How to run

The format needs the HLT step only:

```
cmsDriver.py step2 -s L1P2GT,HLT:NGTScouting \
  --conditions auto:phase2_realistic_T35 --geometry ExtendedRun4D121 --era Phase2C22I13M9 \
  --procModifiers alpaka --no_output \
  -n 3000 --nThreads 32 --process HLTX \
  --filein filelist:files.txt \
  --inputCommands='keep *, drop *_hlt*_*_HLT, drop triggerTriggerFilterObjectWithRefs_l1t*_*_HLT, drop edmTriggerResults_*_*_HLT' \
  --customise HLTrigger/HLTScouting/hltScouting_cff.customiseHLTScouting
```

writes `hltScouting.root`. The customisation adds one end path with the producers and the
output module. The producers include the muon tracks, which the HLT step does not make: it is
the module HLT-NANO uses. The photons and electrons are made from the HLT e/gamma collections
directly: the e/gamma packer that HLT-NANO reads (`hltEgammaPacker`, which makes Run3Scouting
objects) is not needed. Its selection and quantities are reproduced, with the same inputs
and cuts, so that the `hltPhoton` and `hltElectron` tables stay the same.

To have the HLT-NANO file of the same events as well, for the checks below, add the NANO
step: `-s L1P2GT,HLT:NGTScouting,NANO:@NGTScouting --datatier NANOAODSIM --eventcontent
NANOAODSIM --fileout file:hltNano.root` in place of `--no_output`. The two files of one job
describe the same reconstruction. Two jobs on the same events do not give identical files:
the HLT reconstruction is not reproducible bit by bit from run to run.

Without the process modifier `ngtScouting` the general tracks are those of the initial
tracking step; with it they are pixel tracks.

Back to flat tables:

```
cmsRun HLTrigger/HLTScouting/test/hltScoutingToNano_cfg.py inputFiles=file:hltScouting.root outputFile=hltScoutingNano.root
```

## What the conversion to NANO gives back

Tables that the format mirrors: bit-identical to HLT-NANO. The muon charge and hit pattern and the GSF tracks of the electrons have no column in
HLT-NANO and are not converted. `hltGeneralTrack` and `hltPFCandidate` are rebuilt from the
packed layout:

| Column | In the converted file |
|---|---|
| track `ndof`, `charge`, `nPixelHits`, `nTrkLays` | as in HLT-NANO |
| track `pt` | 12-bit mantissa (full in HLT-NANO) |
| track `eta`, `phi` | 16-bit mantissa (full in HLT-NANO) |
| track `chi2` | `ndof` times chi2 / ndof, stored in steps of 0.05 and saturated at 12.75 (full in HLT-NANO) |
| track `dxyBS`, `dzBS` | 12 and 16-bit mantissa (7 in HLT-NANO): equal to HLT-NANO within its 7-bit rounding |
| track `vx`, `vy`, `vz`, `dXY`, `dZ` | recomputed from the impact parameters, the direction and the beam spot |
| track `t0` | not stored: 0 |
| candidate `pt` | `ptRatio` times the track pt for a candidate on a track (both 12-bit mantissa); 12-bit mantissa for the others, as in HLT-NANO |
| candidate `eta`, `phi` | those of the track for a candidate on a track; as in HLT-NANO for the others |
| candidate `mass`, `charge` | nominal values of the particle type: pion, muon and electron mass, 0 for the neutrals. HLT-NANO has the mass given by particle flow, which differs by more than 1 MeV for a quarter of the candidates (zero for charged hadrons built from an HGCAL trackster, non-zero for some neutrals) |
| candidate `trackIndex` | the track the candidate is stored on; -1 for the others, also for the few that had a track |
| order of the candidates | those on a track first, in the order of the tracks, then the others |

The track-vertex links and the covariance have no column in HLT-NANO and are not converted.

To unpack the covariance (`hlt::unpackCovariance`) two parameters of the producer are needed,
`offBits` and `floor`. They are not stored with the objects: `edmProvDump hltScouting.root`
shows them among the parameters of `hltScoutingTrackCov` and `hltScoutingMuonCov` (16 and
0.001 in `hltScouting_cff.py`). Unpacking with other values gives a wrong matrix that is
still positive-definite.

## Checks

| Script | What it checks | Fails on |
|---|---|---|
| `hltScoutingNanoCheck.py --nano hltNano.root --converted hltScoutingNano.root` | the converted file against HLT-NANO: names and types of all columns, mirrored tables bit by bit, tracks and candidates within the precision of the layout | a column missing or of another type, a mirrored value that differs, a rebuilt value beyond its tolerance |
| `hltScoutingCheck.py --edm hltScouting.root --nano hltNano.root` | track-vertex links against `hltPrimaryVertex_nTracks`; covariance indices, and a covariance for every track above 10 GeV; every covariance positive-definite after unpacking; GSF track indices of the electrons; muon charge, and `nMuHits` and `nPixelHits` of HLT-NANO counted again from the hit codes; size of each product | a wrong link count, an index out of range, a matrix missing or not positive-definite, an electron without a GSF track, a hit count that differs |

Both run on all events and exit with status 1 on a failure.

## Result on the reference sample

RelVal TTbar 14 TeV, 200 pileup, 3000 events processed, 2421 written (those passing
`DST_NGTScouting`); 1962 general tracks, 5502 PF candidates and 76 primary vertices per event.

| File | kB per event |
|---|---|
| `hltNano.root` (HLT-NANO, full content, LZMA 9) | 132.6 |
| `hltScouting.root` (EDM format, trimmed content, LZMA 4) | 66.1 |

The two files do not hold the same content, and the difference in size does not come from
the EDM format: with the content of HLT-NANO it gives no gain in size. The file is smaller
because the tracks and the PF candidates are trimmed in the packed layout (a candidate
stored on its track, members that follow from others dropped, precision chosen per member,
chi2 / ndof as a fixed-step integer). The same trimming can be applied to the HLT-NANO
tables, with the same level of saving. On the same events, the packed layout with chi2
instead of chi2 / ndof and the track pt and ptRatio at full precision gave 70.7 kB.

Eta and phi as fixed-step integers (steps of 1/6000 and pi/32768) would save another 2.4 kB
per event, but their rounding is not small against the uncertainty of the tracks above about
20 GeV (0.2 to 0.5 times the sigma of the track covariance in eta and phi, against at most
0.07 for the 16-bit mantissa); they are left for a dedicated study.

Of the 66.1 kB: tracks with their PF candidates 28.2, other PF candidates 21.0, covariance of
the 241 selected tracks and of the muons per event, with their indices, 7.8, vertices 4.1,
jets 1.9, track-vertex links 1.8, the rest 1.3. The content added to the mirrored classes
costs little: the muon charge and hit pattern 27 bytes per event (38 hits per muon), the GSF
track indices of the electrons 3, the covariance of the tracks above 10 GeV outside the first
five vertices 90.

`hltScoutingNanoCheck.py`: 227 columns of the mirrored tables bit-identical (one,
`hltGsfTrackUnseeded_etaModeError`, differs by one unit in the last place for a quarter of
its values, on the HLT-NANO side); the rebuilt tracks within the rounding of the layout for
pt, eta and phi and within half a step for chi2 / ndof, with 3244 of 4.7 million tracks
saturated at chi2 / ndof = 12.75; no candidate loses the link to its track.
`hltScoutingCheck.py`: the tracks in the fit of each of the 184,951 primary vertices are as
many as `nTracks`; all 587,238 covariance matrices are positive-definite after unpacking, also
as 32-bit floats, and every one of the 17,453 tracks above 10 GeV has one; every electron has
at least one GSF track (1 to 25: an electron has all the GSF tracks seeded by its
supercluster), and every GSF track belongs to an electron; the hit codes of the 3980 muons give
back `nMuHits` and `nPixelHits` of HLT-NANO.
