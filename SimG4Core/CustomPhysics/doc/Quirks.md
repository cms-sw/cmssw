# Quirk simulation in Geant4

Quirks are heavy charged particles bound by an infracolor string with tension F = Λ²/(ħc), where Λ is the
infracolor confinement scale (1 keV gives 5.07 GeV/mm). The pair (Q, Q̄) is tracked together: each quirk feels
the string force through `QuirkInfracolorForce`, and the two quirks take turns through the Geant4 waiting stacks.
The code is a port of the ATLAS `Simulation/G4Extensions/Quirks` package.

## Enabling it

```python
from SimG4Core.CustomPhysics.Exotica_Quirk_SIM_cfi import customiseQuirk
process = customiseQuirk(process, mass=1000., lambdaEV=400., pdgId=17, charge=-1.)
```

`customiseQuirk` sets the parameters below in `g4SimHits.Physics`, switches on quirk tracking in the user
actions, and raises the step limit.

| `customiseQuirk` argument | `g4SimHits.Physics` parameter | default | meaning |
|---|---|---|---|
| `mass` | `QuirkMass` | 0 (off) | quirk mass, GeV |
| `lambdaEV` | `QuirkLambda` | 0 | Λ, eV |
| `pdgId`, `charge` | `QuirkPDGID`, `QuirkCharge` | 17, −1 | PDG code and charge (e) of the positive code |
| `keepStopped` | `QuirkKeepStopped` | False | keep quirks stopped by ionisation until the pair stops |
| `annihilation` | `QuirkAnnihilation` | False | stopped pairs annihilate (implies `keepStopped`) |
| `nIC` | `QuirkAnnihilationNIC` | 2 | N of the SU(N) infracolor group |
| `pairProduction` | `QuirkPairProduction` | False | e⁺e⁻ pair production by quirks |
| `maxTrackTime` | Stepping/StackingAction `MaxTrackTime`, `CaloSD` `TmaxHit(s)` | unchanged; 100 µs with `annihilation` | time limit of tracks (not of the quirks, see below) and calorimeter hits, ns |
| – | `QuirkStopEnergy` | 20 | GeV, internal energy of a stopped pair |
| – | `QuirkStopMomentum` | 2 | GeV, momentum of a stopped pair |
| – | `QuirkAnnihilationPythia` | [] | extra Pythia8 settings for the annihilation final state |

The other `Quirk*` parameters (string discretisation, envelope `QuirkMaxRadius`/`QuirkMaxZ`, looper handling)
are described in `g4SimHits_cfi.py`.

## End of a quirk pair

By default a quirk is killed when ionisation brings it to rest, and its partner is killed when it next runs out
of string. With `keepStopped` the stopped quirk is given back 1 eV and stays alive: the string pulls it on and the
pair keeps oscillating while it loses energy in the material.

**The pair stops** when the internal energy m(p_pair) − 2 m_Q drops below `QuirkStopEnergy` and the momentum
|p_pair| drops below `QuirkStopMomentum`. Here p_pair is the total 4-momentum of both quirks *and* the string.
At every turning point both quirks are nearly at rest while the energy sits in the string, so a test on the
quirks' kinetic energies alone fires on pairs that are still macroscopic. The test sums the whole string, so it
runs at most once per ns of each quirk's global time.

At the stop the pair is killed, or it annihilates if `annihilation` is on.

The defaults were chosen on m_Q = 1 TeV pairs at Λ = 400 and 1000 eV that came to rest in the Phase-2 detector
(20 pairs):
- **Cost of the defaults:** 20 GeV / 2 GeV is reached by every pair within 2.4 µs, at a median of 97 s of CPU
  (max 688 s).
- **Cost of tighter values:** 10 GeV costs up to 2.5 h for one pair; below 5 GeV some pairs need more than 3 h.
- **Position:** after the test the pair's centre moves by less than 1 cm, so the stop position is well defined.
- **Time:** the stop time is a lower bound. Ionisation keeps draining the pair for microseconds. Evans & Luty
  quote 0.1–100 µs for the time to reach an Å-size bound state, which then decays in under a ns.

## CPU with `keepStopped`: use `QuirkMaxMerge` = 1e-3 mm

With `keepStopped` (and so with `annihilation`) pairs are followed until they stop, which costs 2.3× (Λ = 400 eV)
and 3× (Λ = 1000 eV) the CPU of the default configuration for m_Q = 1 TeV pp → QQ̄ events in Phase 2. The cost
of a step grows with the number of string vectors, and with the default `QuirkMaxMerge` (1e-6 mm) almost no
vectors are merged. A pair with a large internal energy that drains slowly in dense material can then grow a
string of 1e5–6e5 vectors and take many hours.

Test on 100 events at each of Λ = 400 and 1000 eV, m_Q = 1 TeV, `annihilation` on, 6 h limit per event:

| | default `QuirkMaxMerge` | same, other seed | `QuirkMaxMerge` = 1e-3 mm |
|---|---|---|---|
| events over 6 h | 2 | 2 (the same event) | 0 |
| slowest finished event | 3.5 ks | 11.3 ks | 1.1 ks |
| pairs stopped | 24/200 | 23/200 | 24/200 |
| stop-point shift vs first column, median | – | 84 cm | 71 cm |

- With a 24 h limit and the default merge, the slow event took 6.5 h at Λ = 400 eV (the pair left the envelope)
  and more than 7 h at 1000 eV. With 1e-3 mm it took 571 s (left the envelope) and 1117 s (stopped at 14.4 µs).
- With 1e-3 mm the CPU of the events that finished in both runs is 0.23× that of the default.
- Merging changes individual trajectories about as much as a new random seed does, and leaves the fraction of
  stopped pairs unchanged.

We therefore recommend `QuirkMaxMerge` = 1e-3 mm with `keepStopped` or `annihilation`. The default is unchanged.

## Annihilation (`QuirkAnnihilation`)

The quirk is the E' model of Evans & Luty (arXiv:1811.08903): a colour singlet with electric charge e_Q and
infracolor group SU(N_IC). The stopped pair annihilates in an s-wave. The channel rates come from Evans & Luty
Eq. 4.3 and Kang, Luty & Nasri (arXiv:0805.4642) Eqs. 5.32–5.35:

    γγ : f f̄ : infracolor = 2 α² e_Q⁴ : α² e_Q² N_c c_f² : (N_IC² − 1)/(2 N_IC²) α_IC²

- **Couplings:**
  - α = 1/127.95, sin²θ_W = 0.2312; running above m_Z is neglected.
  - c_f² is the γ*/Z* coupling of a weak-isospin-singlet quirk to fermion f, averaged over helicities (s ≫ m_Z²).
  - α_IC(m_Q) = 4π / (1 + (22/3) N_IC ln(4 m_Q/Λ)) (Evans & Luty Eq. 4.2).
- **Rates at m_Q = 1 TeV, Λ = 400 eV, N_IC = 2:**

  | channel | fraction |
  |---|---|
  | infracolor | 44.7% |
  | γγ | 10.6% |
  | e⁺e⁻, µ⁺µ⁻, τ⁺τ⁻ | 5.6% each |
  | νν̄ (three flavours) | 3.4% |
  | uū, cc̄, tt̄ | 6.3% each |
  | dd̄, ss̄, bb̄ | 1.9% each |

  A fermion channel is closed when m_Q is below the fermion mass (tt̄ for m_Q < 172.5 GeV); above that threshold
  the fermion masses are neglected in the rates.

- **Final state:**
  - Two-body, isotropic in the pair rest frame, boosted by p_pair.
  - Quarks and charged leptons get QCD and QED final-state radiation, hadronisation and decays from Pythia8,
    which runs hadron-level only, starting at a shower scale of m_pair/2.
  - Tops are decayed t → bW (W → f f̄' from the Pythia8 branching ratios) before showering.
  - The infracolor glueballs are stable on detector scales, so that channel leaves no secondaries (missing energy).
- **Seeding:** each annihilation seeds Pythia8 from the Geant4 random engine, so events are reproducible.
- **Products:** Geant4 secondaries of the quirk, created by `QuirkWatcher` at the quirk's post-step point at
  the time of the stop test. The partner is then at most `QuirkStopEnergy`/F away (2.5 cm at Λ = 400 eV, 40 cm at
  100 eV); in the tests at 400 and 1000 eV the two quirks ended a median 0.25 and 0.03 mm apart (max 4 mm). The
  partner is killed at its next step. `StackingAction` (Run 1–3) and `Phase2TrackFilter` (Phase 2) store the
  products as SimTracks like the decay products of a primary (whatever their energy and wherever the pair
  stopped), so their calorimeter hits are attributed to them. They share one SimVertex, whose parent is the quirk
  and whose process type is `DECAY_External` (231). Neutrinos are not tracked unless
  `StackingAction.TrackNeutrino` is set.
- **Time limits:** pairs stop after 0.2–3 µs, so `customiseQuirk` raises the SteppingAction and StackingAction
  time limits, and the time up to which `CaloSD` keeps calorimeter hits (`TmaxHit`, `TmaxHits`), to 100 µs when
  annihilation is on. With the defaults (500–2000 ns) most pairs would be killed, and the calorimeter hits of
  annihilations after 500 ns (ECAL barrel, HCAL) or 1000 ns (HGCAL) would be dropped. The raised cut also keeps
  the late hits of the rest of the event (mostly slow neutrons): 4% more ECAL and HGCAL EE hits, up to 48% more in
  HCAL and HGCAL HE-back. The digitisation of hits that late is outside the scope of the simulation step.
- **The quirks themselves are not limited by `MaxTrackTime`:** almost every quirk step ends with the quirk
  suspended (it has used up its string), and SteppingAction checks the time only of tracks that are still alive.
  In a test with a 100 µs limit and no stop test, pairs were still tracked at 200 µs. A pair ends when it stops,
  leaves the envelope, or reaches `SteppingAction.MaxNumberOfSteps`.

Not included: Zγ, ZZ and W⁺W⁻ final states, and the spin-dependent angular distribution.

## Pair production (`QuirkPairProduction`)

Adds `G4hPairProduction` to the quirks. Geant4 sets its cross section to zero below a kinetic energy of
max(0.85 GeV, 8 m) (`G4MuPairProduction`), i.e. 8 TeV for a 1 TeV quirk. In a 250-event test at m_Q = 1 TeV it
limited no step and produced no secondary. It only matters for light quirks.

## Tests

- `test/testQuirkAnnihilation.cpp`: channel sampling, 4-momentum conservation, final-state content and
  reproducibility of `QuirkAnnihilation`, without cmsRun.
- `test/runQuirkUnitTest.sh`: quirk pair gun through `g4SimHits` (Run 3 geometry) and SimTrack bookkeeping.
  `test/quirk_pairgun_cfg.py` also takes `--keepStopped`, `--annihilation` and `--pairProduction`.
