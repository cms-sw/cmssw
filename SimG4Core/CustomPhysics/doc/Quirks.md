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
| `maxMerge` | `QuirkMaxMerge` | 1e-6; 1e-3 with `keepStopped` or `annihilation` | string vectors are merged while their combined length is below it, mm |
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
- **Time:** at the stop test the pair is already a sub-mm bound object. In the 20 test pairs the quirks were
  0.002–1.1 mm apart with kinetic energies of MeV, so the energy of a straight string between them,
  KE + F·d, was 0.01–0.9 GeV (median 0.07 GeV). They never separated by more than 1.4 mm afterwards.
  The rest of the internal energy (up to `QuirkStopEnergy`) is stored in the string's history: the string is
  kept as the path the quirks have travelled, 1e4–1e5 vectors at this point. If the pair is followed further,
  this stored energy drains over tens to hundreds of µs. For Λ ≫ 100 eV, however, the string tension exceeds
  the matter forces and the physical string stays straight (Kang, Luty & Nasri, arXiv:0805.4642, section 3.4).
  Evans & Luty simulate with a straight string. The slow drain is therefore an artefact of the path
  representation.
- **Time compared with the straight-string stop:** the stop test fires 0–0.7 µs (median 0) after the
  straight-string energy first falls below 1 GeV, and the pair's centre moves by less than 8 mm in between.
  Evans & Luty (appendix B) estimate the remaining de-excitation to an Å-size state, and its decay, as
  prompt for Λ ≲ keV. The annihilation time is therefore the stopping time to within 0.7 µs (it can be late
  by that much, not early). For Λ ≲ 100 eV the straight-string picture fails and this estimate does not apply.

## CPU with `keepStopped`: `QuirkMaxMerge` = 1e-3 mm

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

- With a 24 h limit and the default merge, the slow event took 6.5 h at Λ = 400 eV (the pair left the
  envelope). At 1000 eV it did not finish in 24 h: after 7 h it had reached 2.7 µs, with 154 GeV of internal
  energy and a string of 4.7e5 vectors. With 1e-3 mm it took 571 s (left the envelope) and 1117 s (stopped at
  14.4 µs).
- With 1e-3 mm the CPU of the events that finished in both runs is 0.23× that of the default.
- Merging changes individual trajectories about as much as a new random seed does, and leaves the fraction of
  stopped pairs unchanged.

`customiseQuirk` therefore sets `QuirkMaxMerge` = 1e-3 mm when `keepStopped` or `annihilation` is on (argument
`maxMerge`). The `g4SimHits` default, 1e-6 mm, is unchanged, so the default simulation is not affected.

## Annihilation (`QuirkAnnihilation`)

The quirk is the E' model of Evans & Luty (arXiv:1811.08903): a colour singlet and weak-isospin singlet with
electric charge e_Q and infracolor group SU(N_IC). A stopped pair de-excites and annihilates from an S-wave state.

- **Spin:** the quirk spins are uncorrelated at production and are not flipped during the de-excitation:
  ionisation and electric-dipole radiation do not act on spin, and magnetic transitions are suppressed by
  1/m_Q. A stopped pair annihilates with certainty, so 1/4 of the pairs annihilate as a spin singlet (¹S₀) and
  3/4 as a spin triplet (³S₁), each with its own branching ratios. Positronium behaves the same way: in vacuum
  3/4 of it decays to three photons, although that rate is 1000 times smaller than the two-photon rate.
- **Channels:**
  - ¹S₀: γγ, Zγ, ZZ, and two infracolor gluons.
  - ³S₁: f f̄ through γ* and Z*, W⁺W⁻, Zh, γ or Z plus two infracolor gluons, three infracolor gluons
    (N_IC ≥ 3 only), γγγ and Zγγ.
- **Rates:**
  - The ratios within each spin state are those of quarkonium and positronium, with an SU(N_IC) singlet
    pair in place of a QCD singlet, as in Kang, Luty & Nasri (arXiv:0805.4642) section 5.4.
  - They include the exact γ/Z propagators and the masses of f, W, Z and h.
  - They were checked against explicit Dirac traces at m_Q = 150, 300 and 1000 GeV.

  | spin state | channel | relative rate |
  |---|---|---|
  | ¹S₀ | γγ : Zγ : ZZ | 1 : 2 tan²θ_W (1 − x) : tan⁴θ_W (1 − 4x)^3/2 / (1 − 2x)², x = m_Z²/4m_Q² |
  | ¹S₀ | infracolor / γγ | (N_IC² − 1)/(4 N_IC²) α_IC² / (e_Q⁴ α²) |
  | ³S₁ | f f̄ / e⁺e⁻(γ only) | N_c [v² β(3 − β²)/2 + a² β³], v, a: γ/Z couplings of f to the quirk current |
  | ³S₁ | W⁺W⁻ / e⁺e⁻(γ only) | (m_Z²/(s − m_Z²))² s²/(16 m_W⁴) β_W³ (1 + 20 y + 12 y²), y = m_W²/s, s = 4m_Q² |
  | ³S₁ | Zh / e⁺e⁻(γ only) | (m_Z s/(cos²θ_W (s − m_Z²)))² k (3 + k²/m_Z²)/(2 s^3/2), k: Z momentum |
  | ³S₁ | γγγ / e⁺e⁻(γ only) | 4(π² − 9) α e_Q⁴/(3π); Zγγ: × 3 tan²θ_W |
  | ³S₁ | γ + infracolor / e⁺e⁻(γ only) | (N_IC² − 1)/N_IC² (π² − 9) α_IC²/(π α); Z + infracolor: × tan²θ_W |
  | ³S₁ | three infracolor gluons / γ + infracolor | (N_IC² − 4)/(12 N_IC) α_IC/(e_Q² α) |

- **Couplings:** α = 1/127.95 and sin²θ_W = 0.2312 at m_Z (the running of α to m_Q changes the electroweak rates
  relative to the infracolor ones by about 2% at 1 TeV), and α_IC(m_Q) = 4π / (1 + (22/3) N_IC ln(4 m_Q/Λ))
  (Evans & Luty Eq. 4.2).
- **Channel fractions at m_Q = 1 TeV, Λ = 400 eV, N_IC = 2:**

  | channel | fraction |
  |---|---|
  | infracolor (¹S₀) | 17.9% |
  | γγ, Zγ, ZZ | 4.2%, 2.5%, 0.4% |
  | e⁺e⁻, µ⁺µ⁻, τ⁺τ⁻ | 9.1% each |
  | νν̄ (three flavours) | 5.5% |
  | uū, cc̄, tt̄ | 10.3%, 10.3%, 10.2% |
  | dd̄, ss̄, bb̄ | 3.0% each |
  | W⁺W⁻, Zh | 0.9% each |
  | γ + infracolor, Z + infracolor | 0.31%, 0.09% |
  | γγγ, Zγγ | 0.02% each |

  23% of the annihilations are invisible (infracolor gluons or neutrinos). A channel is closed below its
  threshold: tt̄ below m_Q = m_t, Zh below 2 m_Q = m_Z + m_h, and so on.
- **Difference from Evans & Luty Eq. 4.3:** that equation (from Kang, Luty & Nasri Eqs. 5.32–5.35) takes the
  ratios of spin-averaged rates. These give the probability per crossing that an excited pair annihilates,
  but not the channel fractions of a pair that annihilates with certainty. Used as fractions, they give 48%
  invisible annihilations (infracolor 44.7%, νν̄ 3.4%) and 10.6% γγ at the point above.
- **Final state:**
  - Two-body final states are isotropic in the pair rest frame (the spin states are unpolarised) and are
    boosted by p_pair. Three-body states follow the Ore–Powell matrix element.
  - Spin correlations:
    - τ helicities follow the chiral couplings. Pythia8 decays the taus with these helicities
      (τ⁻ polarisation +0.60 at 1 TeV).
    - Top helicities (t t̄ in four helicity combinations) follow the massive chiral couplings.
      t → bW → b f f̄' is generated with the matrix element of a polarised top.
    - In Zγ, ZZ, W⁺W⁻ and Zh, the W and Z decay angles come from the full helicity amplitudes of production
      and decay. For example, the Z of Zγ is transverse, and the W of W⁺W⁻ is longitudinal up to
      corrections of order m_W²/m_Q².
  - Quarks, gluons and charged leptons are showered (QCD and QED) by Pythia8 from half the pair mass.
    Tops are showered first and decayed afterwards. The decay products of W, Z and h are showered from half
    the mass of their parent. The b quark of a top decay is not showered: its colour partner belongs to the
    shower of the t t̄ pair, which the standalone Pythia8 shower call does not support. Pythia8 then hadronises
    and decays, running hadron-level only.
  - h decays with the Pythia8 branching ratios.
  - Infracolor gluons form glueballs that are stable on detector scales: they leave missing energy and no
    secondaries.
- **Seeding:** each annihilation seeds Pythia8 from the Geant4 random engine, so events are reproducible.
- **Products:** Geant4 secondaries of the quirk, created by `QuirkWatcher` at the quirk's post-step point at
  the time of the stop test. The partner is then at most `QuirkStopEnergy`/F away (2.5 cm at Λ = 400 eV, 40 cm at
  100 eV); in the tests at 400 and 1000 eV the two quirks ended a median 0.25 and 0.03 mm apart (max 4 mm). The
  partner is killed at its next step. `StackingAction` (Run 1–3) and `Phase2TrackFilter` (Phase 2) store the
  products as SimTracks like the decay products of a primary (whatever their energy and wherever the pair
  stopped), so their calorimeter hits are attributed to them. They share one SimVertex, whose parent is the quirk
  and whose process type is `DECAY_External` (231). Neutrinos are not tracked unless
  `StackingAction.TrackNeutrino` is set. Soft photons are subject to the usual Russian roulette of
  `StackingAction`.
- **Time limits:** pairs stop after 0.2–3 µs, so `customiseQuirk` raises the SteppingAction and StackingAction
  time limits, and the time up to which `CaloSD` keeps calorimeter hits (`TmaxHit`, `TmaxHits`), to 100 µs when
  annihilation is on. With the defaults (500–2000 ns) most pairs would be killed, and the calorimeter hits of
  annihilations after 500 ns (ECAL barrel, HCAL) or 1000 ns (HGCAL) would be dropped. The raised cut also keeps
  the late hits of the rest of the event (mostly slow neutrons): 4% more ECAL and HGCAL EE hits, up to 48% more in
  HCAL and HGCAL HE-back. The digitisation of hits that late is outside the scope of the simulation step.
- **The quirks themselves are not limited by `MaxTrackTime`:** almost every quirk step ends with the quirk
  suspended (it has used up its string), and SteppingAction checks the time only of tracks that are still alive.
  In a test with a 100 µs limit and no stop test, pairs were still tracked at 200 µs. A pair ends when it stops,
  leaves the envelope, or reaches `SteppingAction.MaxNumberOfStepsOther`.

Not included, and their size: the transverse spin correlations of the τ, top and W/Z decays (azimuthal angles
between the two decays); the off-diagonal top helicity terms; the Z mass in the matrix elements of Z +
infracolor and Zγγ (0.1% of annihilations, corrections of order m_Z²/4m_Q²); the h → WW*, ZZ* angular
correlations (0.2%); ZZγ, ZZZ and other higher-order channels (< 0.01%); the gluon radiation of the b quark
in top decays (the top radiates before it decays).

## Pair production (`QuirkPairProduction`)

Adds `G4hPairProduction` to the quirks. Geant4 sets its cross section to zero below a kinetic energy of
max(0.85 GeV, 8 m) (`G4MuPairProduction`), i.e. 8 TeV for a 1 TeV quirk. In a 250-event test at m_Q = 1 TeV it
limited no step and produced no secondary. It only matters for light quirks.

## Scope and planned developments

The quirk simulation is not complete. What it does not model:
- quirks carrying QCD colour: quirk-hadrons, with their hadronic interactions and charge exchange;
- the de-excitation of the bound pair and its duration. The annihilation is a single step when the stop test
  fires, so `QuirkStopEnergy` and `QuirkStopMomentum` are effective parameters, and excited pairs do not
  annihilate during the oscillation;
- the relaxation of the string: the string is stored as the path the quirks travelled, so a stopped pair keeps
  an unphysical stored energy (see "End of a quirk pair");
- a fast propagation mode: every quirk step is fully transported, which is too slow at low Λ.

Planned developments:
- coloured quirks: quirk-hadrons with hadronic interactions and charge exchange;
- an annihilation model that follows the de-excitation of the bound pair and its duration, including
  annihilation during the oscillation, and replaces the stop-test step;
- a string that relaxes under its tension, as the physical string does when the tension exceeds the matter
  forces, so that a stopped pair keeps no unphysical stored energy;
- a hybrid propagator for low Λ, where full transport is too slow;
- validation against published results;
- validation with the Phase-2 geometry and Run 4 pile-up.

## Tests

- `test/testQuirkAnnihilation.cpp` (no cmsRun):
  - the channel fractions against an independent implementation of the formulas, and channel sampling;
  - the fermion helicity currents;
  - 4-momentum conservation and content of every channel;
  - the τ polarisation (pion energy fraction in τ → πν);
  - the W and Z helicities (lepton angle in W⁺W⁻, Zγ, Zh);
  - the top spin analysing powers of the lepton and the b quark;
  - the matrix-element bounds;
  - reproducibility and thresholds.
- `test/runQuirkUnitTest.sh`: quirk pair gun through `g4SimHits` (Run 3 geometry) and SimTrack bookkeeping.
  `test/quirk_pairgun_cfg.py` also takes `--keepStopped`, `--annihilation` and `--pairProduction`.
