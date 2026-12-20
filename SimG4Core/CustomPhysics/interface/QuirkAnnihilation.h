#ifndef SimG4Core_CustomPhysics_QuirkAnnihilation_H
#define SimG4Core_CustomPhysics_QuirkAnnihilation_H

// Final state of the annihilation of a stopped quirk pair, for quirks that are colour singlets and
// weak-isospin singlets with electric charge (the E' model of Evans & Luty, arXiv:1811.08903).
//
// A stopped pair annihilates with certainty, from the spin state in which it was produced: the quirk
// spins are uncorrelated and conserved during the de-excitation, so 1/4 of the pairs annihilate as a spin
// singlet (1S0) and 3/4 as a spin triplet (3S1), each with its own branching ratios (as positronium).
//   1S0: gamma gamma, Z gamma, Z Z, two infracolor gluons
//   3S1: f fbar (gamma* and Z*), W+ W-, Z h, gamma + two infracolor gluons, Z + two infracolor gluons,
//        three infracolor gluons (N_IC >= 3), three photons, Z gamma gamma
// Rates: Kang, Luty & Nasri (arXiv:0805.4642) section 5.4 and the quarkonium/positronium decay rates,
// with the exact gamma/Z propagators and the fermion, W, Z and h masses; alpha_IC(m_Q) from Evans & Luty
// Eq. (4.2). The two-body directions are isotropic (unpolarised states). Spin correlations: tau and top
// helicities from the chiral couplings, top decays with the top spin, W and Z decays from the helicity
// amplitudes of the production. Quarks and leptons are showered (QCD and QED), hadronised and decayed
// (taus with their helicity) by Pythia8. Infracolor gluons give glueballs that are stable on collider
// scales: no secondaries.

#include "SimG4Core/CustomPhysics/interface/QuirkHelicity.h"

#include "G4LorentzVector.hh"
#include "G4ThreeVector.hh"
#include "globals.hh"

#include <array>
#include <memory>
#include <string>
#include <vector>

namespace Pythia8 {
  class Pythia;
}
class G4DynamicParticle;

class QuirkAnnihilation {
public:
  enum Channel {
    // spin singlet
    kGammaGamma = 0,
    kZGamma,
    kZZ,
    kInfracolor,
    // spin triplet
    kEE,
    kMuMu,
    kTauTau,
    kNuNu,
    kUU,
    kCC,
    kTT,
    kDD,
    kSS,
    kBB,
    kWW,
    kZH,
    kGammaInfracolor,
    kZInfracolor,
    kInfracolor3,
    kGammaGammaGamma,
    kZGammaGamma,
    kNChannels
  };

  // mass and lambda (confinement scale) in G4 units, charge in units of e (sign irrelevant),
  // nIC = N of the SU(N) infracolor group
  QuirkAnnihilation(G4double mass, G4double charge, G4double lambda, G4int nIC, std::vector<std::string> pythiaCommands);
  ~QuirkAnnihilation();

  // branching fractions (sum 1)
  const std::array<G4double, kNChannels>& Weights() const { return m_weights; }
  G4double AlphaIC() const { return m_alphaIC; }
  static const char* ChannelName(G4int ch);
  static bool IsSinglet(G4int ch) { return ch <= kInfracolor; }

  // channel from a uniform random number in [0,1)
  Channel SampleChannel(G4double u) const;

  // final-state particles of a pair with total 4-momentum p4 annihilating into channel ch;
  // seed initialises Pythia8 for this annihilation (taken from the Geant4 random engine)
  void FinalState(Channel ch, const G4LorentzVector& p4, G4int seed, std::vector<G4DynamicParticle*>& out);

  // matrix-element weights above their bound so far (0 unless the bounds are wrong)
  G4int BoundViolations() const { return m_violations; }

private:
  struct Parton {
    int id;
    int col;
    int acol;
    G4LorentzVector p;  // pair rest frame
    G4double m;
    G4double scale;   // shower starting scale
    double pol = 9.;  // helicity (+-1) for taus, 9 = unknown
  };
  // decay of a W or Z: flavours, masses, couplings and momenta (pair rest frame)
  struct VDecay {
    int id1 = 0, id2 = 0;  // fermion, antifermion
    G4double m1 = 0., m2 = 0.;
    double gL = 0., gR = 0.;
    G4LorentzVector q1, q2;
    std::array<quirk::C4, 4> j;  // helicity currents
  };

  void InitPythia();
  double Flat();
  G4ThreeVector Isotropic();
  G4double SelectMass(int id, G4double mMax);
  void PickVDecay(int idV, G4double mV, VDecay& d);
  void SampleVDecay(const G4LorentzVector& k, VDecay& d);
  void AddVDecay(const VDecay& d, std::vector<Parton>& out);
  void AddFermionPair(int id,
                      const G4LorentzVector& q1,
                      const G4LorentzVector& q2,
                      G4double m,
                      G4double scale,
                      std::vector<Parton>& out);

  void SingletVV(Channel ch, G4double mPair, std::vector<Parton>& out);
  void TripletFermions(Channel ch, G4double mPair, std::vector<Parton>& out, std::vector<int>& topHelicities);
  void TripletWW(G4double mPair, std::vector<Parton>& out);
  void TripletZH(G4double mPair, std::vector<Parton>& out);
  void HiggsDecay(const G4LorentzVector& k, std::vector<Parton>& out);
  void ThreeBody(Channel ch, G4double mPair, std::vector<Parton>& out);
  void DecayTops(const std::vector<int>& helicities);

  const G4double m_mass;
  const G4double m_charge;
  const G4double m_lambda;
  const G4int m_nIC;
  const std::vector<std::string> m_pythiaCommands;
  G4double m_alphaIC;
  std::array<G4double, kNChannels> m_weights;
  G4int m_violations = 0;
  std::unique_ptr<Pythia8::Pythia> m_pythia;  // created at the first annihilation of this thread
};

#endif
