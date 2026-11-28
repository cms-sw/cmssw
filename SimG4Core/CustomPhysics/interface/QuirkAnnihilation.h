#ifndef SimG4Core_CustomPhysics_QuirkAnnihilation_H
#define SimG4Core_CustomPhysics_QuirkAnnihilation_H

// Final state of the annihilation of a de-excited quirk pair, for quirks that are
// colour singlets with electric charge (the E' model of Evans & Luty, arXiv:1811.08903).
//
// Channels and relative rates, Evans & Luty Eq. (4.3), Kang, Luty & Nasri (arXiv:0805.4642)
// Eqs. (5.32)-(5.35):
//   gamma gamma : f fbar : infracolor = 2 alpha^2 : alpha^2 N_c c_f^2 : (N_IC^2 - 1)/(2 N_IC^2) alpha_IC^2
// with c_f^2 the gamma*/Z* coupling of a weak-isospin singlet quirk to the fermion f
// (s >> m_Z^2), and alpha_IC(m_Q) from Evans & Luty Eq. (4.2).
// Quarks and leptons are showered (QCD and QED) and hadronised by Pythia8; taus and
// short-lived hadrons are decayed by Pythia8; top quarks are decayed to b W first.
// The infracolor channel gives glueballs that are stable on collider scales: no secondaries.
// Not included: Z gamma, Z Z and W+ W- final states.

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
  enum Channel { kGammaGamma = 0, kEE, kMuMu, kTauTau, kNuNu, kUU, kCC, kTT, kDD, kSS, kBB, kInfracolor, kNChannels };

  // mass and lambda (confinement scale) in G4 units, charge in units of e (sign irrelevant),
  // nIC = N of the SU(N) infracolor group
  QuirkAnnihilation(G4double mass, G4double charge, G4double lambda, G4int nIC, std::vector<std::string> pythiaCommands);
  ~QuirkAnnihilation();

  // relative rates (unnormalised) and their sum
  const std::array<G4double, kNChannels>& Weights() const { return m_weights; }
  G4double AlphaIC() const { return m_alphaIC; }
  static const char* ChannelName(G4int ch);

  // channel from a uniform random number in [0,1)
  Channel SampleChannel(G4double u) const;

  // final-state particles of a pair with total 4-momentum p4 annihilating into channel ch;
  // seed initialises Pythia8 for this annihilation (taken from the Geant4 random engine)
  void FinalState(Channel ch, const G4LorentzVector& p4, G4int seed, std::vector<G4DynamicParticle*>& out);

private:
  void InitPythia();
  // two-body decay of p4 into masses m1, m2, isotropic in the rest frame
  static void TwoBody(const G4LorentzVector& p4,
                      G4double m1,
                      G4double m2,
                      G4double cosTheta,
                      G4double phi,
                      G4LorentzVector& p1,
                      G4LorentzVector& p2);

  const G4double m_mass;
  const G4double m_charge;
  const G4double m_lambda;
  const G4int m_nIC;
  const std::vector<std::string> m_pythiaCommands;
  G4double m_alphaIC;
  std::array<G4double, kNChannels> m_weights;
  G4double m_sumWeights;
  std::unique_ptr<Pythia8::Pythia> m_pythia;  // created at the first annihilation of this thread
};

#endif
