#ifndef SimG4Core_CustomPhysics_QuirkHelicity_H
#define SimG4Core_CustomPhysics_QuirkHelicity_H

// Helicity amplitudes for the final states of QuirkAnnihilation: complex four-vectors, the current of a
// fermion pair from two-component spinors (Weyl representation, Peskin & Schroeder conventions),
// polarisation vectors, and the spin-dependent decay t -> b W -> b f f'.

#include "G4LorentzVector.hh"
#include "G4ThreeVector.hh"

#include <array>
#include <complex>
#include <functional>
#include <vector>

namespace quirk {

  using C4 = std::array<std::complex<double>, 4>;  // contravariant components (t, x, y, z)

  C4 toC4(const G4LorentzVector& p);
  // Minkowski product, metric (+,-,-,-), without complex conjugation
  std::complex<double> dot(const C4& a, const C4& b);
  // epsilon_{mu nu rho sigma} a b c d (the sign convention is irrelevant for |amplitude|^2)
  std::complex<double> levi(const C4& a, const C4& b, const C4& c, const C4& d);
  // sum over the polarisations lambda of |eps_lambda(k) . J|^2 = -J.J* + |k.J|^2/k^2 (k massive)
  double polarisationSum(const G4LorentzVector& k, const C4& j);

  // ubar(q1, h1) gamma^mu (gL P_L + gR P_R) v(q2, h2) for the fermion q1 and antifermion q2, treated as massless
  // (|q| is used as the energy); h = +1 or -1 is twice the helicity
  C4 current(const G4LorentzVector& q1, int h1, const G4LorentzVector& q2, int h2, double gL, double gR);
  // the four currents, (h1, h2) = (+,+), (+,-), (-,+), (-,-)
  std::array<C4, 4> currents(const G4LorentzVector& q1, const G4LorentzVector& q2, double gL, double gR);

  // real polarisation vectors of a vector boson of momentum k: two transverse, and the longitudinal one if massive
  std::vector<C4> polarisations(const G4LorentzVector& k, bool massive);

  // t -> b W+ -> b f fbar' (or the charge conjugate) for a top of 4-momentum pt and helicity hel = +1/-1:
  // |M|^2 ~ (pt - sgn m_t s).p_a  (p_b.p_p), with a the T3 = -1/2 member of the W decay (charged lepton or
  // down-type quark, the antiparticle for a top and the particle for an antitop) and p its partner.
  // Masses mW (the W virtuality), mb, ma, mp; flat() returns uniform random numbers in [0,1).
  // Returns the number of trials of the accept-reject; violations counts weights above the bound.
  int decayTop(const G4LorentzVector& pt,
               int sgn,
               int hel,
               double mW,
               double mb,
               double ma,
               double mp,
               const std::function<double()>& flat,
               G4LorentzVector& pb,
               G4LorentzVector& pa,
               G4LorentzVector& pp,
               int& violations);

  // two-body decay of p4 into masses m1, m2 along the direction (cosTheta, phi) of the rest frame
  void twoBody(const G4LorentzVector& p4,
               double m1,
               double m2,
               double cosTheta,
               double phi,
               G4LorentzVector& p1,
               G4LorentzVector& p2);

}  // namespace quirk

#endif
