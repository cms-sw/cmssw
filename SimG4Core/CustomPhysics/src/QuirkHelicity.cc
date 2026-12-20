#include "SimG4Core/CustomPhysics/interface/QuirkHelicity.h"

#include <CLHEP/Units/PhysicalConstants.h>

#include <algorithm>
#include <cmath>

namespace quirk {

  using cd = std::complex<double>;

  C4 toC4(const G4LorentzVector& p) { return C4{{cd(p.e()), cd(p.px()), cd(p.py()), cd(p.pz())}}; }

  cd dot(const C4& a, const C4& b) { return a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3]; }

  cd levi(const C4& a, const C4& b, const C4& c, const C4& d) {
    // determinant of the rows a, b, c, d
    const C4* r[4] = {&a, &b, &c, &d};
    auto det3 = [&r](int i0, int i1, int i2, int c0, int c1, int c2) {
      return (*r[i0])[c0] * ((*r[i1])[c1] * (*r[i2])[c2] - (*r[i1])[c2] * (*r[i2])[c1]) -
             (*r[i0])[c1] * ((*r[i1])[c0] * (*r[i2])[c2] - (*r[i1])[c2] * (*r[i2])[c0]) +
             (*r[i0])[c2] * ((*r[i1])[c0] * (*r[i2])[c1] - (*r[i1])[c1] * (*r[i2])[c0]);
    };
    return a[0] * det3(1, 2, 3, 1, 2, 3) - a[1] * det3(1, 2, 3, 0, 2, 3) + a[2] * det3(1, 2, 3, 0, 1, 3) -
           a[3] * det3(1, 2, 3, 0, 1, 2);
  }

  double polarisationSum(const G4LorentzVector& k, const C4& j) {
    const double jj = std::norm(j[0]) - std::norm(j[1]) - std::norm(j[2]) - std::norm(j[3]);
    return -jj + std::norm(dot(toC4(k), j)) / k.m2();
  }

  namespace {
    using Spinor = std::array<cd, 2>;

    // helicity eigenstates along the direction n: sigma.n xi_h = h xi_h
    Spinor xi(const G4ThreeVector& n, int h) {
      const double theta = std::acos(std::clamp(n.z(), -1., 1.));
      const double phi = std::atan2(n.y(), n.x());
      const double c = std::cos(0.5 * theta), s = std::sin(0.5 * theta);
      if (h > 0) {
        return Spinor{{cd(c), std::polar(s, phi)}};
      }
      return Spinor{{-std::polar(s, -phi), cd(c)}};
    }

    // a^dagger sigma^mu b (bar = false) or a^dagger sigmabar^mu b (bar = true), sigma^mu = (1, sigma_i)
    C4 sandwich(const Spinor& a, const Spinor& b, bool bar) {
      const cd a0 = std::conj(a[0]), a1 = std::conj(a[1]);
      const cd one = a0 * b[0] + a1 * b[1];
      const cd sx = a0 * b[1] + a1 * b[0];
      const cd sy = a0 * (cd(0, -1) * b[1]) + a1 * (cd(0, 1) * b[0]);
      const cd sz = a0 * b[0] - a1 * b[1];
      const double sg = bar ? -1. : 1.;
      return C4{{one, sg * sx, sg * sy, sg * sz}};
    }
  }  // namespace

  C4 current(const G4LorentzVector& q1, int h1, const G4LorentzVector& q2, int h2, double gL, double gR) {
    // massless spinors (Peskin & Schroeder 3.53, 3.62): u = (sqrt(p.sigma) xi, sqrt(p.sigmabar) xi),
    // v = (sqrt(p.sigma) eta, -sqrt(p.sigmabar) eta) with eta = xi_{-h} for an antifermion of helicity h
    const double e1 = q1.vect().mag(), e2 = q2.vect().mag();
    const G4ThreeVector n1 = q1.vect().unit(), n2 = q2.vect().unit();
    const Spinor x1 = xi(n1, h1), x2 = xi(n2, -h2);
    const double s1 = std::sqrt(2. * e1), s2 = std::sqrt(2. * e2);
    // left-handed (upper) and right-handed (lower) components
    const cd uL = (h1 < 0) ? s1 : 0., uR = (h1 > 0) ? s1 : 0.;
    const cd vL = (h2 > 0) ? s2 : 0., vR = (h2 < 0) ? -s2 : 0.;
    C4 j{};
    if (gL != 0. && uL != 0. && vL != 0.) {
      const C4 l = sandwich(x1, x2, true);
      for (int mu = 0; mu < 4; ++mu) {
        j[mu] += gL * uL * vL * l[mu];
      }
    }
    if (gR != 0. && uR != 0. && vR != 0.) {
      const C4 r = sandwich(x1, x2, false);
      for (int mu = 0; mu < 4; ++mu) {
        j[mu] += gR * uR * vR * r[mu];
      }
    }
    return j;
  }

  std::array<C4, 4> currents(const G4LorentzVector& q1, const G4LorentzVector& q2, double gL, double gR) {
    return std::array<C4, 4>{{current(q1, 1, q2, 1, gL, gR),
                              current(q1, 1, q2, -1, gL, gR),
                              current(q1, -1, q2, 1, gL, gR),
                              current(q1, -1, q2, -1, gL, gR)}};
  }

  std::vector<C4> polarisations(const G4LorentzVector& k, bool massive) {
    std::vector<C4> out;
    const double kk = k.vect().mag();
    if (kk <= 0.) {
      for (int i = 1; i <= 3; ++i) {
        C4 e{};
        e[i] = 1.;
        out.push_back(e);
      }
      return out;
    }
    const G4ThreeVector n = k.vect().unit();
    const G4ThreeVector a = (std::abs(n.x()) < 0.9) ? G4ThreeVector(1, 0, 0) : G4ThreeVector(0, 1, 0);
    const G4ThreeVector e1 = n.cross(a).unit();
    const G4ThreeVector e2 = n.cross(e1);
    out.push_back(toC4(G4LorentzVector(e1, 0.)));
    out.push_back(toC4(G4LorentzVector(e2, 0.)));
    if (massive) {
      const double m = k.m();
      out.push_back(toC4(G4LorentzVector(k.e() / m * n, kk / m)));
    }
    return out;
  }

  void twoBody(const G4LorentzVector& p4,
               double m1,
               double m2,
               double cosTheta,
               double phi,
               G4LorentzVector& p1,
               G4LorentzVector& p2) {
    const double m = p4.m();
    const double pStar =
        std::sqrt(std::max(0., (m * m - (m1 + m2) * (m1 + m2)) * (m * m - (m1 - m2) * (m1 - m2)))) / (2. * m);
    const double sinTheta = std::sqrt(std::max(0., 1. - cosTheta * cosTheta));
    const G4ThreeVector dir(sinTheta * std::cos(phi), sinTheta * std::sin(phi), cosTheta);
    p1 = G4LorentzVector(pStar * dir, std::sqrt(pStar * pStar + m1 * m1));
    p2 = G4LorentzVector(-pStar * dir, std::sqrt(pStar * pStar + m2 * m2));
    const G4ThreeVector boost = p4.boostVector();
    p1.boost(boost);
    p2.boost(boost);
  }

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
               int& violations) {
    const double mt = pt.m();
    const G4ThreeVector n = (pt.vect().mag() > 0.) ? pt.vect().unit() : G4ThreeVector(0, 0, 1);
    // bound in the top rest frame: (pt -+ m s).pa <= 2 mt Ea, pb.pp <= 2 Eb Ep
    const double eb = (mt * mt + mb * mb - mW * mW) / (2. * mt);
    const double ew = mt - eb;
    const double pw = std::sqrt(std::max(0., ew * ew - mW * mW));
    const double ea0 = (mW * mW + ma * ma - mp * mp) / (2. * mW), ep0 = mW - ea0;
    const double q0 = std::sqrt(std::max(0., ea0 * ea0 - ma * ma));
    const double bound = 2. * mt * (ew * ea0 + pw * q0) / mW * 2. * eb * (ew * ep0 + pw * q0) / mW;
    const G4LorentzVector rest(0., 0., 0., mt);
    int trials = 0;
    while (true) {
      ++trials;
      G4LorentzVector w;
      twoBody(rest, mb, mW, 2. * flat() - 1., CLHEP::twopi * flat(), pb, w);
      twoBody(w, ma, mp, 2. * flat() - 1., CLHEP::twopi * flat(), pa, pp);
      const double weight = mt * (pa.e() + sgn * hel * n.dot(pa.vect())) * pb.dot(pp) / bound;
      if (weight > 1.) {
        ++violations;
      }
      if (flat() < weight || trials >= 100000) {
        break;
      }
    }
    const G4ThreeVector boost = pt.boostVector();
    pb.boost(boost);
    pa.boost(boost);
    pp.boost(boost);
    return trials;
  }

}  // namespace quirk
