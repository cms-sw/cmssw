#include "SimG4Core/CustomPhysics/interface/QuirkAnnihilation.h"

#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/Utilities/interface/Exception.h"

#include "G4DynamicParticle.hh"
#include "G4ParticleTable.hh"
#include <CLHEP/Units/SystemOfUnits.h>
#include <CLHEP/Units/PhysicalConstants.h>

#include "Pythia8/Pythia.h"

#include <algorithm>
#include <cmath>
#include <sstream>

using quirk::C4;

namespace {
  // couplings at the scale m_Z; their running to m_Q (alpha: ~1% at 1 TeV) is neglected
  constexpr double kAlpha = 1. / 127.95;
  constexpr double kSin2W = 0.2312;
  // masses for the rates and thresholds, GeV (PDG 2024); the kinematics use the Pythia8 masses and widths
  constexpr double kMZ = 91.188, kMW = 80.369, kMH = 125.20;
  constexpr int kMaxTrials = 100000;

  struct Fermion {
    int id;
    double q;   // electric charge
    double t3;  // weak isospin of the left-handed state
    int nc;     // colours
    bool rightHanded;
    double mass;  // GeV, for the rates and thresholds
  };
  // fermion channels kEE ... kBB
  const Fermion kFermions[10] = {{11, -1., -0.5, 1, true, 0.000511},
                                 {13, -1., -0.5, 1, true, 0.1057},
                                 {15, -1., -0.5, 1, true, 1.777},
                                 {12, 0., 0.5, 1, false, 0.},  // per flavour, three flavours in the rate
                                 {2, 2. / 3, 0.5, 3, true, 0.0022},
                                 {4, 2. / 3, 0.5, 3, true, 1.27},
                                 {6, 2. / 3, 0.5, 3, true, 172.57},
                                 {1, -1. / 3, -0.5, 3, true, 0.0047},
                                 {3, -1. / 3, -0.5, 3, true, 0.093},
                                 {5, -1. / 3, -0.5, 3, true, 4.18}};
  const Fermion& fermion(int ch) { return kFermions[ch - QuirkAnnihilation::kEE]; }

  // couplings A_L, A_R of the fermion f to the vector current of the quirk pair (a weak-isospin singlet) through
  // gamma* and Z*, at the pair mass squared s, normalised to Q_f for photon exchange
  void chiralCouplings(const Fermion& f, double s, double& aL, double& aR) {
    const double sw = std::sqrt(kSin2W), cw = std::sqrt(1. - kSin2W), tw = sw / cw;
    const double rZ = s / (s - kMZ * kMZ);
    const double gL = (f.t3 - f.q * kSin2W) / (sw * cw), gR = -f.q * kSin2W / (sw * cw);
    aL = f.q - tw * gL * rZ;
    aR = f.rightHanded ? f.q - tw * gR * rZ : 0.;
  }

  // Z couplings of a fermion (common factor dropped): T3 - Q sin^2, -Q sin^2
  void zCouplings(int id, double& gL, double& gR) {
    const int a = std::abs(id);
    const bool up = (a % 2 == 0);
    const double q = (a <= 6) ? (up ? 2. / 3 : -1. / 3) : (up ? 0. : -1.);
    const double t3 = up ? 0.5 : -0.5;
    gL = t3 - q * kSin2W;
    gR = -q * kSin2W;
  }

  bool isQuark(int id) { return std::abs(id) >= 1 && std::abs(id) <= 6; }
  bool isChargedLepton(int id) { return std::abs(id) == 11 || std::abs(id) == 13 || std::abs(id) == 15; }

  // Ore-Powell matrix element of a 3S1 state into three massless vector bosons, x_i = 2 E_i / M; each term is
  // ((1 - cos theta_jk)/2)^2, so the sum is at most 3
  double orePowell(double x1, double x2, double x3) {
    auto t = [](double xi, double xj, double xk) {
      const double r = (1. - xi) / (xj * xk);
      return r * r;
    };
    return t(x1, x2, x3) + t(x2, x1, x3) + t(x3, x1, x2);
  }

  C4 add(const C4& a, const C4& b, double sb = 1.) {
    return C4{{a[0] + sb * b[0], a[1] + sb * b[1], a[2] + sb * b[2], a[3] + sb * b[3]}};
  }
}  // namespace

QuirkAnnihilation::QuirkAnnihilation(
    G4double mass, G4double charge, G4double lambda, G4int nIC, std::vector<std::string> pythiaCommands)
    : m_mass(mass),
      m_charge(std::abs(charge)),
      m_lambda(lambda),
      m_nIC(nIC),
      m_pythiaCommands(std::move(pythiaCommands)) {
  if (m_mass <= 0. || m_lambda <= 0. || m_nIC < 2 || m_charge <= 0.) {
    throw cms::Exception("Configuration")
        << "QuirkAnnihilation: invalid mass " << m_mass / CLHEP::GeV << " GeV, Lambda " << m_lambda / CLHEP::eV
        << " eV, N_IC " << m_nIC << " or charge " << m_charge;
  }
  // Evans & Luty Eq. (4.2)
  m_alphaIC = 4. * CLHEP::pi / (1. + 22. / 3. * m_nIC * std::log(4. * m_mass / m_lambda));

  const double m = m_mass / CLHEP::GeV, mPair = 2. * m, s = mPair * mPair;
  const double e2 = m_charge * m_charge, n = m_nIC, a2IC = m_alphaIC * m_alphaIC;
  const double tw2 = kSin2W / (1. - kSin2W), x = kMZ * kMZ / s, rZ = s / (s - kMZ * kMZ);
  const double pi2m9 = CLHEP::pi * CLHEP::pi - 9.;
  std::array<double, kNChannels> rate{};
  // spin singlet, relative rates (quarkonium: Gamma(gg)/Gamma(gamma gamma) = 2 alpha_s^2/(9 e_Q^4 alpha^2) for SU(3))
  rate[kGammaGamma] = 1.;
  if (mPair > kMZ) {
    rate[kZGamma] = 2. * tw2 * (1. - x);
  }
  if (m > kMZ) {
    rate[kZZ] = tw2 * tw2 * std::pow(1. - 4. * x, 1.5) / ((1. - 2. * x) * (1. - 2. * x));
  }
  rate[kInfracolor] = (n * n - 1.) / (4. * n * n) * a2IC / (kAlpha * kAlpha * e2 * e2);
  // spin triplet, in units of Gamma(e+e-) through a photon alone
  for (int ch = kEE; ch <= kBB; ++ch) {
    const Fermion& f = fermion(ch);
    if (m <= f.mass) {
      continue;  // closed below threshold (tt for m_Q < m_t)
    }
    double aL, aR;
    chiralCouplings(f, s, aL, aR);
    const double v = 0.5 * (aL + aR), a = 0.5 * (aR - aL);
    const double beta = std::sqrt(1. - f.mass * f.mass / (m * m));
    rate[ch] = f.nc * (v * v * beta * (3. - beta * beta) / 2. + a * a * beta * beta * beta) * (ch == kNuNu ? 3. : 1.);
  }
  if (m > kMW) {
    const double y = kMW * kMW / s;
    rate[kWW] = (1. - rZ) * (1. - rZ) * s * s / (16. * std::pow(kMW, 4)) * std::pow(1. - 4. * y, 1.5) *
                (1. + 20. * y + 12. * y * y);
  }
  if (mPair > kMZ + kMH) {
    const double k = std::sqrt((s - (kMZ + kMH) * (kMZ + kMH)) * (s - (kMZ - kMH) * (kMZ - kMH))) / (2. * mPair);
    const double aZh = kMZ * s / ((1. - kSin2W) * (s - kMZ * kMZ));
    rate[kZH] = aZh * aZh * k * (3. + k * k / (kMZ * kMZ)) / (2. * std::pow(mPair, 3));
  }
  // quarkonium/positronium: Gamma(3 gamma)/Gamma(e+e-) = 4 (pi^2 - 9) alpha e_Q^4 / (3 pi); colour factors of
  // gamma g g and g g g for an SU(N) singlet pair
  rate[kGammaInfracolor] = (n * n - 1.) / (n * n) * pi2m9 * a2IC / (CLHEP::pi * kAlpha);
  rate[kInfracolor3] = rate[kGammaInfracolor] * (n * n - 4.) / (12. * n) * m_alphaIC / (e2 * kAlpha);
  rate[kGammaGammaGamma] = 4. * pi2m9 * kAlpha * e2 * e2 / (3. * CLHEP::pi);
  if (mPair > kMZ) {
    // Z mass neglected in these matrix elements (corrections of order m_Z^2/(4 m_Q^2))
    rate[kZInfracolor] = rate[kGammaInfracolor] * tw2;
    rate[kZGammaGamma] = rate[kGammaGammaGamma] * 3. * tw2;
  }
  double sumS = 0., sumT = 0.;
  for (int ch = 0; ch < kNChannels; ++ch) {
    (IsSinglet(ch) ? sumS : sumT) += rate[ch];
  }
  for (int ch = 0; ch < kNChannels; ++ch) {
    m_weights[ch] = IsSinglet(ch) ? 0.25 * rate[ch] / sumS : 0.75 * rate[ch] / sumT;
  }
  std::ostringstream os;
  os << "QuirkAnnihilation: alpha_IC(m_Q) = " << m_alphaIC << ", channel fractions:";
  for (int ch = 0; ch < kNChannels; ++ch) {
    os << ' ' << ChannelName(ch) << ' ' << m_weights[ch];
  }
  edm::LogVerbatim("SimG4CoreCustomPhysics") << os.str();
}

QuirkAnnihilation::~QuirkAnnihilation() = default;

const char* QuirkAnnihilation::ChannelName(G4int ch) {
  static const char* names[kNChannels] = {"gammagamma",
                                          "Zgamma",
                                          "ZZ",
                                          "infracolor",
                                          "ee",
                                          "mumu",
                                          "tautau",
                                          "nunu",
                                          "uu",
                                          "cc",
                                          "tt",
                                          "dd",
                                          "ss",
                                          "bb",
                                          "WW",
                                          "Zh",
                                          "gamma+infracolor",
                                          "Z+infracolor",
                                          "infracolor3",
                                          "gammagammagamma",
                                          "Zgammagamma"};
  return (ch >= 0 && ch < kNChannels) ? names[ch] : "unknown";
}

QuirkAnnihilation::Channel QuirkAnnihilation::SampleChannel(G4double u) const {
  double r = u;
  int last = 0;
  for (int ch = 0; ch < kNChannels; ++ch) {
    if (m_weights[ch] <= 0.) {
      continue;
    }
    last = ch;
    if (r < m_weights[ch]) {
      return static_cast<Channel>(ch);
    }
    r -= m_weights[ch];
  }
  return static_cast<Channel>(last);
}

void QuirkAnnihilation::InitPythia() {
  m_pythia = std::make_unique<Pythia8::Pythia>("../share/Pythia8/xmldoc", false);
  for (const char* s : {"ProcessLevel:all = off",
                        "Print:quiet = on",
                        "Random:setSeed = on",
                        "ParticleDecays:limitTau0 = on",
                        "ParticleDecays:tau0Max = 10",
                        // taus decay with the helicity set in the event record (+-1)
                        "TauDecays:externalMode = 0"}) {
    m_pythia->readString(s);
  }
  for (const auto& s : m_pythiaCommands) {
    m_pythia->readString(s);
  }
  if (!m_pythia->init()) {
    throw cms::Exception("Configuration") << "QuirkAnnihilation: Pythia8 initialisation failed";
  }
}

double QuirkAnnihilation::Flat() { return m_pythia->rndm.flat(); }

G4ThreeVector QuirkAnnihilation::Isotropic() {
  const double c = 2. * Flat() - 1., phi = CLHEP::twopi * Flat();
  const double sn = std::sqrt(std::max(0., 1. - c * c));
  return G4ThreeVector(sn * std::cos(phi), sn * std::sin(phi), c);
}

G4double QuirkAnnihilation::SelectMass(int id, G4double mMax) {
  for (int i = 0; i < 1000; ++i) {
    const G4double mm = m_pythia->particleData.mSel(id) * CLHEP::GeV;
    if (mm < mMax) {
      return mm;
    }
  }
  return std::min(m_pythia->particleData.m0(id) * CLHEP::GeV, 0.99 * mMax);
}

void QuirkAnnihilation::PickVDecay(int idV, G4double mV, VDecay& d) {
  // the partial widths of a resonance are evaluated at mV (at the default 0 every channel is closed)
  Pythia8::ParticleDataEntryPtr entry = m_pythia->particleData.particleDataEntryPtr(std::abs(idV));
  const int sgn = (idV > 0) ? 1 : -1;
  entry->preparePick(idV, mV / CLHEP::GeV);
  const Pythia8::DecayChannel& dc = entry->pickChannel();
  int a = dc.product(0) * sgn, b = dc.product(1) * sgn;
  if (a < 0) {
    std::swap(a, b);
  }
  d.id1 = a;
  d.id2 = b;
  d.m1 = m_pythia->particleData.m0(a) * CLHEP::GeV;
  d.m2 = m_pythia->particleData.m0(b) * CLHEP::GeV;
  if (std::abs(idV) == 24) {
    d.gL = 1.;
    d.gR = 0.;
  } else {
    zCouplings(a, d.gL, d.gR);
  }
}

void QuirkAnnihilation::SampleVDecay(const G4LorentzVector& k, VDecay& d) {
  // isotropic in the boson rest frame; the currents use massless copies of the two momenta
  const G4double mV = k.m();
  const G4double pStar =
      std::sqrt(std::max(0., (mV * mV - (d.m1 + d.m2) * (d.m1 + d.m2)) * (mV * mV - (d.m1 - d.m2) * (d.m1 - d.m2)))) /
      (2. * mV);
  const G4ThreeVector dir = Isotropic();
  d.q1 = G4LorentzVector(pStar * dir, std::sqrt(pStar * pStar + d.m1 * d.m1));
  d.q2 = G4LorentzVector(-pStar * dir, std::sqrt(pStar * pStar + d.m2 * d.m2));
  G4LorentzVector p1(pStar * dir, pStar), p2(-pStar * dir, pStar);
  const G4ThreeVector boost = k.boostVector();
  for (G4LorentzVector* p : {&d.q1, &d.q2, &p1, &p2}) {
    p->boost(boost);
  }
  d.j = quirk::currents(p1, p2, d.gL, d.gR);
}

void QuirkAnnihilation::AddFermionPair(int id,
                                       const G4LorentzVector& q1,
                                       const G4LorentzVector& q2,
                                       G4double m,
                                       G4double scale,
                                       std::vector<Parton>& out) {
  const int col = isQuark(id) ? m_pythia->event.nextColTag() : 0;
  out.push_back(Parton{id, col, 0, q1, m, scale});
  out.push_back(Parton{-id, 0, col, q2, m, scale});
}

void QuirkAnnihilation::AddVDecay(const VDecay& d, std::vector<Parton>& out) {
  const G4double scale = 0.5 * (d.q1 + d.q2).m();
  const int col = (isQuark(d.id1) && isQuark(d.id2)) ? m_pythia->event.nextColTag() : 0;
  out.push_back(Parton{d.id1, col, 0, d.q1, d.m1, scale});
  out.push_back(Parton{d.id2, 0, col, d.q2, d.m2, scale});
}

void QuirkAnnihilation::SingletVV(Channel ch, G4double mPair, std::vector<Parton>& out) {
  // 1S0 -> V1 V2: amplitude eps_{mu nu rho sigma} e1 e2 k1 k2 (t- and u-channel quirk exchange)
  const bool zz = (ch == kZZ);
  const G4double m1 = SelectMass(23, mPair);
  const G4double m2 = zz ? SelectMass(23, mPair - m1) : 0.;
  VDecay d1, d2;
  PickVDecay(23, m1, d1);
  if (zz) {
    PickVDecay(23, m2, d2);
  }
  const G4ThreeVector dir = Isotropic();
  G4LorentzVector k1, k2;
  quirk::twoBody(G4LorentzVector(0., 0., 0., mPair), m1, m2, dir.z(), dir.phi(), k1, k2);
  const C4 c1 = quirk::toC4(k1), c2 = quirk::toC4(k2);
  const std::vector<C4> e1 = quirk::polarisations(k1, true), e2 = quirk::polarisations(k2, zz);
  // bound: |M|^2 <= (sum over boson polarisations of |M_production|^2) x (sum over polarisations of |e.J|^2)
  double prod = 0.;
  for (const C4& a : e1) {
    for (const C4& b : e2) {
      prod += std::norm(quirk::levi(a, b, c1, c2));
    }
  }
  for (int trial = 1;; ++trial) {
    SampleVDecay(k1, d1);
    double cs = 0., me = 0.;
    for (const C4& j : d1.j) {
      cs += quirk::polarisationSum(k1, j);
    }
    if (zz) {
      SampleVDecay(k2, d2);
      double cs2 = 0.;
      for (const C4& j : d2.j) {
        cs2 += quirk::polarisationSum(k2, j);
      }
      cs *= cs2;
      for (const C4& j1 : d1.j) {
        for (const C4& j2 : d2.j) {
          me += std::norm(quirk::levi(j1, j2, c1, c2));
        }
      }
    } else {
      for (const C4& j1 : d1.j) {
        for (const C4& b : e2) {
          me += std::norm(quirk::levi(j1, b, c1, c2));
        }
      }
    }
    const double w = me / (prod * cs);
    if (w > 1. + 1e-9) {
      ++m_violations;
    }
    if (Flat() < w || trial >= kMaxTrials) {
      break;
    }
  }
  AddVDecay(d1, out);
  if (zz) {
    AddVDecay(d2, out);
  } else {
    out.push_back(Parton{22, 0, 0, k2, 0., 0.});
  }
}

void QuirkAnnihilation::TripletFermions(Channel ch,
                                        G4double mPair,
                                        std::vector<Parton>& out,
                                        std::vector<int>& topHelicities) {
  const Fermion& f = fermion(ch);
  int id = f.id;
  if (ch == kNuNu) {
    id = 12 + 2 * int(3. * Flat());
  }
  G4double m1, m2;
  if (ch == kTT) {
    m1 = SelectMass(6, mPair);
    m2 = SelectMass(6, mPair - m1);
  } else {
    m1 = m2 = m_pythia->particleData.m0(id) * CLHEP::GeV;
  }
  const G4ThreeVector dir = Isotropic();
  G4LorentzVector q1, q2;
  quirk::twoBody(G4LorentzVector(0., 0., 0., mPair), m1, m2, dir.z(), dir.phi(), q1, q2);
  const int col = isQuark(id) ? m_pythia->event.nextColTag() : 0;
  const G4double scale = 0.5 * mPair;
  out.push_back(Parton{id, col, 0, q1, m1, scale});
  out.push_back(Parton{-id, 0, col, q2, m2, scale});
  double aL, aR;
  chiralCouplings(f, mPair * mPair / (CLHEP::GeV * CLHEP::GeV), aL, aR);
  if (ch == kTauTau) {
    // helicity of the tau- from its chirality (m_tau/m_Q neglected); the tau+ has the opposite helicity
    const int hel = (Flat() * (aL * aL + aR * aR) < aR * aR) ? 1 : -1;
    out[out.size() - 2].pol = hel;
    out.back().pol = -hel;
  } else if (ch == kTT) {
    // helicities (t, tbar) of a massive pair from a vector current, averaged over the direction:
    // (+,-) (v + beta a)^2, (-,+) (v - beta a)^2, (+,+) and (-,-) (1 - beta^2) v^2 / 2 each
    const double v = 0.5 * (aL + aR), a = 0.5 * (aR - aL), beta = q1.beta();
    const double w[4] = {(v + beta * a) * (v + beta * a),
                         (v - beta * a) * (v - beta * a),
                         0.5 * (1. - beta * beta) * v * v,
                         0.5 * (1. - beta * beta) * v * v};
    double r = Flat() * (w[0] + w[1] + w[2] + w[3]);
    int i = 0;
    while (i < 3 && r >= w[i]) {
      r -= w[i];
      ++i;
    }
    const int ht[4] = {1, -1, 1, -1}, htb[4] = {-1, 1, 1, -1};
    topHelicities = {ht[i], htb[i]};
  }
}

void QuirkAnnihilation::TripletWW(G4double mPair, std::vector<Parton>& out) {
  // 3S1 -> gamma*/Z* -> W+ W-: Yang-Mills vertex; the gamma and Z contributions differ only by the propagator
  const G4double m1 = SelectMass(24, mPair);
  const G4double m2 = SelectMass(24, mPair - m1);
  VDecay dp, dm;
  PickVDecay(24, m1, dp);
  PickVDecay(-24, m2, dm);
  const G4ThreeVector dir = Isotropic();
  G4LorentzVector k1, k2;
  quirk::twoBody(G4LorentzVector(0., 0., 0., mPair), m1, m2, dir.z(), dir.phi(), k1, k2);
  const C4 c1 = quirk::toC4(k1), c2 = quirk::toC4(k2), cp = quirk::toC4(G4LorentzVector(0., 0., 0., mPair));
  const C4 pk1 = add(cp, c1), k21 = add(c2, c1, -1.), mk2p = add(add(C4{}, c2, -1.), cp, -1.);
  auto amp = [&](const C4& ev, const C4& a, const C4& b) {
    return quirk::dot(ev, a) * quirk::dot(pk1, b) + quirk::dot(a, b) * quirk::dot(k21, ev) +
           quirk::dot(b, ev) * quirk::dot(mk2p, a);
  };
  const std::vector<C4> ev = quirk::polarisations(G4LorentzVector(0., 0., 0., mPair), true);
  const std::vector<C4> e1 = quirk::polarisations(k1, true), e2 = quirk::polarisations(k2, true);
  double prod = 0.;
  for (const C4& v : ev) {
    for (const C4& a : e1) {
      for (const C4& b : e2) {
        prod += std::norm(amp(v, a, b));
      }
    }
  }
  for (int trial = 1;; ++trial) {
    SampleVDecay(k1, dp);
    SampleVDecay(k2, dm);
    double c1s = 0., c2s = 0., me = 0.;
    for (int h = 0; h < 4; ++h) {
      c1s += quirk::polarisationSum(k1, dp.j[h]);
      c2s += quirk::polarisationSum(k2, dm.j[h]);
    }
    for (const C4& v : ev) {
      for (const C4& j1 : dp.j) {
        for (const C4& j2 : dm.j) {
          me += std::norm(amp(v, j1, j2));
        }
      }
    }
    const double w = me / (prod * c1s * c2s);
    if (w > 1. + 1e-9) {
      ++m_violations;
    }
    if (Flat() < w || trial >= kMaxTrials) {
      break;
    }
  }
  AddVDecay(dp, out);
  AddVDecay(dm, out);
}

void QuirkAnnihilation::TripletZH(G4double mPair, std::vector<Parton>& out) {
  // 3S1 -> Z* -> Z h: amplitude eps_V . e_Z
  const G4double mh = SelectMass(25, mPair);
  const G4double mz = SelectMass(23, mPair - mh);
  VDecay dz;
  PickVDecay(23, mz, dz);
  const G4ThreeVector dir = Isotropic();
  G4LorentzVector k1, k2;
  quirk::twoBody(G4LorentzVector(0., 0., 0., mPair), mz, mh, dir.z(), dir.phi(), k1, k2);
  const std::vector<C4> ev = quirk::polarisations(G4LorentzVector(0., 0., 0., mPair), true);
  const std::vector<C4> ez = quirk::polarisations(k1, true);
  double prod = 0.;
  for (const C4& v : ev) {
    for (const C4& a : ez) {
      prod += std::norm(quirk::dot(v, a));
    }
  }
  for (int trial = 1;; ++trial) {
    SampleVDecay(k1, dz);
    double cs = 0., me = 0.;
    for (const C4& j : dz.j) {
      cs += quirk::polarisationSum(k1, j);
      for (const C4& v : ev) {
        me += std::norm(quirk::dot(v, j));
      }
    }
    const double w = me / (prod * cs);
    if (w > 1. + 1e-9) {
      ++m_violations;
    }
    if (Flat() < w || trial >= kMaxTrials) {
      break;
    }
  }
  AddVDecay(dz, out);
  HiggsDecay(k2, out);
}

void QuirkAnnihilation::HiggsDecay(const G4LorentzVector& k, std::vector<Parton>& out) {
  // two-body decays with the Pythia8 branching ratios, isotropic (spin 0); in h -> W W*, Z Z* the boson masses
  // follow Breit-Wigner x phase space and the W and Z decays are isotropic
  Pythia8::ParticleDataEntryPtr entry = m_pythia->particleData.particleDataEntryPtr(25);
  entry->preparePick(25, k.m() / CLHEP::GeV);
  const Pythia8::DecayChannel& dc = entry->pickChannel();
  int a = dc.product(0), b = dc.product(1);
  if (a < 0) {
    std::swap(a, b);
  }
  const G4double mh = k.m(), scale = 0.5 * mh;
  const bool bosons = (std::abs(a) == 23 || std::abs(a) == 24) && (std::abs(b) == 23 || std::abs(b) == 24);
  G4double ma = (a == 22) ? 0. : m_pythia->particleData.m0(a) * CLHEP::GeV;
  G4double mb = (b == 22) ? 0. : m_pythia->particleData.m0(b) * CLHEP::GeV;
  if (bosons || a == 23 || b == 23) {
    for (int trial = 1;; ++trial) {
      ma = (a == 22) ? 0. : SelectMass(std::abs(a), mh);
      mb = (b == 22) ? 0. : SelectMass(std::abs(b), mh - ma);
      const G4double p =
          std::sqrt(std::max(0., (mh * mh - (ma + mb) * (ma + mb)) * (mh * mh - (ma - mb) * (ma - mb)))) / (2. * mh);
      if (Flat() < p / (0.5 * mh) || trial >= kMaxTrials) {
        break;
      }
    }
  }
  const G4ThreeVector dir = Isotropic();
  G4LorentzVector pa, pb;
  quirk::twoBody(k, ma, mb, dir.z(), dir.phi(), pa, pb);
  for (int i = 0; i < 2; ++i) {
    const int id = (i == 0) ? a : b;
    const G4LorentzVector& p = (i == 0) ? pa : pb;
    if (std::abs(id) == 23 || std::abs(id) == 24) {
      VDecay d;
      PickVDecay(id, p.m(), d);
      SampleVDecay(p, d);
      AddVDecay(d, out);
    } else if (id == 22) {
      out.push_back(Parton{22, 0, 0, p, 0., 0.});
    }
  }
  if (a == 21 && b == 21) {
    const int c1 = m_pythia->event.nextColTag(), c2 = m_pythia->event.nextColTag();
    out.push_back(Parton{21, c1, c2, pa, 0., scale});
    out.push_back(Parton{21, c2, c1, pb, 0., scale});
  } else if (a > 0 && b == -a) {
    AddFermionPair(a, pa, pb, ma, scale, out);
    if (a == 15) {
      // spin 0: the two taus have the same helicity
      const int hel = (Flat() < 0.5) ? 1 : -1;
      out[out.size() - 2].pol = hel;
      out.back().pol = hel;
    }
  }
}

void QuirkAnnihilation::ThreeBody(Channel ch, G4double mPair, std::vector<Parton>& out) {
  // Ore-Powell matrix element (massless bodies, flat Dalitz plot), body 0 carries the Z when there is one
  double x[3];
  for (int trial = 1;; ++trial) {
    x[0] = Flat();
    x[1] = Flat();
    x[2] = 2. - x[0] - x[1];
    if (x[2] > 1.) {
      continue;
    }
    if (3. * Flat() < orePowell(x[0], x[1], x[2]) || trial >= kMaxTrials) {
      break;
    }
  }
  // momenta in the rest frame: body 0 along a random direction, body 1 at the angle fixed by the energies
  const G4ThreeVector n0 = Isotropic();
  const double c01 = std::clamp((x[2] * x[2] - x[0] * x[0] - x[1] * x[1]) / (2. * x[0] * x[1]), -1., 1.);
  const G4ThreeVector perp = n0.orthogonal().unit().rotate(CLHEP::twopi * Flat(), n0);
  const G4ThreeVector n1 = c01 * n0 + std::sqrt(std::max(0., 1. - c01 * c01)) * perp;
  const double h = 0.5 * mPair;
  G4ThreeVector p[3] = {x[0] * h * n0, x[1] * h * n1, G4ThreeVector()};
  p[2] = -p[0] - p[1];
  const bool withZ = (ch == kZInfracolor || ch == kZGammaGamma);
  G4double mz = 0.;
  if (withZ) {
    // give body 0 the Z mass by scaling the three momenta: sqrt(l^2 p0^2 + mZ^2) + l (|p1| + |p2|) = M
    mz = SelectMass(23, mPair);
    double lo = 0., hi = 1.;
    for (int i = 0; i < 60; ++i) {
      const double l = 0.5 * (lo + hi);
      ((std::sqrt(l * l * p[0].mag2() + mz * mz) + l * (p[1].mag() + p[2].mag()) > mPair) ? hi : lo) = l;
    }
    for (auto& v : p) {
      v *= lo;
    }
  }
  const G4LorentzVector k0(p[0], std::sqrt(p[0].mag2() + mz * mz));
  if (withZ) {
    VDecay d;
    PickVDecay(23, mz, d);
    SampleVDecay(k0, d);
    AddVDecay(d, out);
  } else {
    out.push_back(Parton{22, 0, 0, k0, 0., 0.});
  }
  if (ch == kGammaGammaGamma || ch == kZGammaGamma) {
    out.push_back(Parton{22, 0, 0, G4LorentzVector(p[1], p[1].mag()), 0., 0.});
    out.push_back(Parton{22, 0, 0, G4LorentzVector(p[2], p[2].mag()), 0., 0.});
  }
  // gamma/Z + infracolor: bodies 1 and 2 are infracolor gluons (invisible)
}

void QuirkAnnihilation::DecayTops(const std::vector<int>& helicities) {
  // after the shower of the t tbar pair: t -> b W+, W+ -> f fbar' with the top spin (helicity), then the shower
  // of the decay products
  Pythia8::Event& ev = m_pythia->event;
  const int iBeg = ev.size();
  std::vector<std::array<int, 3>> links;  // top, first and last decay product
  for (int i = 1; i < iBeg; ++i) {
    if (!ev[i].isFinal() || ev[i].idAbs() != 6) {
      continue;
    }
    const int sgn = (ev[i].id() > 0) ? 1 : -1;
    const int hel = helicities[sgn > 0 ? 0 : 1];
    const double gev = CLHEP::GeV;
    const G4LorentzVector pt(ev[i].px() * gev, ev[i].py() * gev, ev[i].pz() * gev, ev[i].e() * gev);
    const G4double mt = pt.m();
    const G4double mb = m_pythia->particleData.m0(5) * gev;
    const G4double mW = SelectMass(24, mt - mb);
    Pythia8::ParticleDataEntryPtr w = m_pythia->particleData.particleDataEntryPtr(24);
    w->preparePick(24 * sgn, mW / CLHEP::GeV);
    const Pythia8::DecayChannel& dc = w->pickChannel();
    int ia = dc.product(0) * sgn, ip = dc.product(1) * sgn;
    // a: the T3 = -1/2 member, antiparticle for a top (l+, dbar), particle for an antitop (l-, d)
    if ((ia > 0) == (sgn > 0)) {
      std::swap(ia, ip);
    }
    const G4double ma = m_pythia->particleData.m0(ia) * gev, mp = m_pythia->particleData.m0(ip) * gev;
    G4LorentzVector pb, pa, pp;
    quirk::decayTop(pt, sgn, hel, mW, mb, ma, mp, [this]() { return Flat(); }, pb, pa, pp, m_violations);
    const int cw = (isQuark(ia) && isQuark(ip)) ? ev.nextColTag() : 0;
    auto add = [&ev](int id, int col, int acol, const G4LorentzVector& p, double m, double scale) {
      return ev.append(id,
                       23,
                       col,
                       acol,
                       p.x() / CLHEP::GeV,
                       p.y() / CLHEP::GeV,
                       p.z() / CLHEP::GeV,
                       p.e() / CLHEP::GeV,
                       m / CLHEP::GeV,
                       scale / CLHEP::GeV);
    };
    const int i1 = add(5 * sgn, ev[i].col(), ev[i].acol(), pb, mb, 0.5 * mt);
    add(ia, (cw && ia > 0) ? cw : 0, (cw && ia < 0) ? cw : 0, pa, ma, 0.5 * mW);
    const int i3 = add(ip, (cw && ip > 0) ? cw : 0, (cw && ip < 0) ? cw : 0, pp, mp, 0.5 * mW);
    ev[i].statusNeg();
    links.push_back({{i, i1, i3}});
  }
  // shower of the W decay products, each W separately (a colour singlet, or two leptons). The b quark is not
  // showered here: its colour partner belongs to the shower of the t tbar pair, outside this range, which the
  // standalone forceTimeShower does not support (it fails in about 2% of the events at m_Q = 250 GeV); the top
  // has radiated before its decay.
  for (const auto& l : links) {
    if (isQuark(ev[l[1] + 1].id()) || isChargedLepton(ev[l[1] + 1].id()) || isChargedLepton(ev[l[2]].id())) {
      m_pythia->forceTimeShower(l[1] + 1, l[2], 0.5 * (ev[l[1] + 1].p() + ev[l[2]].p()).mCalc());
    }
  }
  // the top -> b f fbar' history, set after the showers (with it, forceTimeShower would treat the products as a
  // resonance decay of a parton system that this standalone use does not set up); without it the hadronisation
  // fails to trace the colour of the top
  for (const auto& l : links) {
    ev[l[0]].daughters(l[1], l[2]);
    for (int j = l[1]; j <= l[2]; ++j) {
      ev[j].mothers(l[0], l[0]);
    }
  }
}

void QuirkAnnihilation::FinalState(Channel ch,
                                   const G4LorentzVector& p4,
                                   G4int seed,
                                   std::vector<G4DynamicParticle*>& out) {
  if (ch == kInfracolor || ch == kInfracolor3) {
    return;  // glueballs stable on collider scales: missing energy
  }
  if (!m_pythia) {
    InitPythia();
  }
  Pythia8::Pythia& py = *m_pythia;
  py.rndm.init(1 + std::abs(seed) % 900000000);
  Pythia8::Event& ev = py.event;
  const double gev = CLHEP::GeV;
  const G4double mPair = p4.m();

  for (int attempt = 0; attempt < 10; ++attempt) {
    ev.reset();
    // 1. the final state of the annihilation in the pair rest frame
    std::vector<Parton> partons;
    std::vector<int> topHelicities;
    if (ch == kGammaGamma) {
      const G4ThreeVector dir = Isotropic();
      G4LorentzVector k1, k2;
      quirk::twoBody(G4LorentzVector(0., 0., 0., mPair), 0., 0., dir.z(), dir.phi(), k1, k2);
      partons.push_back(Parton{22, 0, 0, k1, 0., 0.});
      partons.push_back(Parton{22, 0, 0, k2, 0., 0.});
    } else if (ch == kZGamma || ch == kZZ) {
      SingletVV(ch, mPair, partons);
    } else if (ch >= kEE && ch <= kBB) {
      TripletFermions(ch, mPair, partons, topHelicities);
    } else if (ch == kWW) {
      TripletWW(mPair, partons);
    } else if (ch == kZH) {
      TripletZH(mPair, partons);
    } else {
      ThreeBody(ch, mPair, partons);
    }
    // 2. to the lab frame; QCD and QED final-state radiation (tops first, then their decay products),
    // hadronisation and decays
    const G4ThreeVector boost = p4.boostVector();
    double scaleMax = 0.;
    bool radiates = false;
    for (const Parton& pa : partons) {
      G4LorentzVector p = pa.p;
      p.boost(boost);
      ev.append(pa.id,
                23,
                pa.col,
                pa.acol,
                p.x() / gev,
                p.y() / gev,
                p.z() / gev,
                p.e() / gev,
                pa.m / gev,
                pa.scale / gev,
                pa.pol);
      scaleMax = std::max(scaleMax, pa.scale / gev);
      radiates = radiates || isQuark(pa.id) || pa.id == 21 || isChargedLepton(pa.id);
    }
    if (radiates) {
      py.forceTimeShower(1, ev.size() - 1, scaleMax);
    }
    if (!topHelicities.empty()) {
      DecayTops(topHelicities);
    }
    if (!py.next()) {
      continue;
    }
    G4ParticleTable* table = G4ParticleTable::GetParticleTable();
    for (int i = 0; i < ev.size(); ++i) {
      if (!ev[i].isFinal()) {
        continue;
      }
      const G4ParticleDefinition* def = table->FindParticle(ev[i].id());
      if (nullptr == def) {
        edm::LogWarning("SimG4CoreCustomPhysics") << "QuirkAnnihilation: no Geant4 particle for PDG " << ev[i].id();
        continue;
      }
      out.push_back(new G4DynamicParticle(
          def, G4LorentzVector(ev[i].px() * gev, ev[i].py() * gev, ev[i].pz() * gev, ev[i].e() * gev)));
    }
    return;
  }
  edm::LogWarning("SimG4CoreCustomPhysics")
      << "QuirkAnnihilation: Pythia8 failed for channel " << ChannelName(ch) << "; no secondaries";
}
