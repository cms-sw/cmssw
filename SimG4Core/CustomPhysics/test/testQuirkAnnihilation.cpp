// Unit test of QuirkAnnihilation (no cmsRun): branching fractions against an independent calculation,
// channel sampling, fermion currents, 4-momentum conservation and content of every channel, spin
// correlations (tau polarisation, W and Z helicities, top spin), reproducibility and thresholds.
#include "SimG4Core/CustomPhysics/interface/QuirkAnnihilation.h"
#include "SimG4Core/CustomPhysics/interface/QuirkHelicity.h"

#include "G4BosonConstructor.hh"
#include "G4LeptonConstructor.hh"
#include "G4MesonConstructor.hh"
#include "G4BaryonConstructor.hh"
#include "G4IonConstructor.hh"
#include "G4ShortLivedConstructor.hh"
#include "G4ParticleTable.hh"
#include "G4DynamicParticle.hh"
#include <CLHEP/Units/SystemOfUnits.h>
#include <CLHEP/Units/PhysicalConstants.h>

#include <cmath>
#include <exception>
#include <iostream>
#include <map>
#include <random>
#include <vector>

namespace {
  int nFail = 0;
  void check(bool ok, const std::string& what) {
    if (!ok) {
      ++nFail;
      std::cout << "FAIL: " << what << std::endl;
    }
  }
  G4LorentzVector sum(const std::vector<G4DynamicParticle*>& v) {
    G4LorentzVector s;
    for (auto* p : v) {
      s += p->Get4Momentum();
    }
    return s;
  }
  void clear(std::vector<G4DynamicParticle*>& v) {
    for (auto* p : v) {
      delete p;
    }
    v.clear();
  }
  // cos(theta*) of the particle a in the rest frame of a + b, with respect to the direction of a + b
  double cosStar(const G4LorentzVector& a, const G4LorentzVector& b) {
    const G4LorentzVector v = a + b;
    G4LorentzVector as = a;
    as.boost(-v.boostVector());
    return as.vect().unit().dot(v.vect().unit());
  }
  // mean of cos^2(theta*) of the negative lepton of the pair with PDG codes (idNeg, idPos), one pair per event
  struct Mean {
    double s = 0., s2 = 0.;
    int n = 0;
    void add(double x) {
      s += x;
      s2 += x * x;
      ++n;
    }
    double mean() const { return n ? s / n : 0.; }
    double err() const { return n > 1 ? std::sqrt((s2 / n - mean() * mean()) / (n - 1)) : 1.; }
  };
  // reference branching fractions from an independent Python implementation of the same formulas
  // (m_Q, Lambda, N_IC) = (1000 GeV, 400 eV, 2), (1000, 400, 3), (100, 400, 2), channel order of QuirkAnnihilation
  const double kRef[3][QuirkAnnihilation::kNChannels] = {
      {0.0422627,  0.0253663,  0.00380614, 0.178565,    0.0909836, 0.0909836,   0.0909836,
       0.0548001,  0.103123,   0.103123,   0.101882,    0.0304057, 0.0304057,   0.030405,
       0.00914639, 0.00919603, 0.00314485, 0.000945747, 0,         0.000248108, 0.000223839},
      {0.0637718,  0.0382762,  0.00574323, 0.142209,    0.0911296,   0.0911296,   0.0911296,
       0.0548881,  0.103288,   0.103288,   0.102046,    0.0304545,   0.0304545,   0.0304538,
       0.00916106, 0.00921079, 0.00166248, 0.000499954, 0.000731439, 0.000248506, 0.000224198},
      {0.0372716, 0.0177571, 0.00068289, 0.194288,   0.0959264, 0.0959263,   0.0959194,
       0.0875638, 0.111153,  0.111143,   0,          0.0444149, 0.0444148,   0.0443002,
       0.0136819, 0,         0.00390626, 0.00117472, 0,         0.000249788, 0.000225355}};
}  // namespace

int main() {
  G4BosonConstructor().ConstructParticle();
  G4LeptonConstructor().ConstructParticle();
  G4MesonConstructor().ConstructParticle();
  G4BaryonConstructor().ConstructParticle();
  G4IonConstructor().ConstructParticle();
  G4ShortLivedConstructor().ConstructParticle();
  G4ParticleTable::GetParticleTable()->SetReadiness();

  const double gev = CLHEP::GeV;
  const double mQ = 1000. * gev;
  QuirkAnnihilation ann(mQ, 1., 400. * CLHEP::eV, 2, {});

  // 1. alpha_IC, Evans & Luty Eq. (4.2), at m_Q = 1 TeV, Lambda = 400 eV, N_IC = 2: 0.0371
  std::cout << "alpha_IC = " << ann.AlphaIC() << std::endl;
  check(std::abs(ann.AlphaIC() - 0.0371) < 0.0005, "alpha_IC");

  // 2. branching fractions: sum 1, spin singlet 1/4, and the independent calculation
  {
    const QuirkAnnihilation a3(mQ, 1., 400. * CLHEP::eV, 3, {}), a100(100. * gev, 1., 400. * CLHEP::eV, 2, {});
    const QuirkAnnihilation* models[3] = {&ann, &a3, &a100};
    for (int k = 0; k < 3; ++k) {
      double tot = 0., singlet = 0.;
      for (int ch = 0; ch < QuirkAnnihilation::kNChannels; ++ch) {
        const double w = models[k]->Weights()[ch];
        tot += w;
        singlet += QuirkAnnihilation::IsSinglet(ch) ? w : 0.;
        check(std::abs(w - kRef[k][ch]) <= 1e-4 * kRef[k][ch] + 1e-7,
              std::string("fraction of ") + QuirkAnnihilation::ChannelName(ch) + " in model " + std::to_string(k) +
                  ": " + std::to_string(w) + " vs " + std::to_string(kRef[k][ch]));
      }
      check(std::abs(tot - 1.) < 1e-12 && std::abs(singlet - 0.25) < 1e-12, "fractions sum to 1, singlet 1/4");
    }
    // thresholds at m_Q = 100 GeV: tt and Zh closed, WW and ZZ open
    const auto& w100 = a100.Weights();
    check(w100[QuirkAnnihilation::kTT] == 0. && w100[QuirkAnnihilation::kZH] == 0. &&
              w100[QuirkAnnihilation::kWW] > 0. && w100[QuirkAnnihilation::kZZ] > 0.,
          "thresholds at m_Q = 100 GeV");
  }

  // 3. channel sampling reproduces the fractions
  const auto& w = ann.Weights();
  std::mt19937_64 rng(12345);
  std::uniform_real_distribution<double> flat(0., 1.);
  {
    const int nSample = 400000;
    std::vector<int> count(QuirkAnnihilation::kNChannels, 0);
    for (int i = 0; i < nSample; ++i) {
      ++count[ann.SampleChannel(flat(rng))];
    }
    for (int ch = 0; ch < QuirkAnnihilation::kNChannels; ++ch) {
      const double expect = nSample * w[ch];
      const double pull = (count[ch] - expect) / std::sqrt(std::max(expect, 1.));
      std::cout << "channel " << QuirkAnnihilation::ChannelName(ch) << " fraction " << w[ch] << " sampled "
                << double(count[ch]) / nSample << " pull " << pull << std::endl;
      check(std::abs(pull) < 5. && (w[ch] > 0. || count[ch] == 0),
            std::string("sampling of ") + QuirkAnnihilation::ChannelName(ch));
    }
  }

  // 4. fermion currents: sum over helicities of J^mu J^nu* = Tr[q1 gamma^mu q2 gamma^nu] (vector coupling),
  // half of it (real part) for a chiral coupling
  {
    double maxDiff = 0.;
    for (int k = 0; k < 20; ++k) {
      G4ThreeVector a(2 * flat(rng) - 1, 2 * flat(rng) - 1, 2 * flat(rng) - 1),
          b(2 * flat(rng) - 1, 2 * flat(rng) - 1, 2 * flat(rng) - 1);
      const G4LorentzVector q1(a, a.mag()), q2(b, b.mag());
      const auto jv = quirk::currents(q1, q2, 1., 1.), jl = quirk::currents(q1, q2, 1., 0.);
      const double g[4] = {1., -1., -1., -1.};
      const double p1[4] = {q1.e(), q1.x(), q1.y(), q1.z()}, p2[4] = {q2.e(), q2.x(), q2.y(), q2.z()};
      const double qq = q1.dot(q2);
      for (int mu = 0; mu < 4; ++mu) {
        for (int nu = 0; nu < 4; ++nu) {
          std::complex<double> sv = 0., sl = 0.;
          for (int h = 0; h < 4; ++h) {
            sv += jv[h][mu] * std::conj(jv[h][nu]);
            sl += jl[h][mu] * std::conj(jl[h][nu]);
          }
          const double ref = 4. * (p1[mu] * p2[nu] + p2[mu] * p1[nu] - (mu == nu ? g[mu] : 0.) * qq);
          maxDiff = std::max({maxDiff, std::abs(sv - ref), std::abs(sl.real() - 0.5 * ref)});
        }
      }
    }
    std::cout << "currents: max deviation from the trace " << maxDiff << std::endl;
    check(maxDiff < 1e-9, "fermion currents");
  }

  // 5. every channel: 4-momentum conservation and content, at rest and boosted
  const double mPair = 2. * mQ + 3. * gev;
  const std::vector<G4LorentzVector> p4s = {
      G4LorentzVector(0., 0., 0., mPair),
      G4LorentzVector(30. * gev,
                      -20. * gev,
                      400. * gev,
                      std::sqrt(mPair * mPair + std::pow(400. * gev, 2) + std::pow(36.06 * gev, 2)))};
  std::vector<G4DynamicParticle*> out;
  for (int ch = 0; ch < QuirkAnnihilation::kNChannels; ++ch) {
    const auto c = static_cast<QuirkAnnihilation::Channel>(ch);
    const bool invisible = (c == QuirkAnnihilation::kInfracolor || c == QuirkAnnihilation::kInfracolor3);
    const bool partly = (c == QuirkAnnihilation::kGammaInfracolor || c == QuirkAnnihilation::kZInfracolor);
    std::map<int, int> ids;
    double nMean = 0.;
    int nRadiating = 0;  // events with more than the two primary particles
    const int nEv = 20;
    for (const auto& p4 : p4s) {
      for (int k = 0; k < nEv; ++k) {
        ann.FinalState(c, p4, 1000 + 37 * k + ch, out);
        if (out.size() > 2) {
          ++nRadiating;
        }
        const G4LorentzVector s = sum(out);
        if (invisible) {
          check(out.empty(), std::string("no secondaries in ") + QuirkAnnihilation::ChannelName(ch));
        } else if (partly) {
          check(!out.empty() && s.e() < p4.e(), std::string("visible energy in ") + QuirkAnnihilation::ChannelName(ch));
        } else {
          const double dE = std::abs(s.e() - p4.e()) / p4.e();
          const double dP = (s.vect() - p4.vect()).mag() / p4.e();
          check(dE < 1e-6 && dP < 1e-6,
                std::string("4-momentum conservation in ") + QuirkAnnihilation::ChannelName(ch) + " dE/E " +
                    std::to_string(dE) + " dP/E " + std::to_string(dP));
        }
        nMean += out.size();
        for (auto* p : out) {
          ++ids[std::abs(p->GetPDGcode())];
        }
        clear(out);
      }
    }
    nMean /= (nEv * p4s.size());
    std::cout << "channel " << QuirkAnnihilation::ChannelName(ch) << " mean multiplicity " << nMean << " |pdg|:";
    for (auto& [id, n] : ids) {
      std::cout << ' ' << id << 'x' << n;
    }
    std::cout << std::endl;
    if (c == QuirkAnnihilation::kGammaGamma) {
      check(nMean == 2. && ids.size() == 1 && ids.count(22), "gamma gamma gives two photons");
    }
    if (c == QuirkAnnihilation::kGammaGammaGamma) {
      check(nMean == 3. && ids.size() == 1 && ids.count(22), "three photons");
    }
    if (c == QuirkAnnihilation::kGammaInfracolor) {
      check(nMean == 1. && ids.count(22), "gamma + infracolor gives one photon");
    }
    if (c == QuirkAnnihilation::kNuNu) {
      check(nMean == 2., "nu nu gives two neutrinos");
    }
    if (c == QuirkAnnihilation::kEE || c == QuirkAnnihilation::kMuMu) {
      // QED final-state radiation: about half of 1 TeV lepton pairs radiate a photon above 1 GeV
      const double fRad = double(nRadiating) / (nEv * p4s.size());
      std::cout << "  fraction of events with QED radiation " << fRad << std::endl;
      check(ids.count(c == QuirkAnnihilation::kEE ? 11 : 13),
            std::string("leptons in ") + QuirkAnnihilation::ChannelName(ch));
      check(fRad > 0.2, std::string("QED final-state radiation in ") + QuirkAnnihilation::ChannelName(ch));
    }
    if (c == QuirkAnnihilation::kUU || c == QuirkAnnihilation::kBB || c == QuirkAnnihilation::kTT) {
      // showered 2 TeV q qbar: 120-165 particles; string fragmentation alone gives about 40
      check(nMean > 80., std::string("parton shower in ") + QuirkAnnihilation::ChannelName(ch));
    }
  }

  // 6a. W/Z decays follow the Pythia8 branching ratios: Z -> nu nubar (20%) in Z gamma leaves one photon and
  // two neutrinos
  {
    const G4LorentzVector rest(0., 0., 0., 2. * mQ);
    const int n = 2000;
    int nInv = 0;
    for (int k = 0; k < n; ++k) {
      ann.FinalState(QuirkAnnihilation::kZGamma, rest, 20000 + k, out);
      int nNu = 0, nOther = 0;
      for (auto* p : out) {
        const int id = std::abs(p->GetPDGcode());
        (id == 12 || id == 14 || id == 16) ? ++nNu : ++nOther;
      }
      nInv += (nNu == 2 && nOther == 1) ? 1 : 0;
      clear(out);
    }
    const double f = double(nInv) / n;
    std::cout << "Z -> nu nubar in Z gamma: " << f << " +- " << std::sqrt(f * (1. - f) / n) << " (expected 0.200)"
              << std::endl;
    check(std::abs(f - 0.200) < 0.04, "Z branching ratios");
  }

  // 6. spin correlations, without QED radiation and with leptonic W and Z decays (h -> gamma gamma)
  {
    QuirkAnnihilation lep(mQ,
                          1.,
                          400. * CLHEP::eV,
                          2,
                          {"TimeShower:QEDshowerByL = off",
                           "TimeShower:QEDshowerByQ = off",
                           "23:onMode = off",
                           "23:onIfAny = 11 13",
                           "24:onMode = off",
                           "24:onIfAny = 11 13",
                           "25:onMode = off",
                           "25:onIfAny = 22"});
    const G4LorentzVector rest(0., 0., 0., 2. * mQ);
    // tau polarisation: tau- -> pi- nu, energy fraction z of the pion, <z> = 1/2 + P/6 for both taus
    {
      const double s2 = 0.2312, sw = std::sqrt(s2), cw = std::sqrt(1. - s2), tw = sw / cw;
      const double s = 4. * 1000. * 1000., rZ = s / (s - 91.188 * 91.188);
      const double aL = -1. - tw * (-0.5 + s2) / (sw * cw) * rZ, aR = -1. - tw * s2 / (sw * cw) * rZ;
      const double pol = (aR * aR - aL * aL) / (aR * aR + aL * aL);
      Mean zm, zp;
      for (int k = 0; k < 20000; ++k) {
        lep.FinalState(QuirkAnnihilation::kTauTau, rest, 5000 + k, out);
        for (int sgn : {1, -1}) {
          // the hemisphere of the tau-(+) is that of its nu_tau (anti-nu_tau)
          const G4DynamicParticle* nu = nullptr;
          for (auto* p : out) {
            if (p->GetPDGcode() == 16 * sgn) {
              nu = p;
            }
          }
          if (nullptr == nu) {
            continue;
          }
          std::vector<const G4DynamicParticle*> hemi;
          for (auto* p : out) {
            if (p->Get4Momentum().vect().dot(nu->Get4Momentum().vect()) > 0.) {
              hemi.push_back(p);
            }
          }
          if (hemi.size() == 2) {
            const G4DynamicParticle* pi = (hemi[0] == nu) ? hemi[1] : hemi[0];
            if (pi->GetPDGcode() == -211 * sgn) {
              const double z = pi->GetTotalEnergy() / (pi->GetTotalEnergy() + nu->GetTotalEnergy());
              (sgn > 0 ? zm : zp).add(z);
            }
          }
        }
        clear(out);
      }
      const double expect = 0.5 + pol / 6.;
      std::cout << "tau polarisation " << pol << ": <z(pi-)> " << zm.mean() << " +- " << zm.err() << " (" << zm.n
                << "), <z(pi+)> " << zp.mean() << " +- " << zp.err() << " (" << zp.n << "), expected " << expect
                << ", unpolarised 0.5" << std::endl;
      check(zm.n > 1000 && std::abs(zm.mean() - expect) < 5. * zm.err(), "tau- polarisation");
      check(zp.n > 1000 && std::abs(zp.mean() - expect) < 5. * zp.err(), "tau+ polarisation");
    }
    // W and Z helicities: <cos^2 theta*> of the lepton is 1/5 for longitudinal, 2/5 for transverse bosons
    // (h -> gamma gamma here, so that no other lepton is produced)
    // W+ -> l+ nu (isW) or Z -> l- l+, l = e or mu
    auto bosonCos2 = [&](QuirkAnnihilation::Channel ch, bool isW, int n) {
      Mean m;
      for (int k = 0; k < n; ++k) {
        lep.FinalState(ch, rest, 9000 + k, out);
        for (int fl : {11, 13}) {
          const int idA = isW ? -fl : fl, idB = isW ? fl + 1 : -fl;
          const G4DynamicParticle *a = nullptr, *b = nullptr;
          int na = 0, nb = 0;
          for (auto* p : out) {
            if (p->GetPDGcode() == idA) {
              a = p;
              ++na;
            }
            if (p->GetPDGcode() == idB) {
              b = p;
              ++nb;
            }
          }
          if (na == 1 && nb == 1) {
            const double c = cosStar(a->Get4Momentum(), b->Get4Momentum());
            m.add(c * c);
          }
        }
        clear(out);
      }
      return m;
    };
    const Mean ww = bosonCos2(QuirkAnnihilation::kWW, true, 6000);
    const Mean zg = bosonCos2(QuirkAnnihilation::kZGamma, false, 3000);
    const Mean zh = bosonCos2(QuirkAnnihilation::kZH, false, 3000);
    std::cout << "<cos^2 theta*>: W in WW " << ww.mean() << " +- " << ww.err() << " (" << ww.n << "), Z in Z gamma "
              << zg.mean() << " +- " << zg.err() << " (" << zg.n << "), Z in Zh " << zh.mean() << " +- " << zh.err()
              << " (" << zh.n << "); longitudinal 0.2, transverse 0.4, isotropic 0.333" << std::endl;
    // WW and Zh: longitudinal up to O(m_V^2/m_Q^2) (Zh: 98.4% at m_Q = 1 TeV, <cos^2> 0.203)
    check(ww.n > 1000 && std::abs(ww.mean() - 0.2) < 0.02, "W helicity in WW");
    check(zg.n > 1000 && std::abs(zg.mean() - 0.4) < 5. * zg.err(), "Z helicity in Z gamma (transverse)");
    check(zh.n > 1000 && std::abs(zh.mean() - 0.2032) < 5. * zh.err(), "Z helicity in Zh");
    check(lep.BoundViolations() == 0, "matrix-element bounds (leptonic decays)");
  }

  // 7. top spin: in the top rest frame <cos> of the charged lepton = P/3, of the b quark = alpha_b P/3,
  // alpha_b = -(m_t^2 - 2 m_W^2)/(m_t^2 + 2 m_W^2), with P = +1 (top, helicity +) and -1 (antitop, helicity +)
  {
    const double mt = 172.57 * gev, mW = 80.369 * gev, mb = 4.8 * gev;
    const double alphaB = -(mt * mt - 2. * mW * mW) / (mt * mt + 2. * mW * mW);
    const G4LorentzVector pt(0., 0., 500. * gev, std::sqrt(mt * mt + 500. * gev * 500. * gev));
    for (int sgn : {1, -1}) {
      Mean cl, cb;
      int violations = 0;
      for (int k = 0; k < 200000; ++k) {
        G4LorentzVector pb, pa, pp;
        quirk::decayTop(pt, sgn, 1, mW, mb, 0., 0., [&]() { return flat(rng); }, pb, pa, pp, violations);
        pb.boost(-pt.boostVector());
        pa.boost(-pt.boostVector());
        cl.add(pa.vect().unit().z());
        cb.add(pb.vect().unit().z());
      }
      const double pol = sgn;  // spin analysing power of the lepton: +1 for t, -1 for tbar
      std::cout << (sgn > 0 ? "top" : "antitop") << " helicity +: <cos l> " << cl.mean() << " +- " << cl.err()
                << " expected " << pol / 3. << ", <cos b> " << cb.mean() << " +- " << cb.err() << " expected "
                << pol * alphaB / 3. << ", bound violations " << violations << std::endl;
      check(std::abs(cl.mean() - pol / 3.) < 5. * cl.err(), "lepton direction in polarised top decay");
      check(std::abs(cb.mean() - pol * alphaB / 3.) < 0.005, "b direction in polarised top decay");
      check(violations == 0, "top decay bound");
    }
  }

  // 7b. robustness at m_Q = 250 GeV: no exception in 1000 t tbar and 100 events of every other channel
  // (the t tbar showers once failed in 2% of these events)
  {
    QuirkAnnihilation light(250. * gev, 1., 400. * CLHEP::eV, 2, {});
    const G4LorentzVector p4(0.1 * gev, 0., 0., std::sqrt(4. * 250.1 * 250.1 * gev * gev + 0.01 * gev * gev));
    for (int ch = 0; ch < QuirkAnnihilation::kNChannels; ++ch) {
      if (light.Weights()[ch] <= 0.) {
        continue;
      }
      int nBad = 0, nEmpty = 0;
      const int n = (ch == QuirkAnnihilation::kTT) ? 1000 : 100;
      for (int k = 0; k < n; ++k) {
        try {
          light.FinalState(static_cast<QuirkAnnihilation::Channel>(ch), p4, 31 * k + 7, out);
        } catch (std::exception& e) {
          ++nBad;
        }
        nEmpty += out.empty() ? 1 : 0;
        clear(out);
      }
      const bool invisible = (ch == QuirkAnnihilation::kInfracolor || ch == QuirkAnnihilation::kInfracolor3);
      check(nBad == 0 && (invisible || nEmpty == 0),
            std::string("robustness of ") + QuirkAnnihilation::ChannelName(ch) +
                " at m_Q = 250 GeV: " + std::to_string(nBad) + " exceptions, " + std::to_string(nEmpty) + " empty");
    }
  }

  // 8. reproducibility: the same seed gives the same final state, another seed a different one
  std::vector<G4DynamicParticle*> a, b, c2;
  ann.FinalState(QuirkAnnihilation::kUU, p4s[1], 777, a);
  ann.FinalState(QuirkAnnihilation::kUU, p4s[1], 777, b);
  ann.FinalState(QuirkAnnihilation::kUU, p4s[1], 778, c2);
  bool same = a.size() == b.size();
  for (size_t i = 0; same && i < a.size(); ++i) {
    same = a[i]->GetPDGcode() == b[i]->GetPDGcode() && a[i]->Get4Momentum() == b[i]->Get4Momentum();
  }
  check(same, "same seed reproduces the final state");
  bool differ = a.size() != c2.size();
  for (size_t i = 0; !differ && i < a.size(); ++i) {
    differ = !(a[i]->Get4Momentum() == c2[i]->Get4Momentum());
  }
  check(differ, "a different seed changes the final state");
  clear(a);
  clear(b);
  clear(c2);

  check(ann.BoundViolations() == 0, "matrix-element bounds");
  std::cout << (nFail == 0 ? "RESULT OK" : "RESULT FAILED") << " (" << nFail << " failures)" << std::endl;
  return nFail == 0 ? 0 : 1;
}
