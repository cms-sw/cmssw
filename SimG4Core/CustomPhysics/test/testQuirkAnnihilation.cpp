// Unit test of QuirkAnnihilation (no cmsRun): channel sampling against the weights,
// 4-momentum conservation of every channel, final-state content and reproducibility.
#include "SimG4Core/CustomPhysics/interface/QuirkAnnihilation.h"

#include "G4BosonConstructor.hh"
#include "G4LeptonConstructor.hh"
#include "G4MesonConstructor.hh"
#include "G4BaryonConstructor.hh"
#include "G4IonConstructor.hh"
#include "G4ShortLivedConstructor.hh"
#include "G4ParticleTable.hh"
#include "G4DynamicParticle.hh"
#include <CLHEP/Units/SystemOfUnits.h>

#include <cmath>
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
}  // namespace

int main() {
  G4BosonConstructor().ConstructParticle();
  G4LeptonConstructor().ConstructParticle();
  G4MesonConstructor().ConstructParticle();
  G4BaryonConstructor().ConstructParticle();
  G4IonConstructor().ConstructParticle();
  G4ShortLivedConstructor().ConstructParticle();
  G4ParticleTable::GetParticleTable()->SetReadiness();

  const double mQ = 1000. * CLHEP::GeV;
  QuirkAnnihilation ann(mQ, 1., 400. * CLHEP::eV, 2, {});

  // 1. alpha_IC, Evans & Luty Eq. (4.2), at m_Q = 1 TeV, Lambda = 400 eV, N_IC = 2: 0.0371
  std::cout << "alpha_IC = " << ann.AlphaIC() << std::endl;
  check(std::abs(ann.AlphaIC() - 0.0371) < 0.0005, "alpha_IC");

  // 2. channel sampling reproduces the weights
  const auto& w = ann.Weights();
  double tot = 0.;
  for (double x : w) {
    tot += x;
  }
  std::mt19937_64 rng(12345);
  std::uniform_real_distribution<double> flat(0., 1.);
  const int nSample = 400000;
  std::vector<int> count(QuirkAnnihilation::kNChannels, 0);
  for (int i = 0; i < nSample; ++i) {
    ++count[ann.SampleChannel(flat(rng))];
  }
  for (int ch = 0; ch < QuirkAnnihilation::kNChannels; ++ch) {
    const double expect = nSample * w[ch] / tot;
    const double pull = (count[ch] - expect) / std::sqrt(std::max(expect, 1.));
    std::cout << "channel " << QuirkAnnihilation::ChannelName(ch) << " fraction " << w[ch] / tot << " sampled "
              << double(count[ch]) / nSample << " pull " << pull << std::endl;
    check(std::abs(pull) < 5., std::string("sampling of ") + QuirkAnnihilation::ChannelName(ch));
  }

  // 3. every channel: 4-momentum conservation and content, at rest and boosted
  const double mPair = 2. * mQ + 3. * CLHEP::GeV;
  const std::vector<G4LorentzVector> p4s = {
      G4LorentzVector(0., 0., 0., mPair),
      G4LorentzVector(30. * CLHEP::GeV,
                      -20. * CLHEP::GeV,
                      400. * CLHEP::GeV,
                      std::sqrt(mPair * mPair + std::pow(400. * CLHEP::GeV, 2) + std::pow(36.06 * CLHEP::GeV, 2)))};
  std::vector<G4DynamicParticle*> out;
  for (int ch = 0; ch < QuirkAnnihilation::kNChannels; ++ch) {
    const auto c = static_cast<QuirkAnnihilation::Channel>(ch);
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
        if (c == QuirkAnnihilation::kInfracolor) {
          check(out.empty(), "infracolor gives no secondaries");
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

  // 4. reproducibility: the same seed gives the same final state, another seed a different one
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

  // 5. kinematic threshold: no tt below m_Q = m_t, all other channels open
  QuirkAnnihilation light(150. * CLHEP::GeV, 1., 400. * CLHEP::eV, 2, {});
  bool othersOpen = true;
  for (int ch = 0; ch < QuirkAnnihilation::kNChannels; ++ch) {
    othersOpen = othersOpen && (ch == QuirkAnnihilation::kTT || light.Weights()[ch] > 0.);
  }
  check(light.Weights()[QuirkAnnihilation::kTT] == 0. && othersOpen && w[QuirkAnnihilation::kTT] > 0.,
        "tt closed below threshold, open at 1 TeV");

  std::cout << (nFail == 0 ? "RESULT OK" : "RESULT FAILED") << " (" << nFail << " failures)" << std::endl;
  return nFail == 0 ? 0 : 1;
}
