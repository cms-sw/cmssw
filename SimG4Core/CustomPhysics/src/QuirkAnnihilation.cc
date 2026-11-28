#include "SimG4Core/CustomPhysics/interface/QuirkAnnihilation.h"

#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/Utilities/interface/Exception.h"

#include "G4DynamicParticle.hh"
#include "G4ParticleTable.hh"
#include <CLHEP/Units/SystemOfUnits.h>
#include <CLHEP/Units/PhysicalConstants.h>

#include "Pythia8/Pythia.h"

#include <cmath>
#include <sstream>

namespace {
  // couplings at the scale m_Q (Kang, Luty & Nasri): alpha(m_Z), the running to the TeV scale is neglected
  constexpr double kAlpha = 1. / 127.95;
  constexpr double kSin2W = 0.2312;

  struct Fermion {
    int id;
    double q;   // electric charge
    double t3;  // weak isospin of the left-handed state
    int nc;     // colours
    bool rightHanded;
    double mass;  // GeV, for the kinematic threshold only
  };
  // index by channel; gamma gamma and infracolor are not fermion channels
  const Fermion kFermions[QuirkAnnihilation::kNChannels] = {
      {22, 0., 0., 0, false, 0.},           // gamma gamma (unused)
      {11, -1., -0.5, 1, true, 0.000511},   // e
      {13, -1., -0.5, 1, true, 0.1057},     // mu
      {15, -1., -0.5, 1, true, 1.777},      // tau
      {12, 0., 0.5, 1, false, 0.},          // nu, per flavour (three flavours in the weight)
      {2, 2. / 3, 0.5, 3, true, 0.0022},    // u
      {4, 2. / 3, 0.5, 3, true, 1.27},      // c
      {6, 2. / 3, 0.5, 3, true, 172.5},     // t
      {1, -1. / 3, -0.5, 3, true, 0.0047},  // d
      {3, -1. / 3, -0.5, 3, true, 0.093},   // s
      {5, -1. / 3, -0.5, 3, true, 4.18},    // b
      {0, 0., 0., 0, false, 0.}};           // infracolor (unused)

  // gamma*/Z* coupling squared of a weak-isospin singlet quirk to the fermion f, averaged over the
  // fermion helicities and normalised to Q_f^2 for photon exchange only (s >> m_Z^2):
  // A_h = Q_f - tan(theta_W) g_h, g_L = (T3 - Q s^2)/(s c), g_R = -Q s^2/(s c)
  double cf2(const Fermion& f) {
    const double s = std::sqrt(kSin2W), c = std::sqrt(1. - kSin2W), t = s / c;
    const double gL = (f.t3 - f.q * kSin2W) / (s * c);
    const double gR = -f.q * kSin2W / (s * c);
    const double aL = f.q - t * gL;
    const double aR = f.q - t * gR;
    return 0.5 * (aL * aL + (f.rightHanded ? aR * aR : 0.));
  }

  bool isQuark(int id) { return std::abs(id) >= 1 && std::abs(id) <= 6; }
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
  const double a2 = kAlpha * kAlpha;
  const double e2 = m_charge * m_charge;
  m_weights.fill(0.);
  m_weights[kGammaGamma] = 2. * a2 * e2 * e2;
  for (int ch = kEE; ch <= kBB; ++ch) {
    const Fermion& f = kFermions[ch];
    // closed below threshold (pair mass 2 m_Q < 2 m_f: tt for m_Q < m_t); fermion masses are neglected above it
    if (m_mass > f.mass * CLHEP::GeV) {
      m_weights[ch] = a2 * e2 * f.nc * cf2(f) * (ch == kNuNu ? 3. : 1.);
    }
  }
  m_weights[kInfracolor] = double(m_nIC * m_nIC - 1) / (2. * m_nIC * m_nIC) * m_alphaIC * m_alphaIC;
  m_sumWeights = 0.;
  for (double w : m_weights) {
    m_sumWeights += w;
  }
  std::ostringstream os;
  os << "QuirkAnnihilation: alpha_IC(m_Q) = " << m_alphaIC << ", channel fractions:";
  for (int ch = 0; ch < kNChannels; ++ch) {
    os << ' ' << ChannelName(ch) << ' ' << m_weights[ch] / m_sumWeights;
  }
  edm::LogVerbatim("SimG4CoreCustomPhysics") << os.str();
}

QuirkAnnihilation::~QuirkAnnihilation() = default;

const char* QuirkAnnihilation::ChannelName(G4int ch) {
  static const char* names[kNChannels] = {
      "gammagamma", "ee", "mumu", "tautau", "nunu", "uu", "cc", "tt", "dd", "ss", "bb", "infracolor"};
  return (ch >= 0 && ch < kNChannels) ? names[ch] : "unknown";
}

QuirkAnnihilation::Channel QuirkAnnihilation::SampleChannel(G4double u) const {
  double r = u * m_sumWeights;
  for (int ch = 0; ch < kNChannels; ++ch) {
    if (r < m_weights[ch]) {
      return static_cast<Channel>(ch);
    }
    r -= m_weights[ch];
  }
  return kInfracolor;
}

void QuirkAnnihilation::InitPythia() {
  m_pythia = std::make_unique<Pythia8::Pythia>("../share/Pythia8/xmldoc", false);
  for (const char* s : {"ProcessLevel:all = off",
                        "Print:quiet = on",
                        "Random:setSeed = on",
                        "ParticleDecays:limitTau0 = on",
                        "ParticleDecays:tau0Max = 10"}) {
    m_pythia->readString(s);
  }
  for (const auto& s : m_pythiaCommands) {
    m_pythia->readString(s);
  }
  if (!m_pythia->init()) {
    throw cms::Exception("Configuration") << "QuirkAnnihilation: Pythia8 initialisation failed";
  }
}

void QuirkAnnihilation::TwoBody(const G4LorentzVector& p4,
                                G4double m1,
                                G4double m2,
                                G4double cosTheta,
                                G4double phi,
                                G4LorentzVector& p1,
                                G4LorentzVector& p2) {
  const G4double m = p4.m();
  const G4double pStar =
      std::sqrt(std::max(0., (m * m - (m1 + m2) * (m1 + m2)) * (m * m - (m1 - m2) * (m1 - m2)))) / (2. * m);
  const G4double sinTheta = std::sqrt(std::max(0., 1. - cosTheta * cosTheta));
  const G4ThreeVector dir(sinTheta * std::cos(phi), sinTheta * std::sin(phi), cosTheta);
  p1 = G4LorentzVector(pStar * dir, std::sqrt(pStar * pStar + m1 * m1));
  p2 = G4LorentzVector(-pStar * dir, std::sqrt(pStar * pStar + m2 * m2));
  const G4ThreeVector boost = p4.boostVector();
  p1.boost(boost);
  p2.boost(boost);
}

void QuirkAnnihilation::FinalState(Channel ch,
                                   const G4LorentzVector& p4,
                                   G4int seed,
                                   std::vector<G4DynamicParticle*>& out) {
  if (ch == kInfracolor) {
    return;  // glueballs stable on collider scales: missing energy
  }
  if (!m_pythia) {
    InitPythia();
  }
  Pythia8::Pythia& py = *m_pythia;
  py.rndm.init(1 + std::abs(seed) % 900000000);
  Pythia8::Event& ev = py.event;
  const double gev = CLHEP::GeV;

  for (int attempt = 0; attempt < 10; ++attempt) {
    ev.reset();
    // 1. the primary two-body state, in the lab frame
    int id1 = kFermions[ch].id;
    if (ch == kNuNu) {
      id1 = 12 + 2 * int(3. * py.rndm.flat());
    }
    const double m1 = (ch == kGammaGamma) ? 0. : py.particleData.m0(id1) * gev;
    G4LorentzVector q1, q2;
    TwoBody(p4, m1, m1, 2. * py.rndm.flat() - 1., 2. * CLHEP::pi * py.rndm.flat(), q1, q2);
    const int col = isQuark(id1) ? ev.nextColTag() : 0;
    // shower start scale: half the pair mass, or half the top mass for the b and W products of top decays.
    // It must also be the scale of every parton: the shower caps each emitter at its own scale, and a
    // parton with scale 0 never radiates.
    const double pTmax = (ch == kTT) ? 0.5 * py.particleData.m0(6) : 0.5 * p4.m() / gev;
    auto add = [&ev, pTmax](int id, int status, int c, int ac, const G4LorentzVector& p, double m) {
      return ev.append(id,
                       status,
                       c,
                       ac,
                       p.x() / CLHEP::GeV,
                       p.y() / CLHEP::GeV,
                       p.z() / CLHEP::GeV,
                       p.e() / CLHEP::GeV,
                       m / CLHEP::GeV,
                       pTmax);
    };
    if (ch == kTT) {
      // top quarks are resonances, not decayed at hadron level: t -> b W, W -> f f'
      const double mb = py.particleData.m0(5) * gev, mw = py.particleData.m0(24) * gev;
      for (int sgn : {1, -1}) {
        const G4LorentzVector& pt = (sgn > 0) ? q1 : q2;
        G4LorentzVector pb, pw;
        TwoBody(pt, mb, mw, 2. * py.rndm.flat() - 1., 2. * CLHEP::pi * py.rndm.flat(), pb, pw);
        add(5 * sgn, 23, sgn > 0 ? col : 0, sgn > 0 ? 0 : col, pb, mb);
        Pythia8::ParticleDataEntryPtr w = py.particleData.particleDataEntryPtr(24);
        w->preparePick(24 * sgn);
        Pythia8::DecayChannel& dc = w->pickChannel();
        const int d1 = dc.product(0) * sgn, d2 = dc.product(1) * sgn;
        const double md1 = py.particleData.m0(d1) * gev, md2 = py.particleData.m0(d2) * gev;
        G4LorentzVector pd1, pd2;
        TwoBody(pw, md1, md2, 2. * py.rndm.flat() - 1., 2. * CLHEP::pi * py.rndm.flat(), pd1, pd2);
        const int cw = (isQuark(d1) && isQuark(d2)) ? ev.nextColTag() : 0;
        add(d1, 23, (cw && d1 > 0) ? cw : 0, (cw && d1 < 0) ? cw : 0, pd1, md1);
        add(d2, 23, (cw && d2 > 0) ? cw : 0, (cw && d2 < 0) ? cw : 0, pd2, md2);
      }
    } else {
      const int id2 = (ch == kGammaGamma) ? 22 : -id1;
      add(id1, 23, col, 0, q1, m1);
      add(id2, 23, 0, col, q2, m1);
    }
    // 2. QCD and QED final-state radiation, then hadronisation and decays
    if (ch != kGammaGamma && ch != kNuNu) {
      py.forceTimeShower(1, ev.size() - 1, pTmax);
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
