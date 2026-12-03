#include "SimG4Core/CustomPhysics/interface/QuirkWatcher.h"
#include "SimG4Core/Notification/interface/MCTruthUtil.h"
#include "SimG4Core/CustomPhysics/interface/QuirkStringStore.h"
#include "SimG4Core/CustomPhysics/interface/QuirkAnnihilation.h"
#include "SimG4Core/CustomPhysics/interface/Quirk.h"

#include "FWCore/MessageLogger/interface/MessageLogger.h"

#include "G4Track.hh"
#include "G4DynamicParticle.hh"
#include "G4EventManager.hh"
#include "G4Event.hh"
#include "G4TrackStatus.hh"
#include "G4DecayProcessType.hh"
#include "G4Exception.hh"
#include "Randomize.hh"
#include <CLHEP/Units/SystemOfUnits.h>

#include <vector>

namespace {
  // kinetic energy given back to a stopped quirk; tiny, so no energy is pumped in
  constexpr G4double kRestEnergy = 1.0 * CLHEP::eV;
  // interval of global time between two pair stop tests of one quirk: the test sums the
  // whole string, up to ~1e5 vectors, so it is not done at every step; a stopped pair
  // moves by less than a millimetre in this time
  constexpr G4double kCheckInterval = 1.0 * CLHEP::ns;
}  // namespace

QuirkWatcher::QuirkWatcher(G4double rMax,
                           G4double zMax,
                           G4bool keepStopped,
                           G4double stopEnergy,
                           G4double stopMomentum,
                           std::shared_ptr<QuirkAnnihilation> annihilation,
                           G4int verbose)
    : G4VProcess("QuirkWatcher"),
      m_rMax2((rMax > 0. && rMax < DBL_MAX) ? rMax * rMax : DBL_MAX),
      m_zMax((zMax > 0.) ? zMax : DBL_MAX),
      // a pair can only annihilate if its stopped quirks are kept
      m_keepStopped(keepStopped || nullptr != annihilation),
      m_stopEnergy(stopEnergy),
      m_stopMomentum(stopMomentum),
      m_annihilation(std::move(annihilation)),
      m_verbose(verbose) {
  enableAtRestDoIt = false;
  enableAlongStepDoIt = false;
  // the only secondaries of this process are annihilation products: their SimVertex gets
  // the process type of a decay by an external generator
  SetProcessSubType(DECAY_External);
}

QuirkWatcher::~QuirkWatcher() = default;

G4double QuirkWatcher::PostStepGetPhysicalInteractionLength(const G4Track&, G4double, G4ForceCondition* condition) {
  *condition = StronglyForced;
  return DBL_MAX;
}

G4bool QuirkWatcher::PairStopped(const G4Track& track, QuirkInfracolorForce& string) {
  const G4double t = track.GetGlobalTime();
  // a new event or a new pair: global time starts again
  if (t + kCheckInterval < m_nextCheck - kCheckInterval) {
    m_nextCheck = 0.;
  }
  if (t < m_nextCheck) {
    return false;
  }
  m_nextCheck = t + kCheckInterval;
  const G4LorentzVector pPair = string.GetPairMomentum();
  if (pPair.t() <= 0.) {
    return false;  // the partner has not stepped yet
  }
  const G4double mass = track.GetParticleDefinition()->GetPDGMass();
  const G4double eInt = pPair.m() - 2. * mass;
  const G4double pCM = pPair.vect().mag();
  if (eInt >= m_stopEnergy || pCM >= m_stopMomentum) {
    return false;
  }
  if (m_verbose > 0) {
    edm::LogVerbatim("SimG4CoreCustomPhysics")
        << "QuirkWatcher: pair stopped at t= " << t / CLHEP::ns << " ns, r= " << track.GetPosition().perp() / CLHEP::cm
        << " cm, z= " << track.GetPosition().z() / CLHEP::cm << " cm, internal energy " << eInt / CLHEP::GeV
        << " GeV, momentum " << pCM / CLHEP::GeV << " GeV" << (m_annihilation ? ", annihilating" : ", killed");
  }
  if (m_annihilation) {
    Annihilate(track, pPair);
  }
  string.SetPairEnded();
  return true;
}

void QuirkWatcher::Annihilate(const G4Track& track, const G4LorentzVector& pPair) {
  const QuirkAnnihilation::Channel ch = m_annihilation->SampleChannel(G4UniformRand());
  // Pythia8 is seeded from the Geant4 engine, so the final state is reproducible
  const G4int seed = 1 + static_cast<G4int>(G4UniformRand() * 900000000.);
  std::vector<G4DynamicParticle*> products;
  m_annihilation->FinalState(ch, pPair, seed, products);
  m_particleChange.SetNumberOfSecondaries(products.size());
  for (G4DynamicParticle* p : products) {
    // at the post-step point of this quirk, at the time of the test
    m_particleChange.AddSecondary(p, true);
  }
  if (m_verbose > 0) {
    edm::LogVerbatim("SimG4CoreCustomPhysics")
        << "QuirkWatcher: annihilation into " << QuirkAnnihilation::ChannelName(ch) << ", " << products.size()
        << " particles, pair mass " << pPair.m() / CLHEP::GeV << " GeV";
  }
}

G4VParticleChange* QuirkWatcher::PostStepDoIt(const G4Track& track, const G4Step&) {
  if (!Quirk::isQuirk(track.GetParticleDefinition())) {
    G4Exception("QuirkWatcher::PostStepDoIt", "NonQuirk", FatalErrorInArgument, "QuirkWatcher run on non-quirk");
  }
  QuirkInfracolorForce& string =
      QuirkStringStore::instance().stringFor(track.GetParticleDefinition()->GetPDGEncoding());

  m_particleChange.Initialize(track);

  // the pair has stopped (or annihilated) while this quirk was suspended
  if (string.IsPairEnded()) {
    string.TrackKilled();
    m_particleChange.ProposeTrackStatus(fStopAndKill);
    return &m_particleChange;
  }

  if (track.GetCurrentStepNumber() > 1 && !string.IsSourceInitialized()) {
    // orphan: clear the partner too, keep the hits recorded so far
    string.Clear();
    string.GetReactionForce()->Clear();
    G4Exception("QuirkWatcher::PostStepDoIt",
                "QuirkMissingPartner",
                JustWarning,
                "missing partner for quirk; killing orphan track");
    m_particleChange.ProposeTrackStatus(fStopAndKill);
    return &m_particleChange;
  }

  G4TrackStatus stat = track.GetTrackStatus();
  if (stat == fStopButAlive) {
    stat = fAlive;
  }
  // stopped by energy loss inside the world, partner still alive: the string pulls it on
  // until the pair stops as a whole (PairStopped below)
  if (m_keepStopped && stat == fStopAndKill && track.GetKineticEnergy() <= 0. && track.GetNextVolume() != nullptr &&
      string.IsSourceAlive()) {
    stat = fAlive;
    m_particleChange.ProposeEnergy(kRestEnergy);
  }
  string.SetKineticEnergy(stat == fAlive ? std::max(track.GetKineticEnergy(), kRestEnergy) : track.GetKineticEnergy());
  string.SetMomentum(track.GetDynamicParticle()->Get4Momentum());
  // nothing to detect outside the envelope
  const G4ThreeVector& pos = track.GetPosition();
  if (pos.perp2() > m_rMax2 || std::abs(pos.z()) > m_zMax) {
    stat = fStopAndKill;
  }
  if (m_keepStopped && stat == fAlive && string.IsSourceAlive() && PairStopped(track, string)) {
    stat = fStopAndKill;
  }
  if (stat == fAlive || MCTruthUtil::isSuspended(stat)) {
    // no string left to absorb: pass control to the partner
    if (!string.HasNextStringVector()) {
      if (!string.IsSourceAlive()) {
        stat = fStopAndKill;
      } else {
        // stacks via CMSQuirkPhysics defaults: fSuspendAndWait -> waiting, fSuspend -> waiting_1
        const G4int evt = G4EventManager::GetEventManager()->GetConstCurrentEvent()->GetEventID();
        stat = QuirkStringStore::instance().firstSuspension(evt) ? fSuspendAndWait : fSuspend;
      }
    }
  }
  if (stat == fStopAndKill || stat == fKillTrackAndSecondaries) {
    string.TrackKilled();
  }

  m_particleChange.ProposeTrackStatus(stat);
  return &m_particleChange;
}
