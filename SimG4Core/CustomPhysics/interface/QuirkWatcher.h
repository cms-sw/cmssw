#ifndef SimG4Core_CustomPhysics_QuirkWatcher_H
#define SimG4Core_CustomPhysics_QuirkWatcher_H

// Strongly forced post-step process: suspends a quirk when its string deque is
// empty, handing control to the partner; kills orphans and quirks leaving the
// detector envelope (r > rMax or |z| > zMax).
// Optionally (keepStopped) a quirk brought to rest by energy loss is kept alive,
// since the string keeps pulling it, until the PAIR has stopped: internal energy
// m(p_pair) - 2 m_Q (string included) below stopEnergy and pair momentum below
// stopMomentum. A stopped pair then annihilates (if an annihilation model is
// given, see QuirkAnnihilation) or is killed.
// Ported from Athena Simulation/G4Extensions/Quirks.

#include "G4VProcess.hh"
#include "G4ParticleChange.hh"

#include <memory>

class QuirkAnnihilation;
class QuirkInfracolorForce;

class QuirkWatcher : public G4VProcess {
public:
  explicit QuirkWatcher(G4double rMax = DBL_MAX,
                        G4double zMax = DBL_MAX,
                        G4bool keepStopped = false,
                        G4double stopEnergy = 0.0,
                        G4double stopMomentum = 0.0,
                        std::shared_ptr<QuirkAnnihilation> annihilation = nullptr,
                        G4int verbose = 0);
  ~QuirkWatcher() override;

  G4double PostStepGetPhysicalInteractionLength(const G4Track& track,
                                                G4double previousStepSize,
                                                G4ForceCondition* condition) override;
  G4VParticleChange* PostStepDoIt(const G4Track& track, const G4Step& stepData) override;

  G4double AlongStepGetPhysicalInteractionLength(
      const G4Track&, G4double, G4double, G4double&, G4GPILSelection*) override {
    return -1.0;
  }
  G4double AtRestGetPhysicalInteractionLength(const G4Track&, G4ForceCondition*) override { return -1.0; }
  G4VParticleChange* AlongStepDoIt(const G4Track&, const G4Step&) override { return nullptr; }
  G4VParticleChange* AtRestDoIt(const G4Track&, const G4Step&) override { return nullptr; }

private:
  // pair stop test, at most once per kCheckInterval of global time; true: the pair has ended
  G4bool PairStopped(const G4Track& track, QuirkInfracolorForce& string);
  void Annihilate(const G4Track& track, const G4LorentzVector& pPair);

  G4ParticleChange m_particleChange;
  G4double m_rMax2;
  G4double m_zMax;
  G4bool m_keepStopped;
  G4double m_stopEnergy;                              // internal energy of a stopped pair, string included
  G4double m_stopMomentum;                            // momentum of a stopped pair
  std::shared_ptr<QuirkAnnihilation> m_annihilation;  // nullptr: a stopped pair is killed
  G4int m_verbose;
  G4double m_nextCheck{0.0};  // global time of the next pair stop test
};

#endif
