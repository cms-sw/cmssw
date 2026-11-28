#ifndef SimG4Core_CustomPhysics_CMSQuirkPhysics_H
#define SimG4Core_CustomPhysics_CMSQuirkPhysics_H

// Quirk physics: the quirk/antiquirk definitions and their processes
// (QuirkTransportation, hadron-like EM energy loss, optionally e+e- pair
// production, QuirkWatcher with the optional annihilation of stopped pairs).
// Enabled by g4SimHits.Physics.QuirkMass > 0.

#include "FWCore/ParameterSet/interface/ParameterSet.h"

#include "G4VPhysicsConstructor.hh"
#include "globals.hh"

#include <string>
#include <vector>

class Quirk;

class CMSQuirkPhysics : public G4VPhysicsConstructor {
public:
  explicit CMSQuirkPhysics(const edm::ParameterSet& p);
  ~CMSQuirkPhysics() override = default;

  void ConstructParticle() override;
  void ConstructProcess() override;

private:
  const G4int m_verbose;
  const G4int m_pdg;
  const G4double m_mass;
  const G4double m_charge;
  const G4double m_stringForce;
  const G4double m_firstStringLength;
  const G4double m_maxBoost;
  const G4double m_maxMergeT;
  const G4double m_maxMergeMag;
  const G4int m_looperTrials;
  const G4double m_rMax;
  const G4double m_zMax;
  const G4bool m_keepStopped;
  const G4bool m_moveTinySteps;
  const G4double m_crossingLength;
  const G4double m_stopEnergy;
  const G4double m_stopMomentum;
  const G4bool m_pairProduction;
  const G4bool m_annihilation;
  const G4int m_nIC;
  const std::vector<std::string> m_pythiaCommands;
  Quirk* m_quirk{nullptr};
  Quirk* m_antiQuirk{nullptr};
};

#endif
