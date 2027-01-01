// Mean energy loss of heavy charged particles in 285 um of silicon, compared with the Bethe formula.
// Geant4 11 applies the low-energy ionisation models of G4hIonisation to heavy particles that share the tables of
// a base particle, with a minimum delta-ray energy proportional to the mass. CustomPhysicsList avoids this by giving
// each custom particle its own tables (SetBaseParticle(particle)), as done here.

#include "G4Box.hh"
#include "G4EmParameters.hh"
#include "G4EmStandardPhysics.hh"
#include "G4Event.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleDefinition.hh"
#include "G4ParticleGun.hh"
#include "G4PhysicsListHelper.hh"
#include "G4RunManager.hh"
#include "G4Step.hh"
#include "G4SystemOfUnits.hh"
#include "G4UserSteppingAction.hh"
#include "G4VModularPhysicsList.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "G4hIonisation.hh"
#include "G4hMultipleScattering.hh"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {
  constexpr double kThickness = 285 * um;
  constexpr double kMass = 1000 * GeV;
  constexpr int kEvents = 20000;
  std::vector<G4ParticleDefinition*> particles;
  G4ParticleDefinition* current = nullptr;
  double betaGamma = 1., loss = 0.;

  class Heavy : public G4ParticleDefinition {
  public:
    Heavy(const G4String& name, double q, int pdg)
        : G4ParticleDefinition(name, kMass, 0., q, 1, 0, 0, 0, 0, 0, "custom", 0, 0, pdg, true, -1., nullptr) {}
  };

  class HeavyPhysics : public G4VPhysicsConstructor {
  public:
    HeavyPhysics() : G4VPhysicsConstructor("heavy") {}
    void ConstructParticle() override {}
    void ConstructProcess() override {
      auto* ph = G4PhysicsListHelper::GetPhysicsListHelper();
      for (auto* p : particles) {
        ph->RegisterProcess(new G4hMultipleScattering, p);
        auto* ionisation = new G4hIonisation;
        ionisation->SetBaseParticle(p);  // as in CustomPhysicsList
        ph->RegisterProcess(ionisation, p);
      }
    }
  };

  class Detector : public G4VUserDetectorConstruction {
  public:
    G4VPhysicalVolume* Construct() override {
      auto* nist = G4NistManager::Instance();
      auto* world = new G4LogicalVolume(
          new G4Box("World", 1 * m, 1 * m, 1 * m), nist->FindOrBuildMaterial("G4_Galactic"), "World");
      auto* silicon = new G4LogicalVolume(
          new G4Box("Si", 50 * cm, 50 * cm, kThickness / 2), nist->FindOrBuildMaterial("G4_Si"), "Si");
      auto* top = new G4PVPlacement(nullptr, {}, world, "World", nullptr, false, 0);
      new G4PVPlacement(nullptr, {}, silicon, "Si", world, false, 0);
      return top;
    }
  };

  class Gun : public G4VUserPrimaryGeneratorAction {
  public:
    void GeneratePrimaries(G4Event* event) override {
      gun_.SetParticleDefinition(current);
      gun_.SetParticleEnergy(kMass * (std::sqrt(1 + betaGamma * betaGamma) - 1));
      gun_.SetParticlePosition({0, 0, -kThickness / 2});
      gun_.SetParticleMomentumDirection({0, 0, 1});
      gun_.GeneratePrimaryVertex(event);
    }

  private:
    G4ParticleGun gun_{1};
  };

  class Stepping : public G4UserSteppingAction {
  public:
    void UserSteppingAction(const G4Step* step) override {
      auto* track = step->GetTrack();
      if (track->GetTrackID() != 1 || step->GetPreStepPoint()->GetPhysicalVolume()->GetName() != "Si")
        track->SetTrackStatus(fStopAndKill);
      else
        loss += step->GetPreStepPoint()->GetKineticEnergy() - step->GetPostStepPoint()->GetKineticEnergy();
    }
  };
}  // namespace

int main() {
  auto* run = new G4RunManager;
  run->SetVerboseLevel(0);
  particles = {new Heavy("heavy+", eplus, 10000200), new Heavy("heavy-", -eplus, -10000200)};
  auto* list = new G4VModularPhysicsList;
  list->SetVerboseLevel(0);
  list->RegisterPhysics(new G4EmStandardPhysics(0));
  list->RegisterPhysics(new HeavyPhysics);
  list->SetDefaultCutValue(10 * um);
  run->SetUserInitialization(new Detector);
  run->SetUserInitialization(list);
  G4EmParameters::Instance()->SetVerbose(0);
  current = particles[0];
  run->SetUserAction(new Gun);
  run->SetUserAction(new Stepping);
  run->Initialize();

  // Bethe formula (PDG review), unit charge, mass much larger than the electron mass [keV]
  const std::vector<std::pair<double, double>> expected = {{0.7, 235.7}, {1.0, 165.7}, {1.5, 128.3}};
  bool ok = true;
  for (auto* p : particles)
    for (const auto& [bg, bethe] : expected) {
      current = p;
      betaGamma = bg;
      loss = 0.;
      run->BeamOn(kEvents);
      const double ratio = loss / kEvents / keV / bethe;
      const bool pass = std::abs(ratio - 1.) < 0.04;
      ok = ok && pass;
      std::cout << p->GetParticleName() << " beta gamma " << bg << " mean loss / Bethe " << ratio
                << (pass ? " ok" : " FAILED") << std::endl;
    }
  std::_Exit(ok ? 0 : 1);
}
