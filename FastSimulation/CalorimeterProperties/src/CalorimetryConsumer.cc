#include "FastSimulation/CalorimeterProperties/interface/CalorimetryConsumer.h"

CalorimetryConsumer::CalorimetryConsumer(edm::ConsumesCollector&& iC)
    : particleDataTableESToken(iC.esConsumes<edm::TransitionAction::BeginRun>()),
      caloGeometryESToken(iC.esConsumes<edm::TransitionAction::BeginRun>()),
      caloTopologyESToken(iC.esConsumes<edm::TransitionAction::BeginRun>()),
      hcalDDDSimConstantsESToken(iC.esConsumes<edm::TransitionAction::BeginRun>()),
      hcalSimulationConstantsESToken(iC.esConsumes<edm::TransitionAction::BeginRun>()) {}
