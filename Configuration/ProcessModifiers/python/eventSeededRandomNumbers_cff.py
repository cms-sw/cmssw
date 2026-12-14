import FWCore.ParameterSet.Config as cms

# Seeds the random numbers of each event from the EventID (RandomNumberGeneratorService seedingMode "event").
eventSeededRandomNumbers = cms.Modifier()
