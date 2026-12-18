import FWCore.ParameterSet.Config as cms

hltTkMuonTkEle723orTkMuTkIsoEle720orTkMu20TkEle10 =  cms.EDFilter("HLTP2GTDoubleObjectFilter",
                                                 saveTags = cms.bool(True),
                                                 l1GTAlgoBlockTag = cms.InputTag('l1tGTAlgoBlockProducer'),
                                                 l1GTAlgos = cms.VPSet(
                                                     cms.PSet(
                                                         name = cms.string('L1T_TkMuonTkEle7_23'),
                                                         collection1 = cms.PSet(
                                                             objectType = cms.string('GMTTkMuons'),
                                                             minPt = cms.double(0),
                                                             maxAbsEta = cms.double(9999.)
                                                         ),
                                                         collection2 = cms.PSet(
                                                             objectType = cms.string('CL2Electrons'),
                                                             minPt = cms.double(0),
                                                             maxAbsEta = cms.double(9999.)
                                                         ),
                                                         maxDR = cms.double(1000000000.0),
                                                         maxInvMass = cms.double(1000000000.0),
                                                         minDEta = cms.double(-1.0),
                                                         minDPhi = cms.double(-1.0),
                                                         minDR = cms.double(0.0),
                                                         minInvMass = cms.double(0.0),
                                                     ),
                                                     cms.PSet(
                                                         name = cms.string('L1T_TkMuonTkIsoEle7_20'),
                                                         collection1 = cms.PSet(
                                                             objectType = cms.string('GMTTkMuons'),
                                                             minPt = cms.double(0),
                                                             maxAbsEta = cms.double(9999.)
                                                         ),
                                                         collection2 = cms.PSet(
                                                             objectType = cms.string('CL2Electrons'),
                                                             minPt = cms.double(0),
                                                             maxAbsEta = cms.double(9999.)
                                                         ),
                                                         maxDR = cms.double(1000000000.0),
                                                         maxInvMass = cms.double(1000000000.0),
                                                         minDEta = cms.double(-1.0),
                                                         minDPhi = cms.double(-1.0),
                                                         minDR = cms.double(0.0),
                                                         minInvMass = cms.double(0.0),
                                                     ),
                                                     cms.PSet(
                                                         name = cms.string('L1T_TkMu20_TkEle10'),
                                                         collection1 = cms.PSet(
                                                             objectType = cms.string('GMTTkMuons'),
                                                             minPt = cms.double(0),
                                                             maxAbsEta = cms.double(9999.)
                                                         ),
                                                         collection2 = cms.PSet(
                                                             objectType = cms.string('CL2Electrons'),
                                                             minPt = cms.double(0),
                                                             maxAbsEta = cms.double(9999.)
                                                         ),
                                                         maxDR = cms.double(1000000000.0),
                                                         maxInvMass = cms.double(1000000000.0),
                                                         minDEta = cms.double(-1.0),
                                                         minDPhi = cms.double(-1.0),
                                                         minDR = cms.double(0.0),
                                                         minInvMass = cms.double(0.0),
                                                     )
                                                 ))
