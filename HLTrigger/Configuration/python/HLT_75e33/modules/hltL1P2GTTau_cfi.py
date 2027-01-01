import FWCore.ParameterSet.Config as cms

hltL1P2GTTau = cms.EDFilter("HLTP2GTSingleObjectFilter",
                            saveTags = cms.bool(True),
                            l1GTAlgoBlockTag = cms.InputTag('l1tGTAlgoBlockProducer'),
                            minN = cms.uint32(1),
                            l1GTAlgos = cms.VPSet(
                                cms.PSet(
                                    name = cms.string('L1T_DoublePuppiTau52_52'),
                                    collection = cms.PSet(
                                        objectType = cms.string('CL2Taus'),
                                        minPt = cms.double(0),
                                        maxAbsEta = cms.double(9999.)
                                    )
                                )
                            ))
