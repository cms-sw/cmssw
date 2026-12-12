import FWCore.ParameterSet.Config as cms
# 99.5%, 99%, 99% efficiency 
qualityCutDictionaryPrompt = cms.PSet(
   HighPtTripletStep   =        cms.vdouble(0.318, 0.384, 0.384)
)
qualityCutDictionaryDisplaced = cms.PSet(
   HighPtTripletStep   =        cms.vdouble(0.138, 0.175, 0.175)
)
qualityCutDictionaryPromptHighPt = cms.PSet(
   HighPtTripletStep   =        cms.vdouble(0.170, 0.237, 0.237)
)
qualityCutDictionaryDisplacedHighPt = cms.PSet(
   HighPtTripletStep   =        cms.vdouble(0.108, 0.126, 0.126)
)
