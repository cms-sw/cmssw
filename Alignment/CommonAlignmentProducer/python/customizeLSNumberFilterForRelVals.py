import FWCore.ParameterSet.Config as cms

##
## Do not filter out the first 20 LS when
## running the PCL alignment in the RelVal case
##

def doNotFilterLS(process):
    if hasattr(process,'LSNumberFilter'):
        process.LSNumberFilter.minLS = 1
    return process

##
## Required 10 instead of 500 hits per structure
## when running the HG PCL alignment in the RelVal case
##

_lowEntriesPedeOptions = ['entries 10',
                          'chisqcut  30.0  4.5',
                          'threads 1 1',
                          'closeandreopen']

def _lowerHitsPerStructure(process, label, extraOptions = []):
    if hasattr(process, label):
        getattr(process, label).algoConfig.pedeSteerer.options = cms.vstring(*(_lowEntriesPedeOptions + extraOptions))

def lowerHitsPerStructure(process):
    _lowerHitsPerStructure(process, 'SiPixelAliPedeAlignmentProducerHG')
    _lowerHitsPerStructure(process, 'SiPixelAliPedeAlignmentProducerHGCombined', ['skipemptycons'])
    return process

##
## Same as above, for the HLT-based PCL alignments (HG combined and low granularity)
## (used in the Phase-2 HLT PCL relvals)
##

def lowerHitsPerStructureHLT(process):
    _lowerHitsPerStructure(process, 'SiPixelAliPedeAlignmentProducerHLTHGCombined', ['skipemptycons'])
    _lowerHitsPerStructure(process, 'SiPixelAliPedeAlignmentProducerHLT')
    return process
