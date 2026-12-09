import FWCore.ParameterSet.Config as cms

##
## Run the HLT-tracks pixel alignment PromptCalibProd in the same process as the
## TkAlHLTTracks / TkAlHLTTracksZMuMu ALCARECO paths, e.g. with
##   -s ALCA:TkAlHLTTracks+TkAlHLTTracksZMuMu+PromptCalibProdSiPixelAliHLTHGC
## The events are then selected on the status of the ALCARECO paths of this process,
## instead of on the TriggerResults of a previous process (hltHighLevel).
##

_pathOfFilter = {
    'ALCARECOTkAlMinBiasFilterForSiPixelAliHLTHG' : 'pathALCARECOTkAlHLTTracks',
    'ALCARECOTkAlZMuMuFilterForSiPixelAliHLT'     : 'pathALCARECOTkAlHLTTracksZMuMu',
}

def selectOnALCARECOPathsOfThisProcess(process):
    for filterLabel, pathName in _pathOfFilter.items():
        if not hasattr(process, filterLabel):
            continue
        if not hasattr(process, pathName):
            raise RuntimeError("selectOnALCARECOPathsOfThisProcess: %s needs %s in the same process" % (filterLabel, pathName))
        setattr(process, filterLabel, cms.EDFilter("PathStatusFilter",
                                                   logicalExpression = cms.string(pathName)))
    return process
