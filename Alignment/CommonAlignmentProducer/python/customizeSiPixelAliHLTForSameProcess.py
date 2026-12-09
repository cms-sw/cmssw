import FWCore.ParameterSet.Config as cms

##
## Run the HLT-tracks pixel alignment PromptCalibProd (PromptCalibProdSiPixelAliHLT or
## PromptCalibProdSiPixelAliHLTHGC) in the same process as the TkAlHLTTracks / TkAlHLTTracksZMuMu
## ALCARECO paths, e.g. with
##   -s ALCA:TkAlHLTTracks+TkAlHLTTracksZMuMu+PromptCalibProdSiPixelAliHLTHGC
## The events are then selected on the status of the ALCARECO paths of this process,
## instead of on the TriggerResults of a previous process (hltHighLevel).
##

_pathOfFilter = {
    'ALCARECOTkAlMinBiasFilterForSiPixelAliHLT'   : 'pathALCARECOTkAlHLTTracks',
    'ALCARECOTkAlMinBiasFilterForSiPixelAliHLTHG' : 'pathALCARECOTkAlHLTTracks',
    'ALCARECOTkAlZMuMuFilterForSiPixelAliHLT'     : 'pathALCARECOTkAlHLTTracksZMuMu',
}

def selectOnALCARECOPathsOfThisProcess(process):
    # cmsDriver loads all the ALCARECO paths: only those in the schedule run in this process
    schedule = process.schedule_()
    scheduled = set(p.label_() for p in schedule) if schedule is not None else set(process.paths_())
    for filterLabel, pathName in _pathOfFilter.items():
        if hasattr(process, filterLabel) and pathName in scheduled:
            setattr(process, filterLabel, cms.EDFilter("PathStatusFilter",
                                                       logicalExpression = cms.string(pathName)))
    return process
