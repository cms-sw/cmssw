import FWCore.ParameterSet.Config as cms

from Validation.RecoTau.ticlTauPostValidation_cfi import (
    hlt_effs as _hlt_effs,
    ticlTauHarvester as _ticlTauHarvester,
)

recoTiclTauHarvester = _ticlTauHarvester.clone()

hltTiclTauHarvester = _ticlTauHarvester.clone(
    verbose=cms.untracked.uint32(5),
    subDirs=cms.untracked.vstring("HLT/Tau/ticlTauValidator/*"),
    efficiency=cms.vstring(*_hlt_effs),
)

# The default sequence harvests the HLT histograms.
# Schedule the RECO harvester in workflows that also run recoTiclTauValidator.
ticlTauHarvesting = cms.Sequence(hltTiclTauHarvester)
