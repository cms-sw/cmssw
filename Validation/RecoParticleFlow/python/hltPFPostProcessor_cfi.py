import FWCore.ParameterSet.Config as cms
from DQMServices.Core.DQMEDHarvester import DQMEDHarvester

from Validation.RecoParticleFlow.hltPFValidation_cfi import hltPFClusterTesterECAL
_thr = [str(x).replace('.', 'p') for x in hltPFClusterTesterECAL.assocScoreThresholds]
# threshold folders of the score (MatchByScore) mode; the ShEnF ones are added by addShEnFPostProcessing
_thresholds = ['Score' + t for t in _thr]

def _legacyProfiles(thresholds):
    """(efficiencyProfile, resolutionProfile) commands of the legacy tester for the given threshold folders."""
    eff = [
        *[ item
            for thr in thresholds
            for item in (
                    # Efficiency
                    f"'{thr}/Eff_vs_En' 'Efficiency vs Energy' {thr}/SimClustersMatchedRecoClustersEn SimClustersEn",
                    f"'{thr}/Eff_vs_EnFrac' 'Efficiency vs Energy fraction' {thr}/SimClustersMatchedRecoClustersEnFrac SimClustersEnFrac",
                    f"'{thr}/Eff_vs_EnSimTrack' 'Efficiency vs SimTrack Energy' {thr}/SimClustersMatchedRecoClustersEnSimTrack SimClustersEnSimTrack",
                    f"'{thr}/Eff_vs_Pt' 'Efficiency vs p_{{T}}' {thr}/SimClustersMatchedRecoClustersPt SimClustersPt",
                    f"'{thr}/Eff_vs_Eta' 'Efficiency vs #eta' {thr}/SimClustersMatchedRecoClustersEta SimClustersEta",
                    f"'{thr}/Eff_vs_Phi' 'Efficiency vs #phi' {thr}/SimClustersMatchedRecoClustersPhi SimClustersPhi",
                    f"'{thr}/Eff_vs_Mult' 'Efficiency vs Multiplicity' {thr}/SimClustersMatchedRecoClustersMult SimClustersMult",
                    # Split rate
                    f"'{thr}/Split_vs_En' 'Split Rate vs Energy' {thr}/SimClustersMultiMatchedRecoClustersEn SimClustersEn",
                    f"'{thr}/Split_vs_EnFrac' 'Split Rate vs Energy fraction' {thr}/SimClustersMultiMatchedRecoClustersEnFrac SimClustersEnFrac",
                    f"'{thr}/Split_vs_EnSimTrack' 'Split Rate vs SimTrack Energy' {thr}/SimClustersMultiMatchedRecoClustersEnSimTrack SimClustersEnSimTrack",
                    f"'{thr}/Split_vs_Pt' 'Split Rate vs p_{{T}}' {thr}/SimClustersMultiMatchedRecoClustersPt SimClustersPt",
                    f"'{thr}/Split_vs_Eta' 'Split Rate vs #eta' {thr}/SimClustersMultiMatchedRecoClustersEta SimClustersEta",
                    f"'{thr}/Split_vs_Phi' 'Split Rate vs #phi' {thr}/SimClustersMultiMatchedRecoClustersPhi SimClustersPhi",
                    f"'{thr}/Split_vs_Mult' 'Split Rate vs Multiplicity' {thr}/SimClustersMultiMatchedRecoClustersMult SimClustersMult",
            )
          ],
        *[ item
            for thr in thresholds
            for item in (
                    # Fake rate
                    f"'{thr}/Fake_vs_En' 'Fake Rate vs Energy' {thr}/RecoClustersMatchedSimClustersEn RecoClustersEn fake",
                    f"'{thr}/Fake_vs_Pt' 'Fake Rate vs p_{{T}}' {thr}/RecoClustersMatchedSimClustersPt RecoClustersPt fake",
                    f"'{thr}/Fake_vs_Eta' 'Fake Rate vs #eta' {thr}/RecoClustersMatchedSimClustersEta RecoClustersEta fake",
                    f"'{thr}/Fake_vs_Phi' 'Fake Rate vs #phi' {thr}/RecoClustersMatchedSimClustersPhi RecoClustersPhi fake",
                    f"'{thr}/Fake_vs_Mult' 'Fake Rate vs Multiplicity' {thr}/RecoClustersMatchedSimClustersMult RecoClustersMult fake",
                    f"'{thr}/Fake_vs_Time' 'Fake Rate vs Time' {thr}/RecoClustersMatchedSimClustersTime RecoClustersTime fake",
                    # Merge rate
                    f"'{thr}/Merge_vs_En' 'Merge Rate vs Energy' {thr}/RecoClustersMultiMatchedSimClustersEn RecoClustersEn",
                    f"'{thr}/Merge_vs_Pt' 'Merge Rate vs p_{{T}}' {thr}/RecoClustersMultiMatchedSimClustersPt RecoClustersPt",
                    f"'{thr}/Merge_vs_Eta' 'Merge Rate vs #eta' {thr}/RecoClustersMultiMatchedSimClustersEta RecoClustersEta",
                    f"'{thr}/Merge_vs_Phi' 'Merge Rate vs #phi' {thr}/RecoClustersMultiMatchedSimClustersPhi RecoClustersPhi",
                    f"'{thr}/Merge_vs_Mult' 'Merge Rate vs Mult' {thr}/RecoClustersMultiMatchedSimClustersMult RecoClustersMult",
                    f"'{thr}/Merge_vs_Time' 'Merge Rate vs Time' {thr}/RecoClustersMultiMatchedSimClustersTime RecoClustersTime",
            )
          ],
    ]
    res = [
        *[ item
            for thr in thresholds
            for item in (
                    f"'{thr}/ResponseE_En' 'Response vs Energy' {thr}/ResponseE_En rms",
                    f"'{thr}/ResponseE_EnFrac' 'Response vs Energy fraction' {thr}/ResponseE_EnFrac rms",
                    f"'{thr}/ResponseE_EnSimTrack' 'Response vs SimTrack Energy' {thr}/ResponseE_EnSimTrack rms",
                    f"'{thr}/ResponseE_Pt' 'Response vs  p_{{T}}' {thr}/ResponseE_Pt rms",
                    f"'{thr}/ResponseE_Eta' 'Response vs #eta' {thr}/ResponseE_Eta rms",
                    f"'{thr}/ResponseE_Phi' 'Response vs #phi' {thr}/ResponseE_Phi rms",
                    f"'{thr}/ResponseE_Mult' 'Response vs Multiplicity' {thr}/ResponseE_Mult rms"
            )
            ],
    ]
    return eff, res


_legacyEff, _legacyRes = _legacyProfiles(_thresholds)
hltPFClusterPostProcessor = DQMEDHarvester(
    "DQMGenericClient",
    subDirs=cms.untracked.vstring("HLT/*"),
    efficiency = cms.vstring(), # no 2D ratio maps: the plot script builds them from the 2D numerators and denominators
    efficiencyProfile = cms.untracked.vstring(*_legacyEff), # for smoother rebinning
    resolution = cms.vstring(),
    resolutionProfile = cms.untracked.vstring(*_legacyRes),
    verbose = cms.untracked.uint32(2),
    outputFileName = cms.untracked.string("")
)

# Truth-graph tester: same structure, truth objects instead of SimClusters
_truthVars = ["En", "Pt", "Eta", "Phi", "Mult"]

def _truthProfiles(thresholds):
    """(efficiencyProfile, resolutionProfile) commands of the truth-graph tester for the given threshold folders."""
    eff = [ item
            for thr in thresholds
            for v in _truthVars + ["PtLow"]
            for item in (
                f"'{thr}/Eff_vs_{v}' 'Efficiency vs {v}' {thr}/TruthMatchedReco{v} Truth{v}",
                f"'{thr}/Split_vs_{v}' 'Split Rate vs {v}' {thr}/TruthMultiMatchedReco{v} Truth{v}",
                f"'{thr}/SplitBrem_vs_{v}' 'Brem/conversion split rate vs {v}' {thr}/TruthSplitBrem{v} Truth{v}",
                f"'{thr}/SplitAlgo_vs_{v}' 'Algorithmic split rate vs {v}' {thr}/TruthSplitAlgo{v} Truth{v}",
            ) ]
    eff += [ item
             for thr in thresholds
             for v in _truthVars + ["PtLow", "Time"]
             for item in (
                 f"'{thr}/Fake_vs_{v}' 'Fake Rate vs {v}' {thr}/RecoMatchedTruth{v} Reco{v} fake",
                 f"'{thr}/Merge_vs_{v}' 'Merge Rate vs {v}' {thr}/RecoMultiMatchedTruth{v} Reco{v}",
             ) ]
    res = [ f"'{thr}/Response{kind}E_{v}' 'Response ({kind}) vs {v}' {thr}/Response{kind}E_{v} rms"
            for thr in thresholds for kind in ("Best", "Sum") for v in _truthVars ]
    return eff, res

_truthEff, _truthRes = _truthProfiles(_thresholds)
hltPFClusterTruthGraphPostProcessor = DQMEDHarvester(
    "DQMGenericClient",
    subDirs=cms.untracked.vstring("HLT/*"),
    efficiency = cms.vstring(),
    efficiencyProfile = cms.untracked.vstring(*_truthEff),
    resolution = cms.vstring(),
    resolutionProfile = cms.untracked.vstring(*_truthRes),
    verbose = cms.untracked.uint32(2),
    outputFileName = cms.untracked.string("")
)

def addShEnFPostProcessing(processor, truthGraph):
    """Opt-in: also harvest the ShEnF threshold folders (to pair with addShEnFPFClusterTesters)."""
    thrs = ['ShEnF' + t for t in _thr]
    eff, res = (_truthProfiles if truthGraph else _legacyProfiles)(thrs)
    processor.efficiencyProfile.extend(eff)
    processor.resolutionProfile.extend(res)
