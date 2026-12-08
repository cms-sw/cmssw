import FWCore.ParameterSet.Config as cms
from DQMServices.Core.DQMEDHarvester import DQMEDHarvester

from Validation.RecoParticleFlow.hltPFValidation_cfi import hltPFClusterTesterECAL
_thr = [str(x).replace('.', 'p') for x in hltPFClusterTesterECAL.assocScoreThresholds]
# threshold folders of the score (MatchByScore) and shared-energy-fraction (MatchByShEnF) modes
_thresholds = [pre + t for pre in ('Score', 'ShEnF') for t in _thr]

hltPFClusterPostProcessor = DQMEDHarvester(
    "DQMGenericClient",
    subDirs=cms.untracked.vstring("HLT/*"),
    efficiency = cms.vstring(
        *[ item
            for thr in _thresholds
            for item in (
                    f"'{thr}/Eff_vs_EnEta' 'Efficiency vs Energy-#eta' {thr}/SimClustersMatchedRecoClustersEn_Eta SimClustersEn_Eta",          
                    f"'{thr}/Eff_vs_EnPhi' 'Efficiency vs Energy-#phi' {thr}/SimClustersMatchedRecoClustersEn_Phi SimClustersEn_Phi",          
                    f"'{thr}/Eff_vs_EnMult' 'Efficiency vs Energy-Mult' {thr}/SimClustersMatchedRecoClustersEn_Mult SimClustersEn_Mult",       
                    f"'{thr}/Eff_vs_EnFracEta' 'Efficiency vs Energy fraction-#eta' {thr}/SimClustersMatchedRecoClustersEnFrac_Eta SimClustersEnFrac_Eta",          
                    f"'{thr}/Eff_vs_EnFracPhi' 'Efficiency vs Energy fraction-#phi' {thr}/SimClustersMatchedRecoClustersEnFrac_Phi SimClustersEnFrac_Phi",          
                    f"'{thr}/Eff_vs_EnFracMult' 'Efficiency vs Energy fraction-Mult' {thr}/SimClustersMatchedRecoClustersEnFrac_Mult SimClustersEnFrac_Mult",       
                    f"'{thr}/Eff_vs_EnSimTrackEta' 'Efficiency vs SimTrack Energy-#eta' {thr}/SimClustersMatchedRecoClustersEnSimTrack_Eta SimClustersEnSimTrack_Eta",          
                    f"'{thr}/Eff_vs_EnSimTrackPhi' 'Efficiency vs SimTrack Energy-#phi' {thr}/SimClustersMatchedRecoClustersEnSimTrack_Phi SimClustersEnSimTrack_Phi",          
                    f"'{thr}/Eff_vs_EnSimTrackMult' 'Efficiency vs SimTrack Energy-Mult' {thr}/SimClustersMatchedRecoClustersEnSimTrack_Mult SimClustersEnSimTrack_Mult",       
                    f"'{thr}/Eff_vs_PtEta' 'Efficiency vs p_{{T}}-#eta' {thr}/SimClustersMatchedRecoClustersPt_Eta SimClustersPt_Eta",             
                    f"'{thr}/Eff_vs_PtPhi' 'Efficiency vs p_{{T}}-#phi' {thr}/SimClustersMatchedRecoClustersPt_Phi SimClustersPt_Phi",             
                    f"'{thr}/Eff_vs_PtMult' 'Efficiency vs p_{{T}}-Mult' {thr}/SimClustersMatchedRecoClustersPt_Mult SimClustersPt_Mult",          
                    f"'{thr}/Eff_vs_MultEta' 'Efficiency vs Mult-#eta' {thr}/SimClustersMatchedRecoClustersMult_Eta SimClustersMult_Eta",          
                    f"'{thr}/Eff_vs_MultPhi' 'Efficiency vs Mult-#phi' {thr}/SimClustersMatchedRecoClustersMult_Phi SimClustersMult_Phi",          
            )
            ],
        *[ item
            for thr in _thresholds
            for item in (    
                    f"'{thr}/Fake_vs_EnEta' 'Fake Rate vs Energy-#eta' {thr}/RecoClustersMatchedSimClustersEn_Eta RecoClustersEn_Eta fake",    
                    f"'{thr}/Fake_vs_EnPhi' 'Fake Rate vs Energy-#phi' {thr}/RecoClustersMatchedSimClustersEn_Phi RecoClustersEn_Phi fake",    
                    f"'{thr}/Fake_vs_EnMult' 'Fake Rate vs Energy-Mult' {thr}/RecoClustersMatchedSimClustersEn_Mult RecoClustersEn_Mult fake", 
                    f"'{thr}/Fake_vs_PtEta' 'Fake Rate vs p_{{T}}-#eta' {thr}/RecoClustersMatchedSimClustersPt_Eta RecoClustersPt_Eta fake",       
                    f"'{thr}/Fake_vs_PtPhi' 'Fake Rate vs p_{{T}}-#phi' {thr}/RecoClustersMatchedSimClustersPt_Phi RecoClustersPt_Phi fake",       
                    f"'{thr}/Fake_vs_PtMult' 'Fake Rate vs p_{{T}}-Mult' {thr}/RecoClustersMatchedSimClustersPt_Mult RecoClustersPt_Mult fake",    
                    f"'{thr}/Fake_vs_MultEta' 'Fake Rate vs Mult-#eta' {thr}/RecoClustersMatchedSimClustersMult_Eta RecoClustersMult_Eta fake",    
                    f"'{thr}/Fake_vs_MultPhi' 'Fake Rate vs Mult-#phi' {thr}/RecoClustersMatchedSimClustersMult_Phi RecoClustersMult_Phi fake",
                    f"'{thr}/Fake_vs_EnTime' 'Fake Rate vs Energy-Time' {thr}/RecoClustersMatchedSimClustersEn_Time RecoClustersEn_Time fake",
                    f"'{thr}/Fake_vs_EtaTime' 'Fake Rate vs #eta-Time' {thr}/RecoClustersMatchedSimClustersEta_Time RecoClustersEta_Time fake",
                    f"'{thr}/Fake_vs_PhiTime' 'Fake Rate vs #phi-Time' {thr}/RecoClustersMatchedSimClustersPhi_Time RecoClustersPhi_Time fake",
                    f"'{thr}/Fake_vs_MultTime' 'Fake Rate vs Mult-Time' {thr}/RecoClustersMatchedSimClustersMult_Time RecoClustersMult_Time fake",
            )
            ],
    ),
    efficiencyProfile = cms.untracked.vstring( # for smoother rebinning
        *[ item
            for thr in _thresholds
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
            for thr in _thresholds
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
    ),
    resolution = cms.vstring(),
    resolutionProfile = cms.untracked.vstring(
        *[ item
            for thr in _thresholds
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
        ),
    verbose = cms.untracked.uint32(2), 
    outputFileName = cms.untracked.string("")
)

# Truth-graph tester: same structure, truth objects instead of SimClusters
_truthVars = ["En", "Pt", "Eta", "Phi", "Mult"]
_truthVarNames = {"En": "Energy", "Pt": "p_{{T}}", "Eta": "#eta", "Phi": "#phi", "Mult": "Multiplicity", "Time": "Time"}
_truthVars2D = [("En", "Eta"), ("En", "Phi"), ("En", "Mult"), ("Pt", "Eta"), ("Pt", "Phi"), ("Pt", "Mult"), ("Mult", "Eta"), ("Mult", "Phi")]
_recoVars2D = [("En", "Eta"), ("En", "Phi"), ("En", "Mult"), ("Pt", "Eta"), ("Pt", "Phi"), ("Pt", "Mult"), ("Mult", "Eta"), ("Mult", "Phi"),
               ("En", "Time"), ("Eta", "Time"), ("Phi", "Time"), ("Mult", "Time")]

hltPFClusterTruthGraphPostProcessor = DQMEDHarvester(
    "DQMGenericClient",
    subDirs=cms.untracked.vstring("HLT/*"),
    efficiency = cms.vstring(
        *[ f"'{thr}/Eff_vs_{x}{y}' 'Efficiency vs {_truthVarNames[x]}-{_truthVarNames[y]}' {thr}/TruthMatchedReco{x}_{y} Truth{x}_{y}"
           for thr in _thresholds for (x, y) in _truthVars2D ],
        *[ f"'{thr}/Fake_vs_{x}{y}' 'Fake Rate vs {_truthVarNames[x]}-{_truthVarNames[y]}' {thr}/RecoMatchedTruth{x}_{y} Reco{x}_{y} fake"
           for thr in _thresholds for (x, y) in _recoVars2D ],
    ),
    efficiencyProfile = cms.untracked.vstring(
        *[ item
           for thr in _thresholds
           for v in _truthVars + ["PtLow"]
           for item in (
               f"'{thr}/Eff_vs_{v}' 'Efficiency vs {v}' {thr}/TruthMatchedReco{v} Truth{v}",
               f"'{thr}/Split_vs_{v}' 'Split Rate vs {v}' {thr}/TruthMultiMatchedReco{v} Truth{v}",
               f"'{thr}/SplitBrem_vs_{v}' 'Brem/conversion split rate vs {v}' {thr}/TruthSplitBrem{v} Truth{v}",
               f"'{thr}/SplitAlgo_vs_{v}' 'Algorithmic split rate vs {v}' {thr}/TruthSplitAlgo{v} Truth{v}",
           )
        ],
        *[ item
           for thr in _thresholds
           for v in _truthVars + ["PtLow", "Time"]
           for item in (
               f"'{thr}/Fake_vs_{v}' 'Fake Rate vs {v}' {thr}/RecoMatchedTruth{v} Reco{v} fake",
               f"'{thr}/Merge_vs_{v}' 'Merge Rate vs {v}' {thr}/RecoMultiMatchedTruth{v} Reco{v}",
           )
        ],
    ),
    resolution = cms.vstring(),
    resolutionProfile = cms.untracked.vstring(
        *[ f"'{thr}/Response{kind}E_{v}' 'Response ({kind}) vs {v}' {thr}/Response{kind}E_{v} rms"
           for thr in _thresholds for kind in ("Best", "Sum") for v in _truthVars ],
    ),
    verbose = cms.untracked.uint32(2),
    outputFileName = cms.untracked.string("")
)
