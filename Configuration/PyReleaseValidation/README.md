# runTheMatrix.py

## Upgrade workflows

To list the upgrade workflows:
```
runTheMatrix.py --what upgrade -n
```

To make an upgrade workflow visible to the regular matrix, add it to:
* [relval_2017.py](./python/relval_2017.py) (for Run 2 and Run 3)
* [relval_Run4.py](./python/relval_Run4.py) (for Phase 2)

All workflows in the regular matrix can be run in IB tests,
so this should only be done for fully functional workflows.

To add a workflow to the PR tests, modify the `'limited'` list in
[runTheMatrix.py](./scripts/runTheMatrix.py).
(This should be done sparingly to limit the computational burden of PR tests.)

### Special workflow offsets

Special workflows are defined in [upgradeWorkflowComponents.py](./python/upgradeWorkflowComponents.py).
Each workflow must have a unique offset.
The base `UpgradeWorkflow` class can be extended to implement a particular special workflow,
specifying which steps to modify and for which conditions to create the workflow.

The offsets currently in use are:
* 0.1: Tracking-only validation and DQM
* 0.2: Tracking Run-2 era, `Run2_2017_trackingRun2`
* 0.3: 0.1 + 0.2
* 0.4: LowPU tracking era, `Run2_2017_trackingLowPU`
* 0.402: Alpaka, pixel only quadruplets, portable
* 0.4021: Alpaka, pixel only quadruplets with CA extension to the outer tracker (`phase2CAExtension`), portable
* 0.4022: Alpaka, pixel only quadruplets with CA extension to the outer tracker (`phase2CAExtension`), and two iterations (`caTwoIterations`), portable
* 0.403: Alpaka, pixel only quadruplets, portable vs. CPU validation
* 0.404: Alpaka, pixel only quadruplets, portable profiling
* 0.4021: Alpaka, pixel only quadruplets with CA extension to the outer tracker (`phase2CAExtension`), portable
* 0.406: Alpaka, pixel only, CA extended to outer-tracker vector hits (`phase2CAVectorHits`), portable (Run4 only)
* 0.407: Alpaka, pixel only, CA extended to outer-tracker vector hits (`phase2CAVectorHits`), portable vs. CPU validation (Run4 only)
* 0.408: Alpaka, pixel only, CA extended to outer-tracker vector hits (`phase2CAVectorHits`), portable profiling (Run4 only)
* 0.412: Alpaka, ECAL only, portable
* 0.413: Alpaka, ECAL only, portable vs. CPU validation
* 0.422: Alpaka, HCAL only, portable
* 0.423: Alpaka, HCAL only, portable vs CPU validation
* 0.424: Alpaka, HCAL only, portable profiling
* 0.492: Alpaka, full reco with pixel quadruplets
* 0.496: Alpaka, full reco with pixel triplets
* 0.5: Legacy pixel tracking only (CPU)
* 0.511: Legacy ECAL reco only (CPU)
* 0.521: Legacy HCAL reco only (CPU)
* 0.532: HGCAL reco only with the ticl_v6 process modifier (TICLv6)
* 0.6: HE Collapse (old depth segmentation for 2018)
* 0.601: HLT as separate step
* 0.7: trackingMkFit modifier
* 0.701: DisplacedRegionalStep tracking iteration for Run-3
* 0.702: trackingMkFit modifier for Phase-2 (initialStep only)
* 0.711: LST+mkFit tracking (Phase-2 only), initialStep+HighPtTripletStep only, on CPU
* 0.712: LST+mkFit tracking (Phase-2 only), initialStep+HighPtTripletStep only, on GPU (if available)
* 0.713: LST+mkFit tracking (Phase-2 only), initialStep+HighPtTripletStep only, on GPU (if available), CPU vs. GPU
* 0.714: LST+mkFit tracking (Phase-2 only), all iterations, full reco, on CPU
* 0.715: LST+mkFit tracking (Phase-2 only), all iterations, full reco, on GPU (if available)
* 0.716: LST+mkFit tracking (Phase-2 only), all iterations including JetCore, full reco, on CPU
* 0.717: LST+mkFit tracking (Phase-2 only), all iterations including JetCore, full reco, on GPU (if available)
* 0.718: MTD track extension with Alpaka (`trackExtenderWithMTDPortable`, Phase-2 only), full reco, on GPU (if available)
* 0.7181: MTD track extension with Alpaka (`trackExtenderWithMTDPortable`, Phase-2 only), full reco, on GPU (if available), CPU vs. GPU validation
* 0.7182: MTD track extension with Alpaka (`trackExtenderWithMTDPortable`, Phase-2 only), reco only, on GPU (if available), for profiling
* 0.75: HLT phase-2 timing menu
* 0.7501: HLT phase-2 tracking-only menu
* 0.7502: HLT phase-2 menu, with tracking ntuple
* 0.7503: HLT phase-2 menu, CPU vs. GPU validation
* 0.7504: HLT phase-2 development menu (with the v0p0_2026 L1 menu)
* 0.751: HLT phase-2 timing menu Alpaka variant
* 0.7511: HLT phase-2 timing menu with portable e/gamma pixel seeding
* 0.753: HLT phase-2 timing menu legacy tracking
* 0.7531: HLT phase-2 timing menu LST building variant
* 0.7532: HLT phase-2 timing menu mkFitFit variant
* 0.7533: HLT phase-2 timing menu, vector-hit-based pixel CA (`phase2CAVectorHits`)
* 0.756: HLT phase-2 timing menu ticl_barrel variant
* 0.7561: HLT phase-2 timing menu ticlv5TrackLinkingGNN variant
* 0.7562: HLT phase-2 timing menu mtd_at_hlt variant
* 0.759: HLT phase-2 menu, with NANO:@Phase2HLT
* 0.7591: HLT phase-2 menu, with NANO:@Phase2HLTVal
* 0.7592: HLT phase-2 menu, with NANO:@Phase2HLTVal (and nanoDQM)
* 0.76: HLT phase-2 reduced menu, with DIGI step
* 0.77: HLT phase-2 NGT Scouting menu
* 0.771: HLT phase-2 NGT Scouting menu, Alpaka, TICL-Barrel
* 0.7711: HLT phase-2 NGT Scouting menu with Pixeltracks CA Extension + LST T5s as GeneralTracks
* 0.772: HLT phase-2 NGT Scouting menu, with NANO:@NGTScouting
* 0.7721: HLT phase-2 NGT Scouting menu, with NANO:@NGTScouting (and nanoDQM)
* 0.7722: HLT phase-2 NGT Scouting menu, with NANO:@NGTScoutingVal
* 0.7723: HLT phase-2 NGT Scouting menu, with NANO:@NGTScoutingVal+@Phase2L1DPGwithGen (L1+HLT objects)
* 0.778 L3 Tracker Muons reconstruction Outside-In first, HLT Muon NanoAOD
* 0.7781 L3 Tracker Muons single-iteration Inside-Out reconstruction seeded by Pixel Tracks (`phase2MuonPixelTracksSelector`), HLT Muon NanoAOD
* 0.7782 L3 Tracker Muons single-iteration Inside-Out reconstruction seeded by LST seeds (`phase2MuonSeedsSelector`), HLT Muon NanoAOD
* 0.78: Complete L1 workflow
* 0.781: Complete L1 workflow, producing FEVT and NANO output L1/P2GT objects
* 0.782: Complete L1 workflow, producing only NANO output L1/P2GT objects
* 0.8: BPH Parking (Run-2)
* 0.81: Running also HeavyFlavor DQM
* 0.82: Displaced vertex
* 0.85: Phase-2 Heavy Ion
* 0.9: Vector hits
* 0.12: Neutron background
* 0.13: MLPF algorithm
* 0.15: JME NanoAOD
* 0.17: Run-3 deep core seeding for JetCore iteration
* 0.18  Run-3 SiPixel Digi Morphing
* 0.19: ECAL SuperClustering with DeepSC algorithm
* 0.21: Production-like sequence
* 0.21X1 : Production-like sequence with classical mixing PU=X (X=10,20,30,40,50,60,70,80,90,100,120,140,160,180)
* 0.24: 0 Tesla (Run-2, Run-3)
* 0.31: Photon energy corrections with DRN architecture
* 0.61: ECAL `phase2_ecal_devel` era, on CPU
* 0.612: ECAL `phase2_ecal_devel` era, with Alpaka reconstruction
* 0.6199: ECAL `phase2_ecal_devel` era, on CPU and with premixing stage1+stage2
* 0.61299: ECAL `phase2_ecal_devel` era, with Alpaka reconstruction and premixing stage1+stage2
* 0.62: RPC `phase2_rpc_devel` era, with new iRPC and RPC Phase-2 digi formats
* 0.622: ECAL `phase2_ecal_devel` era, with APD spike signals mixed into the ECAL digis and Alpaka reconstruction.
* 0.631: ECAL component-method based digis
* 0.632: ECAL component-method based finely-sampled waveforms
* 0.633: ECAL phase2 Trigger Primitive
* 0.634: ECAL phase2 Trigger Primitive + component-method based digis
* 0.635: ECAL phase2 Trigger Primitive + component-method based finely-sampled waveforms
* 0.91: Track DNN modifier
* 0.95: Hybrid PU (FullSim signal + FastSim PU) stage2
* 0.96: Hybrid PU (FullSim signal + FastSim PU) stage1+stage2
* 0.97: Premixing stage1
* 0.98: Premixing stage2
* 0.99: Premixing stage1+stage2
* 0.999: 0.99 with Phase-2 premixing with PU50
* 0.9821: Production-like premixing stage2
* 0.9921: Production-like premixing stage1+stage2
* 0.911: DD4hep reading geometry from XML
* 0.912: DD4hep reading geometry from the DB
* 0.914: DDD DB
* 0.101: Phase-2 aging, 1000fb-1
* 0.103: Phase-2 aging, 3000fb-1
* 0.204: HGCAL superclustering : using Mustache in TICL
* 0.205: HGCAL superclustering : using old PFCluster-based Mustache algorithm with TICL
* 0.207: TICLv6 : HLT and offline reconstruction with the ticl_v6 process modifier
* 0.209: TICL barrel : run TICL in HGCAL and barrel calorimeters
* 0.212: Enables offline HGCAL/TICL NanoAOD: NANO:@HGCAL
* 0.213: Enables offline HGCAL/TICL NanoAOD with Sim objects for validation purposes: NANO:@HGCALVal
* 0.2091: TICL barrel with CaloParticles from PU enabled
* 0.302: FastSim Run-3 trackingOnly validation
* 0.303: FastSim Run-3 MB for mixing
* 0.9001: Sonic Triton
* 0.278: Weighted Vertexing in Blocks
* 0.279: Weighted Vertexing in Blocks and tracking only wf
* 0.111: Activate OuterTracker inefficiency (PS-p: bias rails inefficiency only)
* 0.112: Activate OuterTracker inefficiency (PS-p: bias rails inefficiency; PS-s and SS: 1% bad strips)
* 0.113: Activate OuterTracker inefficiency (PS-p: bias rails inefficiency; PS-s and SS: 5% bad strips)
* 0.114: Activate OuterTracker inefficiency (PS-p: bias rails inefficiency; PS-s and SS: 10% bad strips)
* 0.141: Activate emulation of the signal shape of the InnerTracker FE chip (CROC)
* 0.186: Run-3 goodEdgeAlgo CPE
