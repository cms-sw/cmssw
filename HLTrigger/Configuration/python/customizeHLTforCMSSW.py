import FWCore.ParameterSet.Config as cms

# helper functions
from HLTrigger.Configuration.common import *

# add one customisation function per PR
# - put the PR number into the name of the function
# - add a short comment
# for example:

# CCCTF tuning
# def customiseFor12718(process):
#     for pset in process._Process__psets.values():
#         if hasattr(pset,'ComponentType'):
#             if (pset.ComponentType == 'CkfBaseTrajectoryFilter'):
#                 if not hasattr(pset,'minGoodStripCharge'):
#                     pset.minGoodStripCharge = cms.PSet(refToPSet_ = cms.string('HLTSiStripClusterChargeCutNone'))
#     return process

def customiseForOffline(process):
    # For running HLT offline and relieve the strain on Frontier so it will no longer inject a
    # transaction id which tells Frontier to add a unique "&freshkey" to many query URLs.
    # That was intended as a feature to only be used by the Online HLT, to guarantee that fresh conditions
    # from the database were loaded at each Lumi section
    # Seee CMSHLT-3123 for further details
    if hasattr(process, 'GlobalTag'):
        # Set ReconnectEachRun and RefreshEachRun to False
        process.GlobalTag.ReconnectEachRun = cms.untracked.bool(False)
        process.GlobalTag.RefreshEachRun = cms.untracked.bool(False)

        if hasattr(process.GlobalTag, 'toGet'):
            # Filter out PSet objects containing only 'record' and 'refreshTime'
            process.GlobalTag.toGet = [
                pset for pset in process.GlobalTag.toGet
                if set(pset.parameterNames_()) != {'record', 'refreshTime'}
            ]

    return process


def replace_all_pixel_seed_inputtags(process):
    import FWCore.ParameterSet.Config as cms

    replacements = {
        "hltEgammaElectronPixelSeeds": "hltEgammaFittedElectronPixelSeeds",
        "hltEgammaElectronPixelSeedsUnseeded": "hltEgammaFittedElectronPixelSeedsUnseeded",
        "hltEgammaElectronPixelSeedsForBParkingUnseeded": "hltEgammaFittedElectronPixelSeedsForBParkingUnseeded",
    }

    InputTag = cms.InputTag
    skip_modules = set(replacements.values())

    def replace_in_module(name, module):
        # ! Skip the module that PRODUCES the product we are renaming
        if name in skip_modules:
            return

        for pName in module.parameters_():
            val = getattr(module, pName)

            # --- Case 1: a single InputTag ---
            if isinstance(val, InputTag):
                old_mod = val.getModuleLabel()
                if old_mod in replacements:
                    setattr(module, pName,
                            cms.InputTag(replacements[old_mod],
                                         val.getProductInstanceLabel(),
                                         val.getProcessName()))
            # --- Case 2: VInputTag / list of InputTag ---
            elif isinstance(val, (cms.VInputTag, list, tuple)):
                new_list = []
                changed = False
                for it in val:
                    if isinstance(it, InputTag) and it.getModuleLabel() in replacements:
                        old_mod = it.getModuleLabel()
                        it = cms.InputTag(replacements[old_mod],
                                          it.getProductInstanceLabel(),
                                          it.getProcessName())
                        changed = True
                    new_list.append(it)
                if changed:
                    setattr(module, pName, type(val)(new_list))

            # --- Case 3: nested PSet ---
            elif hasattr(val, "parameters_"):
                replace_in_pset(val)

    def replace_in_pset(pset):
        for pName in pset.parameters_():
            val = getattr(pset, pName)
            if isinstance(val, InputTag):
                old_mod = val.getModuleLabel()
                if old_mod in replacements:
                    setattr(pset, pName,
                            cms.InputTag(replacements[old_mod],
                                         val.getProductInstanceLabel(),
                                         val.getProcessName()))
            elif isinstance(val, (cms.VInputTag, list, tuple)):
                new_list = []
                changed = False
                for it in val:
                    if isinstance(it, InputTag) and it.getModuleLabel() in replacements:
                        old_mod = it.getModuleLabel()
                        it = cms.InputTag(replacements[old_mod],
                                          it.getProductInstanceLabel(),
                                          it.getProcessName())
                        changed = True
                    new_list.append(it)
                if changed:
                    setattr(pset, pName, type(val)(new_list))
            elif hasattr(val, "parameters_"):
                replace_in_pset(val)

    # Apply to all modules
    for name,mod in process.producers_().items():
        replace_in_module(name,mod)
    for name,mod in process.filters_().items():
        replace_in_module(name,mod)
    for name,mod in process.analyzers_().items():
        replace_in_module(name,mod)

    # also walk top-level PSets
    for pset in process.psets_().values():
        replace_in_pset(pset)

def customizeHLTfor49436(process):

    # Replace Ele Pixel Seeds Doublets/Triplets
    replacements = {
        "hltElePixelSeedsDoublets": ("hltElePixelHitDoublets"),
        "hltElePixelSeedsDoubletsUnseeded": ("hltElePixelHitDoubletsUnseeded"),
        "hltElePixelSeedsTriplets": ("hltElePixelHitTriplets"),
        "hltElePixelSeedsTripletsUnseeded": ("hltElePixelHitTripletsUnseeded"),
    }

    for module_name, hitset in replacements.items():
        if hasattr(process, module_name):
            setattr(
                process,
                module_name,
                cms.EDProducer(
                    "FakeStateSeedCreatorFromRegionConsecutiveHitsEDProducer",
                    seedingHitSets=cms.InputTag(hitset),
                    SeedComparitorPSet=cms.PSet(
                        ComponentName=cms.string("none")
                    )
                )
            )

    # Add new ElectronSeedFitter modules
    fitter_configs = {
        "hltEgammaFittedElectronPixelSeeds": "hltEgammaElectronPixelSeeds",
        "hltEgammaFittedElectronPixelSeedsUnseeded": "hltEgammaElectronPixelSeedsUnseeded",
        "hltEgammaFittedElectronPixelSeedsForBParkingUnseeded": "hltEgammaElectronPixelSeedsForBParkingUnseeded",
    }

    for mod_name, input_collection in fitter_configs.items():
        setattr(
            process,
            mod_name,
            cms.EDProducer(
                "ElectronSeedFitter",
                eleSeedCollection=cms.InputTag(input_collection),
                propagator=cms.string("PropagatorWithMaterialParabolicMf"),
                SeedMomentumForBOFF=cms.double(5.0),
                OriginTransverseErrorMultiplier=cms.double(1.0),
                MinOneOverPtError=cms.double(1.0),
                TTRHBuilder=cms.string("hltESPTTRHBWithTrackAngle"),
                magneticField=cms.string("ParabolicMf"),
                beamSpot=cms.InputTag("hltOnlineBeamSpot"),
                ptMin = cms.double( 1.5 ),
                originHalfLength = cms.double( 12.5 ),
                originRadius = cms.double( 0.05 )
            )
        )

    # Global replacements of pixel seed producers
    replace_all_pixel_seed_inputtags(process)

    # Insert new modules into the 3 sequences
    # Mapping of sequences -> (new module, pixelMatchVars module)
    seq_updates = [
        ("HLTElePixelMatchSequence",
         "hltEgammaFittedElectronPixelSeeds",
         "hltEgammaPixelMatchVars"),

        ("HLTElePixelMatchUnseededSequence",
         "hltEgammaFittedElectronPixelSeedsUnseeded",
         "hltEgammaPixelMatchVarsUnseeded"),

        ("HLTElePixelMatchUnseededSequenceForBParking",
         "hltEgammaFittedElectronPixelSeedsForBParkingUnseeded",
         "hltEgammaPixelMatchVarsForBParkingUnseeded"),
    ]

    for seq_name, new_mod, match_mod in seq_updates:
        if hasattr(process, seq_name) and hasattr(process, new_mod) and hasattr(process, match_mod):
            seq = getattr(process, seq_name)
            new_module = getattr(process, new_mod)
            match_module = getattr(process, match_mod)
            # Insert the new module immediately before pixelMatchVars
            seq.replace(match_module, new_module + match_module)

    return process


def customizeHLTfor51085(process):
    """ This customizer
        - adds some of the geometry parameters used to fill the CAGeometry:
            - minZ -> minInner
            - maxZ -> maxInner
            - maxR -> maxDR
        - for pp and HIN hlt setups.
    """
 
    ca_producers_pp = ['CAHitNtupletAlpakaPhase1@alpaka','alpaka_serial_sync::CAHitNtupletAlpakaPhase1']
    ca_producers_hi = ['CAHitNtupletAlpakaHIonPhase1@alpaka','alpaka_serial_sync::CAHitNtupletAlpakaHIonPhase1']
    ca_producers = ca_producers_pp + ca_producers_hi

    for ca_producer in ca_producers:
        for prod in producers_by_type(process, ca_producer):

            # get the current geometry
            geometry = getattr(prod, "geometry")

            nLayers = len(geometry.caDCACuts)
            nPairs = len(geometry.maxDR)
            
            # new geometry parameters
            if not hasattr(geometry, "startMaxInnerR"):
                setattr(geometry, "startMaxInnerR", cms.vdouble([1000.] * nLayers))
                
            if not hasattr(geometry, "maxDCurv"):
                setattr(geometry, "maxDCurv", cms.vdouble([1000.] * nLayers))
                
            if not hasattr(geometry, "floorDCurv"):
                setattr(geometry, "floorDCurv", cms.vdouble([1000.] * nLayers))
                
            if not hasattr(geometry, "fishboneCuts"):
                setattr(geometry, "fishboneCuts", cms.vdouble([0.99999] * nLayers))
                
            if not hasattr(geometry, "skipsLayers"):
                setattr(geometry, "skipsLayers", cms.vuint32([False] * nPairs))

            # set the full geometry
            setattr(prod, 'geometry', geometry)

    return process


def customizeHLTfor52006(process):
    """ This customizer
        - adds the ONNXService, required by all the modules that use the ONNX Runtime,
          if the menu contains any of them.
    """

    onnx_modules = [
        'BoostedJetONNXJetTagsProducer',
        'DeepCombinedONNXJetTagsProducer',
        'DeepDoubleXONNXJetTagsProducer',
        'DeepFlavourONNXJetTagsProducer',
        'DeepVertexONNXJetTagsProducer',
        'HLTParticleTransformerAK4ONNXJetTagsProducer',
        'ParticleTransformerAK4ONNXJetTagsProducer',
        'UnifiedParticleTransformerAK4ONNXJetTagsProducer',
    ]

    if not hasattr(process, 'ONNXService') and next(producers_by_type(process, *onnx_modules), None) is not None:
        process.ONNXService = cms.Service('ONNXService',
          allowTF32 = cms.bool(False),
          verbose = cms.untracked.bool(False)
        )

    return process


def customizeHLTforL1P2GTstep1_2024(process):
    """ This customizer
        - re-wires the L1 P2GT seeds of the Phase-2 HLT menu (HLT:75e33), written for the
          v0p0_2026 L1 menu (the default of the L1P2GT step), to the older step1_2024 L1 menu,
          to run with
          -s L1P2GT:step1_2024,HLT:75e33
        - it is NOT part of customizeHLTforCMSSW: it has to be requested explicitly via --customise
        All the v0p0_2026 seeds with a step1_2024 counterpart are mapped, including those not
        (yet) used by the HLT menu. A v0p0_2026 seed can map to several step1_2024 seeds (OR):
        - same / retuned: same objects and multiplicity, different thresholds
        - closest: nearest analogue with a different topology
        - pHTSum is pPuppiHT450, except for the HT + quad-jet paths (see below)
        - pDoubleTkMu4er2p0_SQ_OS_dR_Max1p6 is pDoubleTkMuon_4_4_OS_Dr1p2, except for the
          Upsilon paths (pDoubleTkMuon_4p5_4p5_OS_Er2_Mass7to18)
        Seeds and modules that only exist in step1_2024 are restored:
        - pIsoTkEleEGEle22_12 is added to the OR of the isolated double-electron L1 filter
        - the HT + quad-jet + 3b paths are seeded by pPuppiHT400_pQuadJet70_55_40_40, with the
          quad-jet leg (hltL1QuadJet70554040) added after the HT leg
        - the VBF paths with a dedicated v0p0_2026 seed (VBF + MET / muon / electron / tau) use
          the single step1_2024 VBF seed (pDoublePuppiJet160_35_mass620, jets only), and their
          muon legs are not matched to L1 tracker muons
        Seeds without a step1_2024 counterpart (e.g. pSingleTkMu_Barrel) are left untouched:
        the paths using them can only run on the v0p0_2026 menu.
    """

    seedMap = {
        # same
        'pSingleEGEle'                       : ['pSingleEGEle51'],
        # retuned
        'pDoubleEGEle'                       : ['pDoubleEGEle37_24'],
        'pDoubleTkPhoIso'                    : ['pDoubleIsoTkPho22_12'],
        'pDoubleJet_dEta_Max1p6'             : ['pDoublePuppiJet112_112'],
        'pDoubleIsoTau'                      : ['pDoublePuppiTau52_52'],
        'pDoubleTkEle'                       : ['pDoubleTkEle25_12'],
        'pDoubleTkEle_HTSum'                 : ['pDoubleTkElePuppiHT_8_8_390'],
        'pDoubleTkMu_HTSum'                  : ['pDoubleTkMuPuppiHT_3_3_300'],
        'pDoubleTkMu'                        : ['pDoubleTkMuon15_7'],
        'pDoubleTkMu_TkEle'                  : ['pDoubleTkMuonTkEle5_5_9'],
        'pDoubleTkMu0er1p4_SQ_OS_dR_Max1p4'  : ['pDoubleTkMuon_OS_Er1p5_Dr1p4'],
        'pHTSum'                             : ['pPuppiHT450'],
        'pMETSum'                            : ['pPuppiMET200'],
        'pTkEleIso_IsoTau'                   : ['pPuppiTauTkIsoEle45_22'],
        'pTkMu_IsoTau'                       : ['pPuppiTauTkMuon42_18'],
        'pSingleTkEleIso'                    : ['pSingleIsoTkEle28'],
        'pSingleTkIsoPhoton'                 : ['pSingleIsoTkPho36'],
        'pSingleJet'                         : ['pSinglePuppiJet230'],
        'pSingleTkEle'                       : ['pSingleTkEle36'],
        'pSingleTkMu'                        : ['pSingleTkMuon22'],
        'pTkEleIso_HTSum'                    : ['pTkEleIsoPuppiHT_26_190'],
        'pTkMu20_TkEle10'                    : ['pTkEleTkMuon10_20'],
        'pTkMu_Jet_METSum'                   : ['pTkMuPuppiJetPuppiMet_3_110_120'],
        'pTkMu_DoubleTkEle'                  : ['pTkMuonDoubleTkEle6_17_17'],
        'pTkMu6_HTSum240'                    : ['pTkMuonPuppiHT6_320'],
        'pTkMu7_TkEle20'                     : ['pTkMuonTkEle7_23', 'pTkMuonTkIsoEle7_20'],
        'pTripleTkMu'                        : ['pTripleTkMuon5_3_3'],
        # closest
        'pDoubleJet_Mass_Min1000'            : ['pDoublePuppiJet160_35_mass620'],
        'pDoubleTkMu_METSum_HTSum'           : ['pDoubleTkMuPuppiJetPuppiMet_3_3_60_130'],
        'pDoubleTkMu4er2p0_SQ_OS_dR_Max1p6'  : ['pDoubleTkMuon_4_4_OS_Dr1p2'],
        'pSingleDispMu_BMTF'                 : ['pSingleDispMu'],
        'pTripleTkMu_4_2p5_0_OS_Mass_Max12'  : ['pTripleTkMuon_5_3_0_DoubleTkMuon_5_3_OS_MassTo9',
                                                'pTripleTkMuon_5_3p5_2p5_OS_Mass5to17'],
        # VBF + X: jet-only VBF seed in step1_2024, no L1 object to match the X leg to
        'pDoubleJet_METSum'                  : [],
        'pDoubleJet_TkMu'                    : [],
        'pDoubleJet_TkEleIso'                : [],
        'pDoubleJet_IsoTau'                  : [],
        'pDoubleJet_IsoTau_Ext'              : [],
    }
    # modules for which a v0p0_2026 seed maps to a different step1_2024 seed
    moduleSeedMap = {
        'hltL1PuppiHT400'                         : {'pHTSum': ['pPuppiHT400_pQuadJet70_55_40_40']},
        'hltDoubleTkMuonUpsilonL1TkMuonFilter'    : {'pDoubleTkMu4er2p0_SQ_OS_dR_Max1p6': ['pDoubleTkMuon_4p5_4p5_OS_Er2_Mass7to18']},
        'hltL3fL1DoubleTkMuonUpsilonPreFiltered0' : {'pDoubleTkMu4er2p0_SQ_OS_dR_Max1p6': ['pDoubleTkMuon_4p5_4p5_OS_Er2_Mass7to18']},
    }

    def mapSeed(label, name):
        return moduleSeedMap.get(label, {}).get(name, seedMap.get(name, [name]))

    # VBF + X paths: replace the dedicated v0p0_2026 seeds with the single step1_2024 VBF seed
    vbfSeedLabel = 'hltL1SeedsForVBFDiPFPuppiJetFilter'
    vbfDedicatedSeedLabels = [vbfSeedLabel.replace('Filter', suffix + 'Filter') for suffix in ['MET', 'Mu', 'Ele', 'Tau']]
    vbfDedicatedSeeds = [getattr(process, label) for label in vbfDedicatedSeedLabels if hasattr(process, label)]
    if vbfDedicatedSeeds and not hasattr(process, vbfSeedLabel):
        setattr(process, vbfSeedLabel, cms.EDFilter('HLTP2GTSingleObjectFilter',
            saveTags = cms.bool(True),
            l1GTAlgoBlockTag = cms.InputTag('l1tGTAlgoBlockProducer'),
            minN = cms.uint32(2),
            l1GTAlgos = cms.VPSet(
                cms.PSet(
                    name = cms.string('pDoubleJet_Mass_Min1000'),
                    collection = cms.PSet(
                        objectType = cms.string('CL2JetsSC4'),
                        minPt = cms.double(0),
                        maxAbsEta = cms.double(9999.)
                    )
                )
            )
        ))
    for vbfDedicatedSeed in vbfDedicatedSeeds:
        label = vbfDedicatedSeed.label_()
        for seq in [*process.paths_().values(), *process.endpaths_().values(), *process.sequences_().values()]:
            seq.replace(vbfDedicatedSeed, getattr(process, vbfSeedLabel))
        # VBF jet categories filters: l1tJetRefs pointing to the dedicated seed
        for module in filters_by_type(process, 'HLTL1TMatchedPFJetsVBFFilter'):
            if module.l1tJetRefs.value() == label:
                module.l1tJetRefs = vbfSeedLabel
        delattr(process, label)

    # re-wire the seeds
    for module in process.filters_().values():
        label = module.label_()
        if hasattr(module, 'l1GTAlgos'):
            psets = []
            for pset in module.l1GTAlgos:
                for name in mapSeed(label, pset.name.value()):
                    psets.append(pset.clone(name = name))
            module.l1GTAlgos = cms.VPSet(psets)
        if hasattr(module, 'l1GTAlgoNames'):
            module.l1GTAlgoNames = [new for name in module.l1GTAlgoNames for new in mapSeed(label, name)]
        for par in ['l1GTAlgoName1', 'l1GTAlgoName2']:
            if hasattr(module, par):
                name = getattr(module, par).value()
                newNames = mapSeed(label, name)
                if len(newNames) != 1:
                    raise RuntimeError('customizeHLTforL1P2GTstep1_2024: %s.%s = %s cannot be mapped to a single step1_2024 seed'
                                       % (label, par, name))
                setattr(module, par, newNames[0])

    # step1_2024-only seed: add it back to the OR of the isolated double-electron L1 filter
    if hasattr(process, 'hltEGL1SeedsForDoubleEleIsolatedFilter'):
        doubleEleIso = process.hltEGL1SeedsForDoubleEleIsolatedFilter
        names = [pset.name.value() for pset in doubleEleIso.l1GTAlgos]
        if 'pIsoTkEleEGEle22_12' not in names and len(doubleEleIso.l1GTAlgos) > 0:
            isoTkEleEGEle = doubleEleIso.l1GTAlgos[0].clone(name = 'pIsoTkEleEGEle22_12')
            isoTkEleEGEle.collection1.objectType = 'CL2Electrons'
            isoTkEleEGEle.collection2.objectType = 'CL2Photons'
            doubleEleIso.l1GTAlgos.insert(0, isoTkEleEGEle)

    # HT + quad-jet seed: add the quad-jet leg after the HT leg (the path short-circuit provides the AND)
    if hasattr(process, 'hltL1PuppiHT400') and not hasattr(process, 'hltL1QuadJet70554040'):
        quadJet = cms.PSet(
            objectType = cms.string('CL2JetsSC4'),
            minPt      = cms.double(0.),
            maxAbsEta  = cms.double(99.),
        )
        noPairCuts = cms.PSet(
            minDR      = cms.double(0.),
            maxDR      = cms.double(1e9),
            minDEta    = cms.double(-1.),
            minDPhi    = cms.double(-1.),
            minInvMass = cms.double(0.),
            maxInvMass = cms.double(1e9),
        )
        process.hltL1QuadJet70554040 = cms.EDFilter('HLTP2GTQuadObjectFilter',
            saveTags         = cms.bool(True),
            l1GTAlgoBlockTag = process.hltL1PuppiHT400.l1GTAlgoBlockTag,
            l1GTAlgos = cms.VPSet(
                cms.PSet(
                    name = cms.string('pPuppiHT400_pQuadJet70_55_40_40'),
                    collection1 = quadJet.clone(),
                    collection2 = quadJet.clone(),
                    collection3 = quadJet.clone(),
                    collection4 = quadJet.clone(),
                    cuts12 = noPairCuts.clone(),
                    cuts13 = noPairCuts.clone(),
                    cuts14 = noPairCuts.clone(),
                    cuts23 = noPairCuts.clone(),
                    cuts24 = noPairCuts.clone(),
                    cuts34 = noPairCuts.clone(),
                ),
            ),
        )
        insert_modules_after(process, process.hltL1PuppiHT400, process.hltL1QuadJet70554040)

    # HLT b-tag validation (Phase-2): L1 seeds required (AND) to fill the per-path histograms
    btagSeedMap = {
        'pHTSum'                 : ['pPuppiHT400', 'pQuadJet70_55_40_40'],
        'pDoubleJet_dEta_Max1p6' : ['pDoublePuppiJet112_112'],
    }
    for module in modules_by_type(process, 'HLTBTagPerformanceAnalyzer'):
        if hasattr(module, 'L1Seeds'):
            for pset in module.L1Seeds:
                pset.seeds = [new for name in pset.seeds for new in btagSeedMap.get(name, [name])]

    return process


def customizeHLTfor52289(process):
    """The ClusterShapeHitFilter limits are read from SiPixelClusterShapeLimitsRcd instead of ASCII files"""
    for prod in esproducers_by_type(process, 'ClusterShapeHitFilterESProducer'):
        for par in ['PixelShapeFile', 'PixelShapeFileL1']:
            if hasattr(prod, par):
                delattr(prod, par)
    return process

def customizeHLTfor52685(process):
    """HLTMhtFilter is replaced by HLTHtMhtFilter, which does not require any HT parameter if htLabels is not set"""
    for old in list(filters_by_type(process, 'HLTMhtFilter')):
        replace_with(old, cms.EDFilter('HLTHtMhtFilter', **{name: getattr(old, name) for name in old.parameterNames_()}))
    return process

def customizeHLTfor52688(process):
    """HLTCaloTowerHtMhtProducer is replaced by HLTHtMhtProducer, which accepts any candidate collection as input"""
    for old in list(producers_by_type(process, 'HLTCaloTowerHtMhtProducer')):
        replace_with(old, cms.EDProducer('HLTHtMhtProducer',
            usePt = old.usePt,
            excludePFMuons = cms.bool(False),
            minNJetHt = cms.int32(0),
            minNJetMht = cms.int32(0),
            minPtJetHt = old.minPtTowerHt,
            minPtJetMht = old.minPtTowerMht,
            maxEtaJetHt = old.maxEtaTowerHt,
            maxEtaJetMht = old.maxEtaTowerMht,
            jetsLabel = old.towersLabel,
            pfCandidatesLabel = cms.InputTag('')
        ))
    return process

def customizeHLTfor52733(process):
    """This customizer removes the unused minMeff and meffSlope parameters of HLTHtMhtFilter"""
    for filt in filters_by_type(process, 'HLTHtMhtFilter'):
        for par in ['minMeff', 'meffSlope']:
            if hasattr(filt, par):
                delattr(filt, par)
    return process


def customizeHLTfor52511(process):
    """ This customizer
        - removes the fitNas4 parameter, which the CAHitNtupletAlpaka producers of every topology do not accept.
    """

    ca_producers = []
    for topology in ['Phase1', 'HIonPhase1', 'Phase2', 'Phase2OT', 'Phase2OTVectorHits']:
        ca_producers += ['CAHitNtupletAlpaka' + topology + '@alpaka',
                         'alpaka_serial_sync::CAHitNtupletAlpaka' + topology]

    for ca_producer in ca_producers:
        for prod in producers_by_type(process, ca_producer):
            if hasattr(prod, 'fitNas4'):
                delattr(prod, 'fitNas4')
    return process


# CMSSW version specific customizations
def customizeHLTforCMSSW(process, menuType="GRun"):

    process = customiseForOffline(process)
    # add call to action function in proper order: newest last!
    # process = customiseFor12718(process)

    # process = customizeHLTfor49436(process)
    process = customizeHLTfor51085(process)
    process = customizeHLTfor52006(process)
    process = customizeHLTfor52289(process)
    process = customizeHLTfor52685(process)
    process = customizeHLTfor52688(process)
    process = customizeHLTfor52733(process)
    process = customizeHLTfor52511(process)

    return process
