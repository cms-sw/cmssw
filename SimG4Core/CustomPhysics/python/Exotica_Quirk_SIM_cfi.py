import FWCore.ParameterSet.Config as cms

# Quirk simulation (port of the Athena Simulation/G4Extensions/Quirks).
# A quirk pair Q Qbar is bound by an infracolor string of tension
# F = Lambda^2 / (hbar c); 1 keV gives 5.07e3 MeV/mm.

def customiseQuirk(process, mass, lambdaEV, pdgId=17, charge=-1., debugStep=0., verbose=0,
                   dumpEvery=0, dumpFile="quirkSteps", keepStopped=False, annihilation=False, nIC=2,
                   pairProduction=False, maxTrackTime=0., maxMerge=0.):
    """mass in GeV, lambdaEV in eV, charge of the positive PDG code in e,
    debugStep in mm (0 = no debug watcher),
    dumpEvery: write every N-th quirk step to dumpFile_<thread>.txt,
    keepStopped: a quirk stopped by energy loss stays alive until the pair has stopped
      (g4SimHits.Physics.QuirkStopEnergy, QuirkStopMomentum), then the pair is killed,
    annihilation: a stopped pair annihilates (Evans & Luty, arXiv:1811.08903); implies keepStopped,
    nIC: N of the SU(N) infracolor group (annihilation rate into infracolor glueballs),
    pairProduction: e+e- pair production by the quirks (G4hPairProduction),
    maxTrackTime in ns: time limit of all tracks in SteppingAction and StackingAction, and of the
      calorimeter hits kept by CaloSD (TmaxHit, TmaxHits); 0: unchanged, a limit is never lowered.
      Pairs stop after 0.2-3 us, beyond the default limits (500-2000 ns), so with annihilation
      it is raised to 100 us unless given,
    maxMerge in mm: g4SimHits.Physics.QuirkMaxMerge, consecutive string vectors are merged while
      their combined length is below it; 0: unchanged (1e-6 mm), except with keepStopped or
      annihilation, where it is set to 1e-3 mm (a draining pair otherwise grows 1e5 string vectors and
      takes hours of CPU)."""
    if not hasattr(process, 'g4SimHits'):
        return process
    g4 = process.g4SimHits
    g4.Physics.QuirkMass = cms.double(mass)
    g4.Physics.QuirkLambda = cms.double(lambdaEV)
    g4.Physics.QuirkPDGID = cms.int32(pdgId)
    g4.Physics.QuirkCharge = cms.double(charge)
    g4.Physics.QuirkVerbose = cms.untracked.int32(verbose)
    g4.Physics.QuirkKeepStopped = cms.bool(keepStopped or annihilation)
    g4.Physics.QuirkAnnihilation = cms.bool(annihilation)
    g4.Physics.QuirkAnnihilationNIC = cms.int32(nIC)
    g4.Physics.QuirkPairProduction = cms.bool(pairProduction)
    if (keepStopped or annihilation) and maxMerge <= 0.:
        maxMerge = 1.e-3
    if maxMerge > 0.:
        g4.Physics.QuirkMaxMerge = cms.double(maxMerge)
    if annihilation and maxTrackTime <= 0.:
        maxTrackTime = 100000.
    if maxTrackTime > 0.:
        g4.SteppingAction.MaxTrackTime = cms.double(maxTrackTime)
        g4.SteppingAction.MaxTrackTimeForward = cms.double(max(maxTrackTime, g4.SteppingAction.MaxTrackTimeForward.value()))
        g4.SteppingAction.MaxTrackTimes = cms.vdouble([max(t, maxTrackTime) for t in g4.SteppingAction.MaxTrackTimes])
        g4.StackingAction.MaxTrackTime = cms.double(maxTrackTime)
        g4.StackingAction.MaxTrackTimeForward = cms.double(max(maxTrackTime, g4.StackingAction.MaxTrackTimeForward.value()))
        g4.StackingAction.MaxTrackTimes = cms.vdouble([max(t, maxTrackTime) for t in g4.StackingAction.MaxTrackTimes])
        # calorimeter SDs drop hits later than TmaxHit(s) (500-2000 ns) at the end of the event
        g4.CaloSD.TmaxHit = cms.double(max(maxTrackTime, g4.CaloSD.TmaxHit.value()))
        g4.CaloSD.TmaxHits = cms.vdouble([max(t, maxTrackTime) for t in g4.CaloSD.TmaxHits])
    # suspend/resume of the two quirks needs the Geant4 event manager
    g4.UseG4EventManager = True
    g4.QuirkTracking = True
    g4.StackingAction.QuirkTracking = True
    g4.TrackingAction.QuirkTracking = True
    # quirks take 1e5 to 1e7 steps and can be slow in the beam-pipe vacuum
    g4.SteppingAction.MaxNumberOfStepsOther = 2000000000
    g4.SteppingAction.CriticalEnergyForVacuum = 0.
    if debugStep > 0 or verbose > 0 or dumpEvery > 0:
        g4.Watchers.append(cms.PSet(
            type = cms.string('QuirkDebugWatcher'),
            QuirkDebugWatcher = cms.PSet(
                DebugStep = cms.untracked.double(debugStep),
                Verbose = cms.untracked.int32(verbose),
                DumpEvery = cms.untracked.int32(dumpEvery),
                DumpFile = cms.untracked.string(dumpFile)
            )
        ))
    return process

def customise(process):
    """parameters from the generator fragment: quirkMass (GeV), quirkLambda (eV), optional quirkPDGID;
    for a SIM-only step use customiseQuirk in --customise_commands instead"""
    if not hasattr(process, 'generator') or not hasattr(process.generator, 'quirkMass'):
        raise RuntimeError("Exotica_Quirk_SIM_cfi.customise needs generator.quirkMass/quirkLambda; "
                           "without the generator call customiseQuirk(process, mass, lambdaEV)")
    gen = process.generator
    pdgId = gen.quirkPDGID.value() if hasattr(gen, 'quirkPDGID') else 17
    return customiseQuirk(process, gen.quirkMass.value(), gen.quirkLambda.value(), pdgId=pdgId)
