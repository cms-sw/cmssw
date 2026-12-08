"""
This config fragment contains a customiser function which modifies the process.
In this modification the beamspot and the vertex is adjusted to the measured one.
It is used in the combined simulation step (process name SIMembedding), which runs generation, detector simulation,
trigger simulation and reconstruction in one go. The LHE step must be carried out beforehand.
See TauAnalysis/MCEmbeddingTools/python/Simulation_GEN_cfi.py for the full cmsDriver command.
"""
import FWCore.ParameterSet.Config as cms


def embeddingHLTCustomiser(process):
    """
    Function to modify the HLT configuration for embedding.
    """
    # Replace the online beam spot producer with the embedding version
    process.hltOnlineBeamSpot = cms.EDProducer('EmbeddingBeamSpotOnlineProducer', src = cms.InputTag('offlineBeamSpot'))
    # Replace HLT vertexing with vertex taken from LHE step
    process.hltPixelVertices = cms.EDProducer('EmbeddingHltPixelVerticesProducer')
    process.hltFirstStepPrimaryVerticesUnsorted = cms.EDProducer('EmbeddingHltPixelVerticesProducer')
    
    # Disable the original detector state filters in the HLT step.
    # This is done by replacing them with one that always passes (100% efficiency).
    # Those original filters have a efficiency of 0% for embedding samples, due to the fact 
    # that the simulation of the tau decay happens in an empty detector.
    # For more info see https://github.com/cms-sw/cmssw/pull/47299#discussion_r1949023230
    process.hltPixelTrackerHVOn = cms.EDFilter("HLTBool", result = cms.bool(True))
    process.hltStripTrackerHVOn = cms.EDFilter("HLTBool", result = cms.bool(True))

    # In the combined simulation step the HLT runs in the same process as the generator.
    # cmsDriver puts the generator filter in front of all cms.Paths, but the EndPaths of the HLT menu (e.g. HLTAnalyzerEndpath)
    # are not filtered, as filter decisions are ignored in EndPaths. Their modules (e.g. hltGtStage2Digis) would request
    # the raw data of events rejected by the generator filter, which triggers the detector simulation of events without
    # a HepMCProduct and fails.
    # Therefore all modules of those EndPaths, except the HLTrigReport modules (which only read the TriggerResults and
    # have to stay on an EndPath), are moved to a new Path "embeddingGenFiltered<EndPath name>", which starts with the generator filter.
    # The name of this Path must not start with "HLT", "L1" or "Flag", as otherwise it would be stored as a trigger bit in the NanoAOD.
    # The EndPaths added by cmsDriver itself (*_step, e.g. genFilterSummary or the output module) are left untouched.
    # Only needed if the generator runs in the same process, i.e. in the combined simulation step.
    # If the HLT runs in a separate step, there is no generator module and nothing is changed.
    if hasattr(process, "generator"):
        from FWCore.ParameterSet.SequenceTypes import ModuleNodeVisitor

        # Loop over the EndPaths of the HLT menu. The EndPaths created by cmsDriver end with "_step" and are skipped.
        for name in [n for n in process.endpaths_() if not n.endswith("_step")]:
            endpath = getattr(process, name)

            # Collect all modules of the EndPath in their order on the EndPath.
            modules = []
            endpath.visit(ModuleNodeVisitor(modules))
            # The HLTrigReport modules read the TriggerResults of this process. They have to stay on an EndPath,
            # because the TriggerResults are only complete after all Paths have run (on a Path they would cause a deadlock).
            report_modules = [m for m in modules if m.type_() == "HLTrigReport"]
            # All other modules (e.g. hltGtStage2Digis, the prescaler and hltL1TGlobalSummary) are moved to the new Path.
            # The generator is excluded, in case it was already added to the EndPath.
            other_modules = [m for m in modules if m.type_() != "HLTrigReport" and m.label_() != "generator"]
            # Nothing to move, e.g. an EndPath which only contains report modules.
            if not other_modules:
                continue

            # Create the new Path: the generator filter first, followed by the moved modules in their original order.
            # If the generator filter rejects an event, the following modules of the Path are not run for this event.
            path = cms.Path(process.generator)
            for module in other_modules:
                path += module
            # Keep the Tasks associated with the EndPath, so that their (unscheduled) modules are still available.
            for task in endpath._tasks:
                path.associate(task)
            # New EndPath, which only contains the report modules.
            new_endpath = cms.EndPath()
            for module in report_modules:
                new_endpath += module

            # Add the new Path to the process, e.g. "embeddingGenFilteredHLTAnalyzerEndpath".
            path_name = "embeddingGenFiltered" + name
            setattr(process, path_name, path)
            # Add the new Path to the schedule at the position of the original EndPath (the EndPath moves one place back).
            if process.schedule is not None and endpath in process.schedule:
                index = process.schedule.index(endpath)
                process.schedule.insert(index, path)
            if report_modules:
                # Replace the original EndPath by the EndPath with only the report modules (keeping its name),
                # both in the process and in the schedule, where it is now right after the new Path.
                setattr(process, name, new_endpath)
                if process.schedule is not None:
                    process.schedule[process.schedule.index(path) + 1] = new_endpath
            else:
                # No report modules: the original EndPath is empty now, so remove it from the schedule and the process.
                if process.schedule is not None and endpath in process.schedule:
                    process.schedule.remove(endpath)
                delattr(process, name)

    return process