import FWCore.ParameterSet.Config as cms

#LHE content
GeneratorInterfaceLHE = cms.PSet(
    outputCommands = cms.untracked.vstring(
        'keep LHERunInfoProduct_*_*_*',
        'keep LHEEventProduct_*_*_*',
        'keep *_externalLHEProducer_LHEScriptOutput_*'
    )
)

#RAW content 
GeneratorInterfaceRAW = cms.PSet(
    outputCommands = cms.untracked.vstring(
        'keep LHERunInfoProduct_*_*_*',
        'keep LHEEventProduct_*_*_*',
        'keep GenRunInfoProduct_generator_*_*',
        'keep GenLumiInfoHeader_generator_*_*',
        'keep GenLumiInfoProduct_generator_*_*',
        'keep GenEventInfoProduct_generator_*_*',
        'keep GenEventInfoProduct_genWeights_*_*',
        'keep edmHepMCProduct_generatorSmeared_*_*',
        'keep edmHepMCProduct_LHCTransport_*_*',
        'keep GenWeightProduct_lheWeights_*_*',
        'keep GenWeightProduct_genWeights_*_*',
        'keep GenWeightInfoProduct_lheWeights_*_*',
        'keep GenWeightInfoProduct_genWeights_*_*',
        'keep GenFilterInfo_*_*_*',
        'keep *_genParticles_*_*'
    )
)

#RECO content
GeneratorInterfaceRECO = cms.PSet(
    outputCommands = cms.untracked.vstring(
        'keep LHERunInfoProduct_*_*_*',
        'keep LHEEventProduct_*_*_*',
        'keep GenRunInfoProduct_generator_*_*',
        'keep GenLumiInfoHeader_generator_*_*',
        'keep GenLumiInfoProduct_generator_*_*',
        'keep GenEventInfoProduct_generator_*_*',
        'keep GenEventInfoProduct_genWeights_*_*',
        'keep edmHepMCProduct_generatorSmeared_*_*',
        'keep edmHepMCProduct_LHCTransport_*_*',
        'keep GenWeightProduct_lheWeights_*_*',
        'keep GenWeightProduct_genWeights_*_*',
        'keep GenWeightInfoProduct_lheWeights_*_*',
        'keep GenWeightInfoProduct_genWeights_*_*',
        'keep GenFilterInfo_*_*_*',
        'keep *_genParticles_*_*'
    )
)

#AOD content
GeneratorInterfaceAOD = cms.PSet(
    outputCommands = cms.untracked.vstring(
        'keep LHERunInfoProduct_*_*_*',
        'keep LHEEventProduct_*_*_*',
        'keep GenRunInfoProduct_generator_*_*',
        'keep GenLumiInfoHeader_generator_*_*',
        'keep GenLumiInfoProduct_generator_*_*',
        'keep GenEventInfoProduct_generator_*_*',
        'keep GenEventInfoProduct_genWeights_*_*',
        'keep GenWeightProduct_lheWeights_*_*',
        'keep GenWeightProduct_genWeights_*_*',
        'keep GenWeightInfoProduct_lheWeights_*_*',
        'keep GenWeightInfoProduct_genWeights_*_*',
        'keep GenFilterInfo_*_*_*',
        'keep *_genParticles_*_*'
    )
)


# Drop full records from GEN output only when the configured producers write slim replacements.
# An LHE output stream keeps the full LHE record for subsequent hadronization.
def replaceGenEventInfoInOutput(process):
    commands = []
    if hasattr(process.genWeights, "produceSlimmedGenEventInfo") and process.genWeights.produceSlimmedGenEventInfo.value():
        commands.append('drop GenEventInfoProduct_generator_*_*')
    if hasattr(process.lheWeights, "produceLHEEventCopy") and process.lheWeights.produceLHEEventCopy.value():
        commands.extend((
            'drop LHEEventProduct_externalLHEProducer_*_*',
            'drop LHEEventProduct_source_*_*',
        ))

    for output in process.outputModules_().values():
        if output.type_() not in ("PoolOutputModule", "TimeoutPoolOutputModule", "RNTupleTempOutputModule"):
            continue
        if hasattr(output, "dataset") and hasattr(output.dataset, "dataTier") and output.dataset.dataTier.value() == "LHE":
            output.outputCommands.append('drop LHEEventProduct_lheWeights_*_*')
            continue
        output.outputCommands.extend(commands)
    return process
