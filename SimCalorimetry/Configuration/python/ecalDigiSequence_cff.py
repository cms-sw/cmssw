import FWCore.ParameterSet.Config as cms

# unsuppressed digis simulation - fast preshower
from SimCalorimetry.EcalSimProducers.ecaldigi_cfi import *
# ECAL Trigger Primitives (needed by SRP)
from SimCalorimetry.EcalTrigPrimProducers.ecalTriggerPrimitiveDigis_cff import *
# Selective Readout Processor producer
from SimCalorimetry.EcalSelectiveReadoutProducers.ecalDigis_cfi import *
# Preshower Zero suppression producer
from SimCalorimetry.EcalZeroSuppressionProducers.ecalPreshowerDigis_cfi import *
# simEcalUnsuppressedDigis is now done inside mixing module
ecalDigiTask = cms.Task(simEcalTriggerPrimitiveDigis, simEcalDigis, simEcalPreshowerDigis)
ecalDigiSequence = cms.Sequence(ecalDigiTask)


# This is extra, since the configuration skips it anyway.  Belts and suspenders.
from Configuration.ProcessModifiers.premix_stage1_cff import premix_stage1
premix_stage1.toReplaceWith(ecalDigiTask, ecalDigiTask.copyAndExclude([simEcalPreshowerDigis]))

from SimCalorimetry.EcalEBTrigPrimProducers.ecalEBTriggerPrimitiveDigis_cff import *
_phase2_ecalDigiTask = ecalDigiTask.copy()
_phase2_ecalDigiTask.add(simEcalEBTriggerPrimitiveDigis)

from Configuration.Eras.Modifier_phase2_common_cff import phase2_common
phase2_common.toReplaceWith(ecalDigiTask,_phase2_ecalDigiTask)

from Configuration.StandardSequences.Accelerators_cff import *

# ECAL Lite-DTU portable pedestals producer ES module
from SimCalorimetry.EcalZeroSuppressionProducers.ecalBCPZeroSuppressionThresholdsESProducer_cfi import ecalBCPZeroSuppressionThresholdsESProducer as _ecalBCPZeroSuppressionThresholdsESProducer
ecalZSThresholdsESProducerPortable = _ecalBCPZeroSuppressionThresholdsESProducer.clone(
    zsThreshold=0,
    addPedestals = False
)
# Always enclose in a Task to prevent the construction of the
# ESProducer in the default configuration
ecalZSThresholdsPortable = cms.Task(ecalZSThresholdsESProducerPortable)

# ECAL Phase 2 digis producer running on the accelerator
from RecoLocalCalo.EcalRecProducers.ecalPhase2DigiToPortableProducer_cfi import ecalPhase2DigiToPortableProducer as _ecalPhase2DigiToPortableProducer
simEcalUnsuppressedDigisSoA = _ecalPhase2DigiToPortableProducer.clone(BarrelDigis = "simEcalUnsuppressedDigis")

# ECAL Phase 2 TP digis producer running on the accelerator
from SimCalorimetry.EcalZeroSuppressionProducers.ecalPhase2TrigPrimToPortableProducer_cfi import ecalPhase2TrigPrimToPortableProducer as _ecalPhase2TrigPrimToPortableProducer
simEcalTPDigisSoA = _ecalPhase2TrigPrimToPortableProducer.clone()

# ECAL Phase 2 ZS module
from SimCalorimetry.EcalZeroSuppressionProducers.ecalPhase2ZeroSuppressionProducer_cfi import ecalPhase2ZeroSuppressionProducer as _ecalPhase2ZeroSuppressionProducer
simEcalDigisSoA = _ecalPhase2ZeroSuppressionProducer.clone(
    digis = 'simEcalUnsuppressedDigisSoA:ebDigis',
    tpDigis = 'simEcalTPDigisSoA',
    useTPs = True
)

# ECAL Phase 2 SoA digis to digis conversion module
from EventFilter.EcalRawToDigi.ecalDigisPhase2FromPortableProducer_cfi import ecalDigisPhase2FromPortableProducer as _ecalDigisPhase2FromPortableProducer
_simEcalDigisPh2 = _ecalDigisPhase2FromPortableProducer.clone(
    digisIn = 'simEcalDigisSoA:ebDigis'
)
simEcalDigisSuppressed = _ecalDigisPhase2FromPortableProducer.clone(
    digisIn = 'simEcalDigisSoA:suppressedEbDigis',
    digisOutLabel = 'suppressedEbDigis'
)

ecalPhase2ZeroSuppressionTask = cms.Task(
    # conditions
    ecalZSThresholdsPortable,
    # convert Phase 2 digis to Portable Collection
    simEcalUnsuppressedDigisSoA,
    # convert Phase 2 TP digis to Portable Collection
    simEcalTPDigisSoA,
    # run the zero suppression
    simEcalDigisSoA,
    # Convert the zero suppressed SoA digis to Phase 2 digis
    simEcalDigis,
    simEcalDigisSuppressed
)

from Configuration.Eras.Modifier_phase2_ecal_devel_cff import phase2_ecal_devel
_phase2_ecalDigiTask_devel = cms.Task(ecalPhase2ZeroSuppressionTask)
phase2_ecal_devel.toReplaceWith(ecalDigiTask, _phase2_ecalDigiTask_devel)
phase2_ecal_devel.toReplaceWith(simEcalDigis, _simEcalDigisPh2)

# Get the digis from the mixing module for premixing
from Configuration.ProcessModifiers.premix_stage2_cff import premix_stage2
(phase2_ecal_devel & premix_stage2).toModify(simEcalUnsuppressedDigisSoA, BarrelDigis = 'mixData')

from Configuration.Eras.Modifier_phase2_ecalTP_devel_cff import phase2_ecalTP_devel
from SimCalorimetry.EcalEBTrigPrimProducers.ecalEBTriggerPrimitivePhase2Digis_cfi import *
_phase2_ecalDigiTask_devel2 =  cms.Task(simEcalEBTriggerPrimitivePhase2Digis)
(phase2_ecalTP_devel & ~phase2_ecal_devel).toReplaceWith(ecalDigiTask, _phase2_ecalDigiTask_devel2)
(phase2_ecalTP_devel & phase2_ecal_devel).toModify(ecalDigiTask, _phase2_ecalDigiTask_devel.add(simEcalEBTriggerPrimitivePhase2Digis))

#phase 2 ecal
def _modifyEcalForPh2( process ):
    process.load("SimCalorimetry.EcalSimProducers.esEcalLiteDTUPedestalsProducer_cfi")
    process.load("SimCalorimetry.EcalSimProducers.esCATIAGainProducer_cfi")
modifyDigi_Phase2EcalPed = phase2_ecal_devel.makeProcessModifier(_modifyEcalForPh2)


def _modifyEcalTPForPh2( process ):
    process.load("SimCalorimetry.EcalEBTrigPrimProducers.ecalEBTriggerPrimitivePhase2ESProducer_cfi")
    process.load("SimCalorimetry.EcalEBTrigPrimProducers.ecalEBTrigPrimPhase2SpikeTaggerESProducer_cfi")
modifyDigi_Phase2EcalTP = phase2_ecalTP_devel.makeProcessModifier(_modifyEcalTPForPh2)
