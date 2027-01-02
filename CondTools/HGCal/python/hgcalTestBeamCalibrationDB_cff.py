"""SQLite-writing and DB-reading steps for the HGCal test-beam RelVal."""

import FWCore.ParameterSet.Config as cms
from CondCore.CondDB.CondDB_cfi import CondDB
import os
from pathlib import Path


_connection = "sqlite_file:hgcal_testbeam_calibration.db"
_tag_prefix = "HGCalTestBeam_v1"
_conditions = ("ADCPedestals", "Noise", "CommonModePedestals", "CommonModeSlope", "CalibrationValidity")


def _calibrationJsonPath():
    # The writer accepts a filesystem path; the input is installed by cms-data.
    relative = "RecoLocalCalo/HGCalRecProducers/data/testbeam/level0_calib_params_test.json"
    for root in os.environ.get("CMSSW_SEARCH_PATH", "").split(os.pathsep):
        candidate = Path(root) / relative
        if candidate.is_file():
            return str(candidate.resolve())
    raise FileNotFoundError(f"Cannot find {relative} in CMSSW_SEARCH_PATH")


def writeSQLiteForSep2024TB(process):
    """Step 1: use the existing writer on the reference test-beam JSON."""
    process.source = cms.Source("EmptySource", firstRun=cms.untracked.uint32(1))
    process.maxEvents = cms.untracked.PSet(input=cms.untracked.int32(1))
    process.PoolDBOutputService = cms.Service(
        "PoolDBOutputService",
        CondDB.clone(connect=cms.string(_connection)),
        timetype=cms.untracked.string("runnumber"),
        toPut=cms.VPSet(*[
            cms.PSet(record=cms.string(f"HGCal{name}Rcd"), tag=cms.string(f"{_tag_prefix}_{name}"))
            for name in _conditions
        ]),
        loadBlobStreamer=cms.untracked.bool(False),
    )
    process.hgcalCalibrationDBWriter = cms.EDAnalyzer(
        "HGCalCalibrationDBWriter",
        jsonFile=cms.string(_calibrationJsonPath()),
    )
    process.writeCalibration = cms.Path(process.hgcalCalibrationDBWriter)
    process.schedule = cms.Schedule(process.writeCalibration)
    return process


def runRecoForSep2024TBWithSQLite(process):
    """Step 2: reuse HGCal_TestBeam reconstruction with the five SQLite payloads."""
    from RecoLocalCalo.Configuration.hgcalTestBeamLocalReco_cff import runRecoForSep2024TB

    process = runRecoForSep2024TB(process)
    # Reconstruction is step 2; the following harvesting step reads this file.
    process.DQMoutput.fileName = cms.untracked.string("step2_inDQM.root")
    # This DAQ reconstruction consumes only the readout mapping.
    for name in (
        "hgCalMappingTriggerESProducer",
        "hgCalMappingModuleTriggerESProducer",
        "hgCalDenseIndexTriggerInfoESProducer",
    ):
        if hasattr(process, name):
            delattr(process, name)

    json_calibration = process.hgcalCalibParamESProducer
    process.hgcalCalibrationDB = cms.ESSource(
        "PoolDBESSource",
        CondDB.clone(connect=cms.string(_connection)),
        toGet=cms.VPSet(*[
            cms.PSet(record=cms.string(f"HGCal{name}Rcd"), tag=cms.string(f"{_tag_prefix}_{name}"))
            for name in _conditions
        ]),
    )
    # Keep the existing mapping, energy-loss factors and RecHit consumers.
    process.hgcalCalibParamESProducer = cms.ESProducer(
        "hgcalrechit::HGCalCalibrationDBESProducer@alpaka",
        payloadSource=cms.ESInputTag("hgcalCalibrationDB", ""),
        filenameEnergyLoss=json_calibration.filenameEnergyLoss,
        indexSource=json_calibration.indexSource,
        mapSource=json_calibration.mapSource,
    )
    return process
