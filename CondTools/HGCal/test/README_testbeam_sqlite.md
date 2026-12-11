# HGCal test-beam reconstruction with SQLite calibration

Workflow **77.3** contains three cmsRun steps:

1. `HGCal_TestBeam_WriteSQLite` uses the existing `HGCalCalibrationDBWriter`
   to write the common test-beam `level0_calib_params_test.json` into five tags
   in `hgcal_testbeam_calibration.db` (run-number IOV, since 1).
2. `HGCal_TestBeam_SQLite` reuses workflow 77's test-beam reconstruction,
   replacing its calibration JSON ESProducer with `PoolDBESSource` and
   `HGCalCalibrationDBESProducer`. Mapping, input data, energy-loss factors,
   RecHit production and layer clustering come from the existing workflow.
3. `HARVEST_HGCal_TestBeam` harvests the reconstruction's `step2_inDQM.root`,
   using the same harvesting step as workflow 77.

All three jobs run in the same workflow directory. No central test tags or upload
are needed. The five tag names start with `HGCalTestBeam_v1_` and are test-only.
The original JSON workflow 77 and the calibration-source comparison test can
continue to be used independently.

## Run

From an initialized CMSSW area containing PR #219 and these changes:

```bash
scram b -j 8
scram b runtests_testHGCalTestBeamSQLite
```

For a direct run that retains configurations, logs, SQLite and reconstruction
output for inspection:

```bash
HGCAL_TESTBEAM_KEEP_OUTPUT=1 bash "${CMSSW_BASE}/src/CondTools/HGCal/test/testHGCalTestBeamSQLite.sh"
```

The script creates a fresh temporary directory on every invocation, so it can
be rerun without deleting previous results. Failed runs are always retained;
the script prints their directory and the ends of the step logs.

The registered test selects the CPU backend and runs workflow 77.3. It checks
the five SQLite tags, payload types, IOVs and stored serializer metadata, then
requires 10 reconstructed events and an HGCal SoA RecHit product in `step2.root`.
Its JSON report is written beside the workflow output. This is a reconstruction
execution test, not a second energy-equality comparison or a central DB test.

For manual RelVal execution in a dedicated working directory:

```bash
runTheMatrix.py -w standard -l 77.3 -j 1 -t 1 --nStreams 1 --command="--accelerators cpu"
python3 "${CMSSW_BASE}/src/CondTools/HGCal/test/checkHGCalTestBeamSQLite.py" 77.3_HGCal_TestBeam_SQLite
```

The raw input is the shared test-beam RelVal sample already used by workflow
77; the existing customization stages it through XRootD. The CMSSW data
packages and the normal geometry/GlobalTag resources are still required.
