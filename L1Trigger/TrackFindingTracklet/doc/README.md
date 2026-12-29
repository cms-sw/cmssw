# L1 TRACKING

To run the DTC emulation + L1 tracking & create a TTree & plots of L1 tracking performance: 

cmsRun L1TrackNtupleMaker_cfg.py

By setting variable L1TRKALGO inside this script, you can change which L1 tracking algo is used. 

  * **HYBRID** (used for MC production): Tracklet pattern reco simulation (which unlike FW allows multiple stubs per track per layer), followed by old floating point duplicate removal (DR) (which uses a "merge" approach) + floating point Kalman track (KF) fit (based on an old algo, sometimes referred to as OLDKF). The KF uses the stub positions of the TTStubs on the track.
  * **HYBRID_DISPLACED** (used for MC production): Similar, but uses displaced tracklet seeding + 5-param KF fit.

The firmware corresponds to a more recent DR + KF algo, known collectively as NEWKF. (Here the DR uses a "kill" approach). It is not the default for MC production as it has poor z0 resolution. It can be emulated with:

  * **HYBRID_NEWKF**: Tracklet bit-accurate emulation (allowing only one stub per track per layer), followed by NEWKF bit-accurate emulation DR + KF.
  * **HYBRID_NEWKF_DISPLACED**: Similar, but will use displaced tracklet seeding and 5-param KF fit. -- DOESN'T EXIST YET!!!

For tests, a simpler, floating point version of NEWKF exists. You can run this with:

  * **HYBRID_SIM**: Like HYBRID_NEWKF, but with floating point NEWKF DR + KF, where the KF uses the stub positions of the TTStubs on the track. (Although the DR & KF are logically the same as the emulation, they may do things in a different order, and no truncation is implemented).
  * **HYBRID_SIM_DISPLACED**: Similar, but with displaced tracklet seeding and 5-param KF fit. -- This is currently only available for the displaced tracking code that uses NEWKF.

To make plots of L1 tracking & Track Quality BDT performance from the TTree produced by the above step, use respectively the ROOT macros L1TrackNtuplePlot.C & L1TrackQualityPlot.C . Both can be run via makeHists.csh .

The Track Quality BDT algorithm can be trained as described [here](https://gitlab.cern.ch/cms-tracker-phase2-data-processing/BE_firmware/track-finder/l1-track-finding-track-quality/-/blob/master/README.md?ref_type=heads) . The resulting JSON files are in `TrackerTFP/data/`, filled from [this](https://github.com/cms-data/L1Trigger-TrackTrigger) repository, for the HYBRID* tracking; and in `TrackFindingTracklet/data`, filled from [this](https://github.com/cms-data/L1Trigger-TrackFindingTracklet) repository (L1Trigger-TrackFindingTracklet), for the HYBRID_NEWKF* tracking.

## PRODUCING TRACK QUALITY TRAINING DATASETS

For Track Quality BDT training datasets, it is strongly recommend to use HTCondor batch jobs. The supplied [submit file](test/L1TrackNtupleMaker.sub) queues one job per input file so that files can be processed in parallel.

Run `cmsenv` in your CMSSW checkout, then switch to the test directory.

```bash
cd "$CMSSW_BASE/src/L1Trigger/TrackFindingTracklet/test"
```

### Check one input file

Before submitting the full sample, process one event and check the `L1TrackNtuple/eventTree` TTree in `output.root`.

```bash
cmsRun L1TrackNtupleMaker_cfg.py inputFile="file:input.root" outputFile="output.root" maxEvents=1
```

Use `maxEvents=-1` to process the entire file. With no arguments, `cmsRun L1TrackNtupleMaker_cfg.py` processes up to 100 events from the default sample and writes `L1TrkNtuple.root`.

### Produce the training ntuples with HTCondor

List one input per line in `files.txt` using a CMS logical file name (`/store/...`), a `root://` URL or an absolute `file:/...` path. Workers need access to the same CMSSW checkout and output directory.

```bash
mkdir -p results
condor_submit inputList=files.txt outputDir=results L1TrackNtupleMaker.sub
```

Each job processes all events in one file and writes a uniquely named ROOT ntuple and logs to `results/`. To test one event per file, add `maxEvents=1` before `L1TrackNtupleMaker.sub`.

If you need to modify the cfg params of the algorithm, then TrackFindingTracklet/interface/Settings.h configures the pattern reco stage, (although some parameters there are overridden by l1tTTTracksFromTrackletEmulation_cfi.py). The old KF fit is configured by the constructor of TrackFindingTMTT/src/Settings.cc. The DTC and new KF fit are configured via TrackTrigger/python/ProducerSetup_cfi.py.

### Using the training ntuples to train the TQ BDT

Procedure described in https://gitlab.cern.ch/cms-tracker-phase2-data-processing/BE_firmware/track-finder/l1-track-finding-track-quality/-/blob/master/README.md .

## UNIT TESTS

test/L1TKRunTest.sh runs the L1 tracking algos **HYBRID**, **HYBRID_NEWKF**, **HYBRID_DISPLACED** and **HYBRID_SIM_DISPLACED** in parallel on fixed RelVal samples (ttbar+PU200 for the prompt algos, displacedSUSY+PU200 for the displaced ones), making the standard plots with makeHists.csh. It then calls test/L1TKComparisonTest.py, which compares six performance metrics per algo (combined efficiency, tracks/event, fake & duplicate rates, z0 resolution) with reference values. The number of events decides the comparison:

  * **10 events** (default, run on every PR): a loose check against a fixed 10-event reference stored in L1TKComparisonTest.py, to catch broken algos. Needs no input.
  * **750 events** (IB / heavy runs): two comparisons, both of which must pass:
      * against the results of the previous code (e.g. the IB, or a run before this PR), given with `-i <IB results dir>`. This is required: without `-i`, the algos still run and write their results, but the test fails, since there is nothing to compare against.
      * against a long-term baseline built into L1TKComparisonTest.py, which needs no input and catches slow drift over many PRs.

The tolerances (BUFFER in L1TKComparisonTest.py) are deliberately lenient, so that the references only need updating a few times per year.

To run it as registered in test/BuildFile.xml (a grid proxy is needed to read the input files):

    scram b runtests_L1TKRunTest

Or directly, with your own settings (build first with scram b; results are written to the current working directory, so run it from outside src/):

    $CMSSW_BASE/src/L1Trigger/TrackFindingTracklet/test/L1TKRunTest.sh -e 10 -j 1                       # light check
    $CMSSW_BASE/src/L1Trigger/TrackFindingTracklet/test/L1TKRunTest.sh -e 750 -j 1 -i <IB results dir>  # full check

`<IB results dir>` must contain `<ALGO>/results.out` for each algo, from a 750-event run of this test on the previous code.

Results are written to `<working dir>/<ALGO>/results.out`, with that algorithm's full cmsRun and makeHists output in `<working dir>/<ALGO>/unit_test_run.log`. Under scram, `<working dir>` is `$CMSSW_BASE/unit_tests/L1TKRunTest`, and the test's own summary is in `$CMSSW_BASE/logs/$SCRAM_ARCH/testing.log`. The comparison can also be run on its own:

    $CMSSW_BASE/src/L1Trigger/TrackFindingTracklet/test/L1TKComparisonTest.py -p <PR results dir> [-i <IB results dir>]

If a PR intentionally changes tracking performance by more than the tolerances allow (so the test fails), regenerate the reference values in L1TKComparisonTest.py: BASELINE_REFERENCE from a 750-event run (without `-i`; its results.out files are valid even though the test then reports a failure) and LIGHT_REFERENCE from a 10-event run (see the comments in the file).

## FOR EXPERTS

1) Debugging poor HYBRID_NEWKF* z0 resolution.

    a) If you are using HYBRID_NEWKF*, then L1TrackNtupleMaker_cfg.py currently sets cfg param TrackFindingTrackletSetup.DR.UseTTStubs = True. This option throws away the digitized stub residuals from the Tracklet stage, and recalculates them from the TTStub. This cheat improves the z0 resolution, as it bypasses digitization inaccuracies in Tracklet. Turning this on/off helps debug the z0 resolution issue.
    
    b) If you are using HYBRID_NEWKF*, then L1TrackNtupleMaker_cfg.py has commented out call to oldKFConfig(process). If enabled, this line means the OLDKF version of KF fit will be used instead of NEWKF one. (The DR used remains the NEWKF one independent of this option). Turning this on/off helps debug the z0 resolution issue.
   
2) To make plots to monitor data rates associated to truncation after each step in the tracklet pattern reco algo, set writeMonitorData_ = true in Settings.h . This creates txt files, which the ROOT macros in https://github.com/cms-L1TK/TrackPerf/tree/master/PatternReco can then use to study truncation of individual algo steps within tracklet chain.

3) LUTs needed by the FW can be printed with: (1) Python cfg param TrackerDTCSetup.Print.Constants(geometry info for DTC); (2) Settings.h cfg params writeMem_, writeTable_, writeConfig_ (test data, LUTs & cabling for Tracklet).

## FIRMWARE EMULATION

=== Run Instructions ===

    cmsRun L1Trigger/TrackFindingTracklet/test/HybridTracksNewKF_cfg.py Events=<n>

runs the clock and bit accurate emulation of the Hybrid chain. In the run script one may want to change the used event files or tracker geometry.

Apart from producing TTTrack collection as the f/w will, HybridTracksNewKF_cfg.py analyses the results. It provides a end-of-job summary, which reports data rates and tracking efficiencies at the end of each processing step. The definition of which Tracking Particles are taken into account for this efficiency measurements are described here: SimTracker/TrackTriggerAssociation/python/StubAssociator_cfi.py in the PSet StubAssociator_params.TrackingParticle. The "maximal possible tracking efficiency" reported for tracking steps part way through the chain is derived assuming zero efficiency loss in subsequent steps. This method allows to assess which processing steps cause most inefficiency. Beside this end job summary HybridTracksNewKF_cfg.py produces Hist.root which contains histograms with more details like efficiencies over certain tracking particle parameter.

=== Simulation ===

    cmsRun L1Trigger/TrackFindingTracklet/test/HybridTracksSim_cfg.py Events=<n>

runs tracklet track finding followed by Track Processing simulation. In the run script one may want to change the used event files or tracker geometry. One can also easily switch between prompt and extended tracking there. TTTracks produced by this contain covariance matrix elements.

=== Demonstration ===

    cmsRun L1Trigger/TrackFindingTracklet/test/demonstrator_cfg.py Events=<n>

runs the clock-and-bit-accurate emulation of the Hybrid chain, calls questasim to simulate the f/w and compares the results of both. A single bit error interrupts the run. This script is used to validate the clock and bit accurate emulation code. In L1Trigger/TrackFindingTracklet/python/Demonstrator_cfi.py one has to specify the input and output stage of the chain one wants to test, the location where the IPBB (https://ipbus.web.cern.ch/doc/user/html/firmware/ipbb-primer.html) project is located and the runtime of the f/w simulator. Additionally one needs to ensure that the system variable PATH contains the questasim executables.

=== Configuration ===

All configuration params to manipulate the algorithms one may want to play with can be found in L1Trigger/TrackTrigger/python/Setup_cfi.py which is also used by L1Trigger/TrackerDTC/, which emulates the DTC, (which is bit-accurate but not clock-accurate (since one would need to interfere events which is not possible with EDProducer)).

=== Code structure ===

There are 6 Hybrid algorithm steps: Tracklet (L1FPGATrackProducer), TM (Track Multiplexer), DR (Duplicate Removal), KF (Kalman Filter), TQ (Track Quality), TFP (Track Finding Processor). We call the last 5 the Track Processing chain. Each step of this chain comes with one EDProducer, one EDAnalyzer and one class which contains the actual emulation of this step for one nonant (1/9 phi slice of outer tracker). Their EDProducts combine the connection to MCTruth (and does not contain MCTruth) via edm::Refs of either TTStubs or TTTracks with the actual bits used in h/w via std::bitset<64> using a std::pair of those objects.
The track-finding firmware is described in a highly parallel fashion. On the one hand, one has multiple worker nodes for each step and on the other hand is the process pipelined in a way to receive potentially one product per clock tick. This parallelism is reflected by a two dimensional vector of the earlier mentioned pairs. The inner vector describes the output (also called Frame) of one working node per clock tick. If the f/w produces no valid product in a given clock tick, then the bitset will be all '0' and the edm:ref will be null. Valid products do not necessarily form a contiguous block of valid products. The outer vector will have one entry per worker node (also called channel) where all nodes for the whole tracker are counted. Finally ProducerTFP takes the h/w-like structured output from the TQ and produces one collection of TTTracks.

There are 4 additional classes in L1Trigger/TrackFindingTracklet of interest. DataFormats describes Stubs and Tracks for each process step and automates the conversion from floating points to bits as used in h/w and vice versa. Demonstrator allows one to compare s/w with f/w. KalmanFilterFormats describes the used precisions in the Kalman Filter. State is a helper class to simplify the KalmanFilter code. LayerEncoding in L1Trigger/TrackerTFP allows one to transform the layer encoding used before the Track Processing chain the encoding used in the chain.

In order to simplify the conversion of floating point values into arbitrary long (within 64 bit) binary or twos-complement number, the class DataFormats/L1TrackTrigger/interface/TTBV.h has been created.

In order to simplify the tracking efficiency measurement the class StubAssociator in SimTracker/TrackTriggerAssociation/ has been created.

=== Details to commonly used Classes ===

Frame           is a typedef for std::bitset<64> representing the h/w words which level-1 track finder or level-1 trigger boards will receive and transmit per optical link and internal clock tick.

TTBV            Class representing a BitVector used by TrackTrigger emulators. Based on Frame. The class is mainly used to convert h/w-like structured bits into integers and vice versa. A typical constructors receive an integer values, a bit width (number of bits used to represent this value, an error will be thrown when not enough bits are provided.) and a boolean to distinguish between binary and two's complement representation. Multiple operators are provided, e.g bit wise or, or concatenation with another TTBV.

FrameStub       is a typedef for std::pair<TTStubRef, Frame>. This object is used to represent a Stub in TrackTrigger emulators. On the one hand side it connects to the original TTStub and on the other hand it has the bit string used in h/w to represent this stub.

FrameTrack      same as FrameStub but for Tracks

StreamStub      h/w-like structured collection of stubs. Clock ticks where no Stub can be provided are represented by default constructed FrameStubs (edm:Ref recognising being a null ref and bit set being zero'd). This enables to store stubs bit and clock accurately.

StreamTrack     same as StreamStub but for Tracks

DataFormat      Base class to represent formats of a specific variable at a specific processing step. A format is given by a bit width, a boolean to distinguish between signed and unsigned cover as well as a conversion factor to transform between floating point and biased integer representation. These formats are used to transform h/w words (TTBVs) into variables (supporting conversion to int, double, bool or TTBV).

DataFormats     ESProduct which provides access to all DataFormats used by Track Trigger emulators

Setup           ESProduct providing run time constants configuring Track Trigger emulators
