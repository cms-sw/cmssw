import FWCore.ParameterSet.Config as cms
import argparse
import sys

parser = argparse.ArgumentParser(prog=sys.argv[0], description="RandomNumberGeneratorService with seedingMode event")
parser.add_argument("--streams", type=int, default=1, help="number of streams and threads")
parser.add_argument("--firstRun", type=int, default=1, help="run number")
parser.add_argument("--firstLumi", type=int, default=1, help="first luminosity block")
parser.add_argument("--events", type=int, default=12, help="number of events")
parser.add_argument("--seedOffset", type=int, default=0, help="value added to every initialSeed")
parser.add_argument("--eventSeedOffset", type=int, default=0, help="eventSeedOffset of the RandomNumberGeneratorService")
parser.add_argument("--input", default="", help="replay the engine states of this file")
parser.add_argument("--output", default="", help="write the engine states to this file")
parser.add_argument("--addedModule", action="store_true", help="add a module with the seeds of mixMax and no stored state")
args = parser.parse_args()

process = cms.Process("EVENTSEEDED" if not args.input else "REPLAY")

process.options.numberOfThreads = args.streams
process.options.numberOfStreams = args.streams
# Two lumis at the same time, so that two lumi engines are in use together.
process.options.numberOfConcurrentLuminosityBlocks = 2

# 12 events, 3 per lumi: 4 lumis. The event numbers continue over the lumis, so a job
# that starts at a later lumi gives the same EventIDs as the full job.
eventsPerLumi = 3
if args.input:
    process.source = cms.Source("PoolSource", fileNames=cms.untracked.vstring("file:" + args.input))
else:
    process.source = cms.Source("EmptySource",
                                firstRun=cms.untracked.uint32(args.firstRun),
                                firstLuminosityBlock=cms.untracked.uint32(args.firstLumi),
                                firstEvent=cms.untracked.uint32((args.firstLumi - 1) * eventsPerLumi + 1),
                                numberEventsInLuminosityBlock=cms.untracked.uint32(eventsPerLumi))
    process.maxEvents.input = args.events

# One module for each engine type.
process.RandomNumberGeneratorService = cms.Service("RandomNumberGeneratorService",
    seedingMode=cms.untracked.string("event"),
    eventSeedOffset=cms.untracked.uint32(args.eventSeedOffset),
    enableChecking=cms.untracked.bool(True),
    mixMax=cms.PSet(initialSeed=cms.untracked.uint32(1234567 + args.seedOffset),
                    engineName=cms.untracked.string("MixMaxRng")),
    hepJames=cms.PSet(initialSeed=cms.untracked.uint32(2345678 + args.seedOffset),
                      engineName=cms.untracked.string("HepJamesRandom")),
    ranecu=cms.PSet(initialSeedSet=cms.untracked.vuint32(3456789 + args.seedOffset, 4567890),
                    engineName=cms.untracked.string("RanecuEngine")),
    tRandom3=cms.PSet(initialSeed=cms.untracked.uint32(5678901 + args.seedOffset),
                      engineName=cms.untracked.string("TRandom3")),
    randomEngineStateProducer=cms.PSet(initialSeed=cms.untracked.uint32(1),
                                       engineName=cms.untracked.string("MixMaxRng")))
if args.input:
    process.RandomNumberGeneratorService.restoreStateLabel = cms.untracked.string("randomEngineStateProducer")

process.randomEngineStateProducer = cms.EDProducer("RandomEngineStateProducer")
process.p = cms.Path(process.randomEngineStateProducer)
for label in ("mixMax", "hepJames", "ranecu", "tRandom3"):
    setattr(process, label, cms.EDAnalyzer("TestEventSeededRandom"))
    process.p += getattr(process, label)

if args.addedModule:
    process.RandomNumberGeneratorService.added = process.RandomNumberGeneratorService.mixMax.clone()
    process.added = cms.EDAnalyzer("TestEventSeededRandom")
    process.p += process.added

if args.output:
    process.out = cms.OutputModule("PoolOutputModule", fileName=cms.untracked.string(args.output))
    process.e = cms.EndPath(process.out)
