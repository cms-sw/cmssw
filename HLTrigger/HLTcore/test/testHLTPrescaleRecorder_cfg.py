import sys

import FWCore.ParameterSet.Config as cms

mode = int(sys.argv[1])
process = cms.Process("WRITE" if mode == 0 else "READ")
process.maxEvents = cms.untracked.PSet(input=cms.untracked.int32(2))
process.options.numberOfThreads = 1
process.MessageLogger = cms.Service(
    "MessageLogger",
    cerr=cms.untracked.PSet(
        threshold=cms.untracked.string("INFO"),
        HLTPrescaleRecorder=cms.untracked.PSet(limit=cms.untracked.int32(-1)),
    ),
)

if mode == 0:
    process.source = cms.Source("EmptySource")
    process.PrescaleTable = cms.PSet(
        lvl1DefaultLabel=cms.string("high"),
        lvl1Labels=cms.vstring("low", "high"),
        prescaleTable=cms.VPSet(
            cms.PSet(pathName=cms.string("HLT_Test_v1"), prescales=cms.vuint32(3, 11))
        ),
    )
    process.recorder = cms.EDProducer(
        "HLTPrescaleRecorder",
        src=cms.int32(-1),
        psetName=cms.string("PrescaleTable"),
        condDB=cms.bool(False),
    )
    process.output = cms.OutputModule("PoolOutputModule", fileName=cms.untracked.string("tables.root"))
    process.end = cms.EndPath(process.output)
else:
    process.source = cms.Source("PoolSource", fileNames=cms.untracked.vstring("file:tables.root"))
    instance = {1: "Run", 2: "Lumi", 3: "Event"}[mode]
    process.recorder = cms.EDProducer(
        "HLTPrescaleRecorder",
        src=cms.int32(mode),
        hltInputTag=cms.InputTag("recorder", instance, "WRITE"),
        condDB=cms.bool(False),
    )

process.path = cms.Path(process.recorder)
