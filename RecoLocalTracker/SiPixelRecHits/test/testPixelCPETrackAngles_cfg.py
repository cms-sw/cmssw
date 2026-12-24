# Device vs host check of the generic CPE with track angles (pixelCPEforDeviceTrackAngles.h), with the Phase-2 HLT
# settings of PixelCPEGeneric and PixelCPEFastParams
import argparse
import sys

import FWCore.ParameterSet.Config as cms
import Configuration.Geometry.defaultPhase2ConditionsEra_cff as _settings
_PH2_GLOBAL_TAG, _PH2_ERA = _settings.get_era_and_conditions(_settings.DEFAULT_VERSION)

parser = argparse.ArgumentParser(prog=sys.argv[0], description="Device vs host check of the track-angle pixel CPE")
parser.add_argument("--accelerators", type=str, default="cpu", help="cpu, gpu-nvidia, gpu-amd")
parser.add_argument("--moduleStride", type=int, default=50, help="check every N-th pixel module")
args = parser.parse_args()

process = cms.Process("TEST", _PH2_ERA)
process.load("Configuration.StandardSequences.Services_cff")
process.load("Configuration.StandardSequences.Accelerators_cff")
process.load("Configuration.Geometry.GeometryExtendedRun4DefaultReco_cff")
process.load("Configuration.StandardSequences.MagneticField_cff")
process.load("Configuration.StandardSequences.FrontierConditions_GlobalTag_cff")
from Configuration.AlCa.GlobalTag import GlobalTag
process.GlobalTag = GlobalTag(process.GlobalTag, _PH2_GLOBAL_TAG, "")

from HLTrigger.Configuration.HLT_75e33.eventsetup.hltESPPixelCPEGeneric_cfi import hltESPPixelCPEGeneric
from HLTrigger.Configuration.HLT_75e33.eventsetup.hltESPPixelCPEFastParamsPhase2_cfi import (
    hltESPPixelCPEFastParamsPhase2)
process.hltESPPixelCPEGeneric = hltESPPixelCPEGeneric
process.hltESPPixelCPEFastParamsPhase2 = hltESPPixelCPEFastParamsPhase2
# configured with the parameters of the PixelCPEGeneric it reproduces
process.pixelGenErrorTablesPhase2 = cms.ESProducer("PixelGenErrorTablesESProducerAlpakaPhase2@alpaka",
    cms.PSet(**hltESPPixelCPEGeneric.parameters_()))
process.pixelGenErrorTablesPhase2.ComponentName = "PixelGenErrorTablesPhase2"
process.pixelGenErrorTablesPhase2.PixelCPEFastParams = cms.string("PixelCPEFastParamsPhase2")

process.source = cms.Source("EmptySource")
process.maxEvents.input = 1
process.options.accelerators = [args.accelerators]

process.testPixelCPETrackAngles = cms.EDProducer("TestPixelCPETrackAngles@alpaka",
    PixelCPE = cms.string("hltESPPixelCPEGeneric"),
    moduleStride = cms.int32(args.moduleStride)
)
process.path = cms.Path(process.testPixelCPETrackAngles)
