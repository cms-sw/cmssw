import FWCore.ParameterSet.Config as cms

# Low-granularity (half-barrels and half-cylinders) pixel alignment PCL with HLT tracks:
# harvesting of PromptCalibProdSiPixelAliHLT

SiPixelAliMilleFileExtractorHLT = cms.EDAnalyzer("MillePedeFileExtractor",
    fileBlobInputTag = cms.InputTag("SiPixelAliMillePedeFileConverterHLT",''),
    fileDir = cms.string('HLTAlignment/'),
    # File names the Extractor will use to write the fileblobs in the root
    # file as real binary files to disk, so that the pede step can read them.
    # This includes the formatting directive "%04d" which will be expanded to
    # 0000, 0001, 0002,...
    outputBinaryFile = cms.string('pedeBinaryHLT%04d.dat.gz'))

from Alignment.MillePedeAlignmentAlgorithm.MillePedeAlignmentAlgorithm_cfi import *
from Alignment.CommonAlignmentProducer.AlignmentProducerAsAnalyzer_cff import AlignmentProducer
from Alignment.MillePedeAlignmentAlgorithm.MillePedeDQMModule_cff import *

SiPixelAliPedeAlignmentProducerHLT = AlignmentProducer.clone(
    ParameterBuilder = dict(
        Selector = cms.PSet(
            alignParams = cms.vstring(
                "PixelHalfBarrels,111111",
                "PXECHalfCylinders,111111",
            )
        )
    ),
    doMisalignmentScenario = False,
    checkDbAlignmentValidity = False,
    applyDbAlignment = True,
    tjTkAssociationMapTag = 'TrackRefitter2',
    saveToDB = True,
    trackerAlignmentRcdName = "TrackerAlignmentHLTRcd"
)

SiPixelAliPedeAlignmentProducerHLT.algoConfig = MillePedeAlignmentAlgorithm.clone(
    mode = 'pede',
    runAtPCL = True,
    mergeBinaryFiles = [SiPixelAliMilleFileExtractorHLT.outputBinaryFile.value()],
    binaryFile = '',
    TrajectoryFactory = cms.PSet(BrokenLinesTrajectoryFactory),
    minNumHits = 10,
    fileDir = 'HLTAlignment/',
    pedeSteerer = dict(
        pedeCommand = 'pede',
        method = 'inversion  5  0.8',
        options = [
            'entries 500',
            'chisqcut  30.0  4.5',
            'threads 1 1',
            'closeandreopen'
        ],
        fileDir = 'HLTAlignment/',
        runDir = 'HLTAlignment/',
        steerFile = 'pedeSteerHLT',
        pedeDump = 'pedeHLT.dump'
    ),
    pedeReader = dict(
        fileDir = 'HLTAlignment/'
    ),
    MillePedeFileReader = dict(
        fileDir = "HLTAlignment/",
        isHG = False
    )
)

SiPixelAliDQMModuleHLT = SiPixelAliDQMModule.clone()
SiPixelAliDQMModuleHLT.outputFolder = "AlCaReco/SiPixelAliHLT"
SiPixelAliDQMModuleHLT.MillePedeFileReader.fileDir = "HLTAlignment/"
SiPixelAliDQMModuleHLT.MillePedeFileReader.isHG = False
SiPixelAliDQMModuleHLT.alignmentTokenSrc = "SiPixelAliPedeAlignmentProducerHLT"

from DQMServices.Core.DQMEDHarvester import DQMEDHarvester
dqmEnvSiPixelAliHLT = DQMEDHarvester('DQMHarvestingMetadata',
                                     subSystemFolder = cms.untracked.string('AlCaReco'))

ALCAHARVESTSiPixelAliHLT = cms.Sequence(
    SiPixelAliMilleFileExtractorHLT*
    SiPixelAliPedeAlignmentProducerHLT*
    SiPixelAliDQMModuleHLT*
    dqmEnvSiPixelAliHLT)
