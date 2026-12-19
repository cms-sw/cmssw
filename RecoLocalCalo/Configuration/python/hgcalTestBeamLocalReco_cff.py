import FWCore.ParameterSet.Config as cms
import os

def setupLocalInputsForRelVal(local_daq : str = 'local_daq'):

    # Setup DTH source
    inputdir = '/store/group/dpg_hgcal/comm_hgcal/relval/run118697'
    files = [
        'run118697_ls0000_EoR_source1600.jsn',
        'run118697_ls0000_EoR_source1601.jsn',
        'run118697_ls0001_EoLS_source1600.jsn',
        'run118697_ls0001_EoLS_source1601.jsn',
        'run118697_ls0001_index000000_source1600.raw',
        'run118697_ls0001_index000000_source1601.raw',
    ]
    localdir = f'{local_daq}/ramdisk/run118697'
    os.makedirs(localdir, exist_ok=True)
    for f in files:
        os.system(f'xrdcp --silent -f root://cms-xrd-global.cern.ch//{inputdir}/{f} {localdir}')


#TODO: The function name is a lie now, we're doing the 2026 TB. :-) -Jan
def setupConditionsForSep2024TB(process):

    process.load('Configuration.StandardSequences.Accelerators_cff')

    process.load(f"Configuration.Geometry.GeometryExtendedRun4D104Reco_cff")
    process.load(f"Configuration.Geometry.GeometryExtendedRun4D104_cff")
    from Geometry.HGCalMapping.hgcalmapping_cff import customise_hgcalmapper
    process = customise_hgcalmapper(
        process, modules='Geometry/HGCalMapping/data/ModuleMaps/modulelocator_TB2026v4.txt', #NOTE: Changed to module locator for triggers test - Jan
        sipmcells='Geometry/HGCalMapping/data/CellMaps/TB2026_channels_sipmontile_tb.hgcal.txt') #NOTE: tmp local path for testing - Jan

    #NOTE: Updating paths for 2026 TB
    process.hgcalConfigESProducer = cms.ESSource(
        "HGCalConfigurationESProducer", bePassthroughMode=cms.int32(-1),
        cbHeaderMarker=cms.int32(-1),
        charMode=cms.int32(-1),
        econdHeaderMarker=cms.int32(-1),
        fedjson=cms.FileInPath('RecoLocalCalo/HGCalRecProducers/data/testbeam/config_feds_v1.json'),
        indexSource=cms.ESInputTag("hgCalMappingESProducer", ""),
        modjson=cms.FileInPath('RecoLocalCalo/HGCalRecProducers/data/testbeam/TB2026_config_econds_v1.json'), #NOTE: tmp local path for testing - Jan
        slinkHeaderMarker=cms.int32(-1))

    process.hgcalTriggerConfigESProducer = cms.ESSource(
        "HGCalTriggerConfigurationESProducer",
        fedjson=cms.FileInPath('RecoLocalCalo/HGCalRecProducers/data/testbeam/config_trigger_feds_v4.json'), #NOTE: tmp local path for testing - Jan
        modjson=cms.FileInPath('RecoLocalCalo/HGCalRecProducers/data/testbeam/config_trigger_econts_v4.json'), #NOTE: tmp local path for testing - Jan
        emulatorOn=cms.bool(False),
        indexSource=cms.ESInputTag("hgCalMappingTriggerESProducer", ""))

    return process


def runRecoForSep2024TB(process):

    local_daq = setupLocalInputsForRelVal()

    process = setupConditionsForSep2024TB(process)

    process.EvFDaqDirector = cms.Service("EvFDaqDirector",
                                         baseDir=cms.untracked.string('local_daq/fu'),
                                         buBaseDir=cms.untracked.string('local_daq/ramdisk'),
                                         buBaseDirsAll=cms.untracked.vstring('local_daq/ramdisk'),
                                         buBaseDirsNumStreams=cms.untracked.vint32(2),
                                         buBaseDirsStreamIDs=cms.untracked.vint32(1600, 1601),
                                         directorIsBU=cms.untracked.bool(False),
                                         fileBrokerHost=cms.untracked.string('htcp40.cern.ch'),
                                         fileBrokerHostFromCfg=cms.untracked.bool(False),
                                         runNumber=cms.untracked.uint32(118697),
                                         sourceIdentifier=cms.untracked.string('source'),
                                         useFileBroker=cms.untracked.bool(True)
                                         )

    process.source = cms.Source("DAQSource",
                                dataMode=cms.untracked.string('DTH'),
                                eventChunkBlock=cms.untracked.uint32(100),
                                eventChunkSize=cms.untracked.uint32(100),
                                fileDiscoveryMode=cms.untracked.bool(True),
                                keepRawFiles=cms.untracked.bool(True),
                                maxBufferedFiles=cms.untracked.uint32(2),
                                maxChunkSize=cms.untracked.uint32(1000),
                                numBuffers=cms.untracked.uint32(3),
                                testing=cms.untracked.bool(True),
                                useL1EventID=cms.untracked.bool(False),
                                verifyChecksum=cms.untracked.bool(False)
                                )

    process.FastMonitoringService = cms.Service("FastMonitoringService",
                                                sleepTime=cms.untracked.int32(1)
                                                )

    # Setup HGCal unpacker
    process.hgcalDigis = cms.EDProducer("HGCalRawToDigi",
                                        src=cms.InputTag("rawDataCollector")
                                        )

    # Setup HGCal trigger unpacker
    process.hgcalDigisTrigger = cms.EDProducer("HGCalRawToDigiTrigger",
                                               src=cms.InputTag("rawDataCollector")
                                               )

    # ESProducer to load calibration parameters from JSON file, like pedestals
    process.hgcalCalibParamESProducer = cms.ESProducer(
        'hgcalrechit::HGCalCalibrationESProducer@alpaka',
        filename=cms.FileInPath('RecoLocalCalo/HGCalRecProducers/data/testbeam/TB2026_level0_calib_118361.json'), #NOTE: tmp local path for testing - Jan
        filenameEnergyLoss=cms.FileInPath('RecoLocalCalo/HGCalRecProducers/data/testbeam/TB2026_hgcal_energyloss.json'), #NOTE: tmp local path for testing - Jan
        indexSource=cms.ESInputTag('hgCalMappingESProducer', ''),
        mapSource=cms.ESInputTag('hgCalMappingModuleESProducer', ''))

    process.hgcalSoARecHits = cms.EDProducer('HGCalRecHitsProducer@alpaka',
                                             digis=cms.InputTag('hgcalDigis', ''),
                                             calibSource=cms.ESInputTag('hgcalCalibParamESProducer', ''),
                                             n_hits_scale=cms.int32(1),
                                             n_blocks=cms.int32(1024),
                                             n_threads=cms.int32(1024),
                                             k_noise=cms.double(5.)
                                             )

    # The layer clusters: the rechits grouped by layer, clustered with CLUEstering, then converted to reco::CaloCluster
    process.hgcalSoARecHitsByLayer = cms.EDProducer('HGCalSoARecHitsByLayerProducer@alpaka',
                                                    recHits=cms.InputTag('hgcalSoARecHits')
                                                    )

    from RecoTICL.LayerClustering.hgCalCLUEsteringLayerClustersProducer_cfi import hgCalCLUEsteringLayerClustersProducer
    process.hgcalSoARecHitsLayerClusters = hgCalCLUEsteringLayerClustersProducer.clone(
        hgcalRecHitsSoA="hgcalSoARecHitsByLayer",
        extremesFromGeometry=False
    )

    from RecoTICL.LayerClustering.hgCalSoALayerClustersProducer_cfi import hgCalSoALayerClustersProducer
    process.hgcalSoALayerClusters = hgCalSoALayerClustersProducer.clone(
        hgcalRecHitsLayerClustersSoA="hgcalSoARecHitsLayerClusters",
        hgcalRecHitsSoA="hgcalSoARecHitsByLayer"
    )

    from RecoTICL.LayerClustering.hgCalLayerClustersFromSoAProducer_cfi import hgCalLayerClustersFromSoAProducer
    process.hgcalMergeLayerClusters = hgCalLayerClustersFromSoAProducer.clone(
        hgcalRecHitsLayerClustersSoA="hgcalSoARecHitsLayerClusters",
        hgcalRecHitsSoA="hgcalSoARecHitsByLayer",
        src="hgcalSoALayerClusters"
    )

    process.reco_task = cms.Task(
        process.hgcalDigis,
        process.hgcalDigisTrigger,
        process.hgcalSoARecHits,
        process.hgcalSoARecHitsByLayer,
        process.hgcalSoARecHitsLayerClusters,
        process.hgcalSoALayerClusters,
        process.hgcalMergeLayerClusters
    )
    process.hgcalTestBeamLocalRecoSequence = cms.Path(process.reco_task)
    process.schedule.insert(0, process.hgcalTestBeamLocalRecoSequence)

    # HGCal DQM clients, saved as DQMIO
    process.load('DQMServices.Core.DQMStore_cfi')
    process.load('DQM.HGCAL.hgcalDQM_cff')
    process.hgcalrechitdqm.RecHits = 'hgcalSoARecHits'
    process.hgcallayerclusterdqm.RecHits = 'hgcalSoARecHitsByLayer'
    process.hgcalTestBeamDQMPath = cms.Path(process.hgcalDQMSources + process.hgcalRecoDQMSources)
    process.schedule.insert(1, process.hgcalTestBeamDQMPath)
    process.DQMoutput = cms.OutputModule('DQMRootOutputModule',
                                         fileName=cms.untracked.string('step1_inDQM.root'))
    process.DQMoutput_step = cms.EndPath(process.DQMoutput)
    process.schedule.append(process.DQMoutput_step)

    # Keep HGCal output
    process.FEVTDEBUGoutput.outputCommands = ['keep *_hgcal*_*_*']

    return process
