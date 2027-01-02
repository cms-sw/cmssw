import FWCore.ParameterSet.Config as cms

from DQMServices.Components.EDMtoMEConverter_cfi import EDMtoMEConverter
EDMtoMEConvertHcalPedestals = EDMtoMEConverter.clone(
    lumiInputTag = ("MEtoEDMConvertHcalPedestals", "MEtoEDMConverterLumi"),
    runInputTag = ("MEtoEDMConvertHcalPedestals", "MEtoEDMConverterRun")
)

from DQMServices.Core.DQMEDHarvester import DQMEDHarvester
DQMInfoHcalPedestals = DQMEDHarvester('DQMHarvestingMetadata',
                                      subSystemFolder = cms.untracked.string('AlCaReco'))

from Calibration.HcalCalibAlgos.hcalPedestalCalibHarvester_cfi import hcalPedestalCalibHarvester
hcalPedestalsPCLHarvester = hcalPedestalCalibHarvester.clone(
    dqmDir = 'AlCaReco/HcalPedestalsPCL' # in synch with ALCARECOHcalPedestals
)

DQMStore = cms.Service("DQMStore")

ALCAHARVESTHcalPedestals = cms.Sequence(EDMtoMEConvertHcalPedestals +
                                        DQMInfoHcalPedestals +
                                        hcalPedestalsPCLHarvester)
