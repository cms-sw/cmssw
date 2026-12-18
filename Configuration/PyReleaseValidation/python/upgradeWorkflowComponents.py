from copy import deepcopy
from collections import OrderedDict
from .MatrixUtil import merge, Kby, Mby, check_dups
import re

run3_years = ['2022','2023','2024','2025','2026']
undefInput = "UNDEF"
localPUname = 'stepMB.root'

U2000by1={'--relval': '2000,1'}

# DON'T CHANGE THE ORDER, only append new keys. Otherwise the numbering for the runTheMatrix tests will change.

upgradeKeys = {}

upgradeKeys[2017] = [
    '2017',
    '2017PU',
    '2017Design',
    '2017DesignPU',
    '2018',
    '2018PU',
    '2018Design',
    '2018DesignPU',
    '2022',
    '2022PU',
    '2022Design',
    '2022DesignPU',
    '2023',
    '2023PU',
    '2024',
    '2024PU',
    '2022FS',
    '2022FSPU',
    '2022postEE',
    '2022postEEPU',
    '2023FS',
    '2023FSPU',
    '2022HI',
    '2022HIRP', #RawPrime
    '2023HI',
    '2023HIRP', #RawPrime
    '2024HLTOnDigi',
    '2024HLTOnDigiPU',
    '2024GenOnly',
    '2024SimOnGen',
    '2024FS',
    '2024FSPU',
    ### 2025
    '2025',
    '2025PU',
    '2025HLTOnDigi',
    '2025HLTOnDigiPU',
    '2025SimOnGen',
    '2025GenOnly',
    '2025FS',
    '2025FSPU',
    ### 2026
    '2026',
    '2026PU',
    '2026HLTOnDigi',
    '2026HLTOnDigiPU',
    '2026SimOnGen',
    '2026GenOnly',
    '2026FS',
    '2026FSPU',
]

upgradeKeys['Run4'] = [
    'Run4D104',
    'Run4D104PU',
    'Run4D110',
    'Run4D110PU',
    'Run4D111',
    'Run4D111PU',
    'Run4D112',
    'Run4D112PU',
    'Run4D113',
    'Run4D113PU',
    'Run4D114',
    'Run4D114PU',
    'Run4D110GenOnly',
    'Run4D110SimOnGen',
    'Run4D115',
    'Run4D115PU',
    'Run4D120',
    'Run4D120PU',
    'Run4D121',
    'Run4D121PU',
    'Run4D122',
    'Run4D122PU',
    'Run4D123',
    'Run4D123PU',
    'Run4D124',
    'Run4D124PU',
    'Run4D125',
    'Run4D125PU',
    'Run4D110FS',
    'Run4D110FSPU',
    'Run4D121FS',
    'Run4D121FSPU',
    'Run4D126',
    'Run4D126PU',
    'Run4D127',
    'Run4D127PU',
    'Run4D121GenOnly',
    'Run4D121SimOnGen',
    'Run4D128',
    'Run4D128PU',
    'Run4D129',
    'Run4D129PU',
    'Run4D130',
    'Run4D130PU',
]

# pre-generation of WF numbers
numWFStart={
    2017: 10000,
    'Run4': 23600,
}
numWFSkip=200
# temporary measure to keep other WF numbers the same
numWFConflict = [[14400,14800], #2022ReReco, 2022ReRecoPU (in 12_4)
                 [23600,27200], #D95-D103
                 [27600,29600], #D105-D109
                 [32400,34000], #D116-D119
                 [50000,51000]]
numWFAll={
    2017: [],
    'Run4': []
}

for year in upgradeKeys:
    for i in range(0,len(upgradeKeys[year])):
        numWFtmp = numWFStart[year] if i==0 else (numWFAll[year][i-1] + numWFSkip)
        for conflict in numWFConflict:
            if numWFtmp>=conflict[0] and numWFtmp<conflict[1]:
                numWFtmp = conflict[1]
                break
        numWFAll[year].append(numWFtmp)

# workflows for baseline and for variations
# setup() automatically loops over all steps and applies any customizations specified in setup_() -> called in relval_steps.py
# setupPU() and setupPU_() operate similarly -> called in relval_steps.py *after* merging PUDataSets w/ regular steps
# workflow() adds a concrete workflow to the list based on condition() -> called in relval_upgrade.py
# every special workflow gets its own derived class, which must then be added to the global dict upgradeWFs
preventReuseKeyword = 'NOREUSE'
class UpgradeWorkflow(object):
    def __init__(self, steps, PU, suffix, offset):
        self.steps = steps
        self.PU = PU
        self.allowReuse = True

        # ensure all PU steps are in normal step list
        self.steps.extend(step for step in self.PU if step not in self.steps)

        self.suffix = suffix
        if len(self.suffix)>0 and self.suffix[0]!='_':
            self.suffix = '_'+self.suffix
            
        self.offset = offset
        if self.offset < 0.0 or self.offset > 1.0:
            raise ValueError("Special workflow offset must be between 0.0 and 1.0.")
        
    def getStepName(self, step, extra=""):
        return step + self.suffix + extra
    
    def getStepNamePU(self, step, extra=""):
        return step + 'PU' + self.suffix + extra
    
    def init(self, stepDict):
        for step in self.steps:
            stepDict[self.getStepName(step)] = {}
            if not self.allowReuse: stepDict[self.getStepName(step,preventReuseKeyword)] = {}
        for step in self.PU:
            stepDict[self.getStepNamePU(step)] = {}
            if not self.allowReuse: stepDict[self.getStepNamePU(step,preventReuseKeyword)] = {}
            
    def setup(self, stepDict, k, properties):
        for step in self.steps:
            self.setup_(step, self.getStepName(step), stepDict, k, properties)
            if not self.allowReuse: self.preventReuse(self.getStepName(step,preventReuseKeyword), stepDict, k)
            
    def setupPU(self, stepDict, k, properties):
        for step in self.PU:
            self.setupPU_(step, self.getStepNamePU(step), stepDict, k, properties)
            if not self.allowReuse: self.preventReuse(self.getStepNamePU(step,preventReuseKeyword), stepDict, k)
            
    def setup_(self, step, stepName, stepDict, k, properties):
        pass
    
    def setupPU_(self, step, stepName, stepDict, k, properties):
        pass
    
    def workflow(self, workflows, num, fragment, stepList, key, hasHarvest):
        if self.condition(fragment, stepList, key, hasHarvest):
            self.workflow_(workflows, num, fragment, stepList, key)
            
    def workflow_(self, workflows, num, fragment, stepList, key):
        fragmentTmp = [fragment, key]
        if len(self.suffix)>0: fragmentTmp.append(self.suffix)
        # avoid spurious workflows (no steps modified)
        if self.offset==0 or workflows[num][1]!=stepList:
            workflows[num+self.offset] = [ fragmentTmp, stepList ]
            
    # True when condition() inspects or amends stepList, so that the caller has to
    # build the step list before asking
    conditionUsesStepList = False

    def condition(self, fragment, stepList, key, hasHarvest):
        return False

    def preventReuse(self, stepName, stepDict, k):
        if "Sim" in stepName and stepName != "Sim":
            stepDict[stepName][k] = None
        if "Gen" in stepName:
            stepDict[stepName][k] = None

upgradeWFs = OrderedDict()

class UpgradeWorkflow_baseline(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
  
        cust=properties.get('Custom', None)
        era=properties.get('Era', None)
        modifier=properties.get('ProcessModifier',None)

        if cust is not None: stepDict[stepName][k]['--customise']=cust
        if era is not None:
            stepDict[stepName][k]['--era']=era
        if modifier is not None: stepDict[stepName][k]['--procModifier']=modifier
        
    def condition(self, fragment, stepList, key, hasHarvest):
        return True

upgradeWFs['baseline'] = UpgradeWorkflow_baseline(
    steps =  [
        'Gen',
        'GenHLBeamSpot',
        'GenHLBeamSpot14',
        'Sim',
        'GenSim',
        'GenSimCloseBy',
        'GenSimDisplaced',
        'GenSimHLBeamSpot',
        'GenSimHLBeamSpot14',
        'GenSimHLBeamSpotCloseBy',
        'Digi',
        'DigiNoHLT',
        'DigiTrigger',
        'HLTRun3',
        'HLTOnly',
        'RecoLocal',
        'Reco',
        'RecoFakeHLT',
        'RecoGlobal',
        'RecoGlobalFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
        'HARVEST',
        'HARVESTFakeHLT',
        'HARVESTNano',
        'HARVESTNanoFakeHLT',
        'FastSim',
        'HARVESTFast',
        'HARVESTGlobal',
        'HARVESTGlobalFakeHLT',
        'ALCA',
        'ALCAPhase2',
        'Nano',
        'MiniAOD',
        'HLT75e33',
        'FastSimRun3',
        'HARVESTFastRun3',
        'FastSimRun4',
        'HARVESTFastRun4',
        'MinBias13',
        'MinBias',
        'MinBiasHLBeamSpot',
        'MinBiasHLBeamSpot14',
        'MinBiasFSRun3',
        'MinBiasFSRun4',
    ],
    PU =  [
        'DigiTrigger',
        'RecoLocal',
        'RecoGlobal',
        'RecoGlobalFakeHLT',
        'Digi',
        'DigiNoHLT',
        'HLTOnly',
        'Reco',
        'RecoFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
        'HARVEST',
        'HARVESTFakeHLT',
        'HARVESTNano',
        'HARVESTNanoFakeHLT',
        'HARVESTGlobal',
        'HARVESTGlobalFakeHLT',
        'MiniAOD',
        'Nano',
        'HLT75e33',
        'FastSimRun3',
        'HARVESTFastRun3',
        'FastSimRun4',
        'HARVESTFastRun4',
    ],
    suffix = '',
    offset = 0.0,
)


class UpgradeWorkflow_DigiNoHLT(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        if stepDict[step][k] != None:
            if 'ALCA' in step:
                stepDict[stepName][k] = None
            if 'RecoNano' in step:
                stepDict[stepName][k] = merge([{'--filein': 'file:step3.root', '--secondfilein': 'file:step2.root'}, stepDict[step][k]])
            if 'Digi' in step and 'NoHLT' not in step:
                stepDict[stepName][k] = merge([{'-s': re.sub(',HLT.*', '', stepDict[step][k]['-s'])}, stepDict[step][k]])
    conditionUsesStepList = True
    def condition(self, fragment, stepList, key, hasHarvest):
        if ('TTbar_14TeV' in fragment and '2022' == key):
            stepList.insert(stepList.index('Digi_DigiNoHLT_2022')+1, 'HLTRun3_2022')
        return ('TTbar_14TeV' in fragment and '2022' == key)
upgradeWFs['DigiNoHLT'] = UpgradeWorkflow_DigiNoHLT(
    steps = [
        'Digi',
        'RecoNano',
        'RecoNanoFakeHLT',
        'ALCA'
    ],
    PU = [],
    suffix = '_DigiNoHLT',
    offset = 0.601,
)

# some commonalities among tracking WFs
class UpgradeWorkflowTracking(UpgradeWorkflow):

    def __init__(self, steps, PU, suffix, offset):
        # always include some steps that will be skipped
        steps = steps + ["ALCA","Nano"]
        super().__init__(steps, PU, suffix, offset)
    def condition(self, fragment, stepList, key, hasHarvest):
        result = (fragment=="TTbar_13" or fragment=="TTbar_14TeV" or 'Hydjet' in fragment) and not 'PU' in key and hasHarvest and self.condition_(fragment, stepList, key, hasHarvest)
        return result
    def condition_(self, fragment, stepList, key, hasHarvest):
        return True
    def setup_(self, step, stepName, stepDict, k, properties):
        # skip ALCA and Nano steps (but not RecoNano or HARVESTNano for Run3)
        if 'ALCA' in step or 'Nano'==step:
            stepDict[stepName][k] = None
        self.setup__(step, stepName, stepDict, k, properties)
    # subordinate function for inherited classes
    def setup__(self, step, stepName, stepDict, k, properties):
        pass

class UpgradeWorkflow_trackingOnly(UpgradeWorkflowTracking):
    def setup__(self, step, stepName, stepDict, k, properties):
        if 'Reco' in step: stepDict[stepName][k] = merge([self.step3, stepDict[step][k]])
        elif 'HARVEST' in step: stepDict[stepName][k] = merge([{'-s': 'HARVESTING:@trackingOnlyValidation+@trackingOnlyDQM'}, stepDict[step][k]])

    def condition(self, fragment, stepList, key, hasHarvest):
        result = (fragment=="TTbar_13" or fragment=="TTbar_14TeV") and hasHarvest and self.condition_(fragment, stepList, key, hasHarvest)
        return result



upgradeWFs['trackingOnly'] = UpgradeWorkflow_trackingOnly(
    steps = [
        'Reco',
        'RecoFakeHLT',
        'HARVEST',
        'HARVESTFakeHLT',
        'RecoGlobal',
        'RecoGlobalFakeHLT',
        'HARVESTGlobal',
        'HARVESTGlobalFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
        'HARVESTNano',
        'HARVESTNanoFakeHLT',
    ],
    PU = [
        'Reco',
        'RecoFakeHLT',
        'HARVEST',
        'HARVESTFakeHLT',
        'RecoGlobal',
        'HARVESTGlobal',
        'HARVESTGlobalFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
        'HARVESTNano',
        'HARVESTNanoFakeHLT',
    ],


    suffix = '_trackingOnly',
    offset = 0.1,
)
upgradeWFs['trackingOnly'].step3 = {
    '-s': 'RAW2DIGI,RECO:reconstruction_trackingOnly,VALIDATION:@trackingOnlyValidation,DQM:@trackingOnlyDQM',
    '--datatier':'GEN-SIM-RECO,DQMIO',
    '--eventcontent':'RECOSIM,DQM',
}
# used outside of upgrade WFs
step3_trackingOnly = upgradeWFs['trackingOnly'].step3

class UpgradeWorkflow_trackingRun2(UpgradeWorkflowTracking):
    def setup__(self, step, stepName, stepDict, k, properties):
        if 'Reco' in step and stepDict[step][k]['--era']=='Run2_2017':
            stepDict[stepName][k] = merge([{'--era': 'Run2_2017_trackingRun2'}, stepDict[step][k]])
    def condition_(self, fragment, stepList, key, hasHarvest):
        return '2017' in key
upgradeWFs['trackingRun2'] = UpgradeWorkflow_trackingRun2(
    steps = [
        'Reco',
        'RecoFakeHLT',
    ],
    PU = [],
    suffix = '_trackingRun2',
    offset = 0.2,
)

class UpgradeWorkflow_trackingOnlyRun2(UpgradeWorkflowTracking):
    def setup__(self, step, stepName, stepDict, k, properties):
        if 'Reco' in step and stepDict[step][k]['--era']=='Run2_2017':
            stepDict[stepName][k] = merge([{'--era': 'Run2_2017_trackingRun2'}, self.step3, stepDict[step][k]])
        elif 'HARVEST' in step: stepDict[stepName][k] = merge([{'-s': 'HARVESTING:@trackingOnlyValidation+@trackingOnlyDQM'}, stepDict[step][k]])
    def condition_(self, fragment, stepList, key, hasHarvest):
        return '2017' in key
upgradeWFs['trackingOnlyRun2'] = UpgradeWorkflow_trackingOnlyRun2(
    steps = [
        'Reco',
        'RecoFakeHLT',
        'HARVEST',
        'HARVESTFakeHLT',
    ],
    PU = [],
    suffix = '_trackingOnlyRun2',
    offset = 0.3,
)
upgradeWFs['trackingOnlyRun2'].step3 = upgradeWFs['trackingOnly'].step3

class UpgradeWorkflow_trackingLowPU(UpgradeWorkflowTracking):
    def setup__(self, step, stepName, stepDict, k, properties):
        if 'Reco' in step and stepDict[step][k]['--era']=='Run2_2017':
            stepDict[stepName][k] = merge([{'--era': 'Run2_2017_trackingLowPU'}, stepDict[step][k]])
    def condition_(self, fragment, stepList, key, hasHarvest):
        return '2017' in key
upgradeWFs['trackingLowPU'] = UpgradeWorkflow_trackingLowPU(
    steps = [
        'Reco',
        'RecoFakeHLT',
    ],
    PU = [],
    suffix = '_trackingLowPU',
    offset = 0.4,
)

class UpgradeWorkflow_pixelTrackingOnly(UpgradeWorkflowTracking):
    def setup__(self, step, stepName, stepDict, k, properties):
        if 'Reco' in step: stepDict[stepName][k] = merge([self.step3, stepDict[step][k]])
        # skip ALCA step as products might not be available
        elif 'ALCA' in step: stepDict[stepName][k] = None
        elif 'HARVEST' in step: stepDict[stepName][k] = merge([{'-s': 'HARVESTING:@trackingOnlyValidation+@pixelTrackingOnlyDQM'}, stepDict[step][k]])
    def condition_(self, fragment, stepList, key, hasHarvest):
        return ('2022' in key or '2023' in key or '2024' in key or 'Run4' in key or 'HI' in key) and ('FS' not in key)
upgradeWFs['pixelTrackingOnly'] = UpgradeWorkflow_pixelTrackingOnly(
    steps = [
        'Reco',
        'RecoFakeHLT',
        'HARVEST',
        'HARVESTFakeHLT',
        'RecoGlobal',
        'RecoGlobalFakeHLT',
        'HARVESTGlobal',
        'HARVESTGlobalFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
        'HARVESTNano',
        'HARVESTNanoFakeHLT',
        'ALCA',
        'ALCAPhase2'
    ],
    PU = [],
    suffix = '_pixelTrackingOnly',
    offset = 0.5,
)
upgradeWFs['pixelTrackingOnly'].step3 = {
    '-s': 'RAW2DIGI:RawToDigi_pixelOnly,RECO:reconstruction_pixelTrackingOnly,VALIDATION:@pixelTrackingOnlyValidation,DQM:@pixelTrackingOnlyDQM',
    '--datatier': 'GEN-SIM-RECO,DQMIO',
    '--eventcontent': 'RECOSIM,DQM',
}

class UpgradeWorkflow_trackingMkFit(UpgradeWorkflowTracking):
    def setup__(self, step, stepName, stepDict, k, properties):
        if ('Digi' in step and 'NoHLT' not in step) or ('HLTOnly' in step): stepDict[stepName][k] = merge([self.step2, stepDict[step][k]])
        if 'Reco' in step: stepDict[stepName][k] = merge([self.step3, stepDict[step][k]])
    def condition_(self, fragment, stepList, key, hasHarvest):     
        return any(y in key for y in ['2017'] + run3_years) and ('FS' not in key)
upgradeWFs['trackingMkFit'] = UpgradeWorkflow_trackingMkFit(
    steps = [
        'Digi',
        'HLTOnly',
        'DigiTrigger',
        'Reco',
        'RecoFakeHLT',
        'RecoGlobal',
        'RecoGlobalFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
    ],
    PU = [],
    suffix = '_trackingMkFit',
    offset = 0.7,
)
upgradeWFs['trackingMkFit'].step2 = {
    '--customise': 'RecoTracker/MkFit/customizeHLTTrackingToMkFit.customizeHLTIter0ToMkFit,RecoTracker/MkFit/customizeHLTTrackingToMkFit.customizeHLTDoubletRecoveryToMkFit'
}
upgradeWFs['trackingMkFit'].step3 = {
    '--procModifiers': 'trackingMkFitDevel'
}

# mkFit for phase-2 initialStep tracking
class UpgradeWorkflow_trackingMkFitPhase2(UpgradeWorkflowTracking):
    def setup__(self, step, stepName, stepDict, k, properties):
        if 'Reco' in step: stepDict[stepName][k] = merge([self.step3, stepDict[step][k]])
    def condition_(self, fragment, stepList, key, hasHarvest):
        return ('Run4' in key)
upgradeWFs['trackingMkFitPhase2'] = UpgradeWorkflow_trackingMkFitPhase2(
    steps = [
        'Reco',
        'RecoFakeHLT',
        'RecoGlobal',
        'RecoNano',
        'RecoNanoFakeHLT',
    ],
    PU = [],
    suffix = '_trackingMkFitPhase2',
    offset = 0.702,
)
upgradeWFs['trackingMkFitPhase2'].step3 = {
    '--procModifiers': 'trackingMkFitCommon,trackingMkFitInitialStep'
}

# LST and mkFit on CPU, initialStep+highPtTripletStep-only tracking-only
class UpgradeWorkflow_lstmkFitOnCPUIters01TrackingOnly(UpgradeWorkflowTracking):
    def setup__(self, step, stepName, stepDict, k, properties):
        if 'Reco' in step: stepDict[stepName][k] = merge([self.step3, stepDict[step][k]])
        elif 'HARVEST' in step: stepDict[stepName][k] = merge([{'-s': 'HARVESTING:@trackingOnlyValidation+@trackingOnlyDQM'}, stepDict[step][k]])
        elif 'ALCA' in step: stepDict[stepName][k] = None
    def condition(self, fragment, stepList, key, hasHarvest):
        result = (fragment=="TTbar_14TeV") and hasHarvest and ('Run4' in key)
        return result
upgradeWFs['lstmkFitOnCPUIters01TrackingOnly'] = UpgradeWorkflow_lstmkFitOnCPUIters01TrackingOnly(
    steps = [
        'RecoGlobal',
        'HARVESTGlobal',
        # Add ALCA steps explicitly, so that they can be properly removed
        'ALCA',
        'ALCAPhase2'
    ],
    PU = [
        'RecoGlobal',
        'HARVESTGlobal',
    ],
    suffix = '_lstmkFitOnCPUIters01TrackingOnly',
    offset = 0.711,
)
upgradeWFs['lstmkFitOnCPUIters01TrackingOnly'].step3 = upgradeWFs['trackingOnly'].step3 | {
    '--procModifiers': 'trackingLST,seedingLST,trackingMkFitHighPtTripletStep,trackingIters01',
    '--accelerators' : 'cpu'
}

# LST and mkFit on GPU (if available), initialStep+highPtTripletStep-only tracking-only
class UpgradeWorkflow_lstmkFitOnGPUIters01TrackingOnly(UpgradeWorkflowTracking):
    def setup__(self, step, stepName, stepDict, k, properties):
        if 'Reco' in step: stepDict[stepName][k] = merge([self.step3, stepDict[step][k]])
        elif 'HARVEST' in step: stepDict[stepName][k] = merge([{'-s': 'HARVESTING:@trackingOnlyValidation+@trackingOnlyDQM', '--procModifiers': 'trackingLST,seedingLST,trackingMkFitHighPtTripletStep,trackingIters01'}, stepDict[step][k]])
        elif 'ALCA' in step: stepDict[stepName][k] = None
    def condition(self, fragment, stepList, key, hasHarvest):
        result = (fragment=="TTbar_14TeV") and hasHarvest and ('Run4' in key)
        return result
upgradeWFs['lstmkFitOnGPUIters01TrackingOnly'] = UpgradeWorkflow_lstmkFitOnGPUIters01TrackingOnly(
    steps = [
        'RecoGlobal',
        'HARVESTGlobal',
        # Add ALCA steps explicitly, so that they can be properly removed
        'ALCA',
        'ALCAPhase2'
    ],
    PU = [
        'RecoGlobal',
        'HARVESTGlobal',
    ],
    suffix = '_lstmkFitOnGPUIters01TrackingOnly',
    offset = 0.712,
)
upgradeWFs['lstmkFitOnGPUIters01TrackingOnly'].step3 = upgradeWFs['trackingOnly'].step3 | {
    '--procModifiers': 'trackingLST,seedingLST,trackingMkFitHighPtTripletStep,trackingIters01'
}

# LST on GPU (if available), initialStep+highPtTripletStep-only tracking-only, CPU vs. GPU comparison
class UpgradeWorkflow_lstmkFitOnGPUIters01TrackingOnlyAlpakaValidationLST(UpgradeWorkflow_lstmkFitOnGPUIters01TrackingOnly):
    pass
upgradeWFs['lstmkFitOnGPUIters01TrackingOnlyAlpakaValidationLST'] = deepcopy(upgradeWFs['lstmkFitOnGPUIters01TrackingOnly'])
upgradeWFs['lstmkFitOnGPUIters01TrackingOnlyAlpakaValidationLST'].suffix = '_lstmkFitOnGPUIters01TrackingOnlyAlpakaValidationLST'
upgradeWFs['lstmkFitOnGPUIters01TrackingOnlyAlpakaValidationLST'].offset = 0.713
upgradeWFs['lstmkFitOnGPUIters01TrackingOnlyAlpakaValidationLST'].step3 = upgradeWFs['trackingOnly'].step3 | {
    '--procModifiers': 'alpakaValidationLST,trackingLST,seedingLST,trackingMkFitHighPtTripletStep,trackingIters01'
}

# LST and mkFit on CPU, all tracking iterations (not restricted to initialStep+highPtTripletStep), full reco
class UpgradeWorkflow_lstmkFitAllIters(UpgradeWorkflowTracking):
    def setup__(self, step, stepName, stepDict, k, properties):
        if 'Reco' in step: stepDict[stepName][k] = merge([self.step3, stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        result = (fragment=="TTbar_14TeV") and hasHarvest and ('Run4' in key)
        return result
upgradeWFs['lstmkFitOnCPUAllIters'] = UpgradeWorkflow_lstmkFitAllIters(
    steps = [
        'Reco',
        'RecoFakeHLT',
        'RecoGlobal',
        'RecoNano',
        'RecoNanoFakeHLT',
    ],
    PU = [
        'Reco',
        'RecoFakeHLT',
        'RecoGlobal',
        'RecoNano',
        'RecoNanoFakeHLT',
    ],
    suffix = '_lstmkFitOnCPUAllIters',
    offset = 0.714,
)
upgradeWFs['lstmkFitOnCPUAllIters'].step3 = {
    '--procModifiers': 'trackingLST,seedingLST,trackingMkFitHighPtTripletStep',
    '--accelerators' : 'cpu'
}

# LST and mkFit on GPU (if available), all tracking iterations (not restricted to initialStep+highPtTripletStep), full reco
upgradeWFs['lstmkFitOnGPUAllIters'] = deepcopy(upgradeWFs['lstmkFitOnCPUAllIters'])
upgradeWFs['lstmkFitOnGPUAllIters'].suffix = '_lstmkFitOnGPUAllIters'
upgradeWFs['lstmkFitOnGPUAllIters'].offset = 0.715
upgradeWFs['lstmkFitOnGPUAllIters'].step3 = {
    '--procModifiers': 'trackingLST,seedingLST,trackingMkFitHighPtTripletStep'
}

# LST and mkFit on CPU, all tracking iterations including the JetCore iteration (with pixel cluster splitting), full reco
upgradeWFs['lstmkFitOnCPUAllItersJetCore'] = deepcopy(upgradeWFs['lstmkFitOnCPUAllIters'])
upgradeWFs['lstmkFitOnCPUAllItersJetCore'].suffix = '_lstmkFitOnCPUAllItersJetCore'
upgradeWFs['lstmkFitOnCPUAllItersJetCore'].offset = 0.716
upgradeWFs['lstmkFitOnCPUAllItersJetCore'].step3 = {
    '--procModifiers': 'trackingLST,seedingLST,trackingMkFitHighPtTripletStep,jetCoreInPhase2,splitClustersInPhase2Pixel,trackingMkFitInitialStepPreSplitting',
    '--accelerators' : 'cpu'
}

# LST and mkFit on GPU (if available), all tracking iterations including the JetCore iteration (with pixel cluster splitting), full reco
upgradeWFs['lstmkFitOnGPUAllItersJetCore'] = deepcopy(upgradeWFs['lstmkFitOnCPUAllIters'])
upgradeWFs['lstmkFitOnGPUAllItersJetCore'].suffix = '_lstmkFitOnGPUAllItersJetCore'
upgradeWFs['lstmkFitOnGPUAllItersJetCore'].offset = 0.717
upgradeWFs['lstmkFitOnGPUAllItersJetCore'].step3 = {
    '--procModifiers': 'trackingLST,seedingLST,trackingMkFitHighPtTripletStep,jetCoreInPhase2,splitClustersInPhase2Pixel,trackingMkFitInitialStepPreSplitting'
}

#DeepCore seeding for JetCore iteration workflow
class UpgradeWorkflow_seedingDeepCore(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        # skip ALCA and Nano steps (but not RecoNano or HARVESTNano for Run3)
        if 'ALCA' in step or 'Nano'==step:
            stepDict[stepName][k] = None
        elif 'Reco' in step or 'HARVEST' in step: stepDict[stepName][k] = merge([{'--procModifiers': 'seedingDeepCore'}, stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        result = (fragment=="QCD_Pt_1800_2400_14" or fragment=="TTbar_14TeV" ) and any(y in key for y in ['2022','2024','2025']) and hasHarvest
        return result
upgradeWFs['seedingDeepCore'] = UpgradeWorkflow_seedingDeepCore(
    steps = [
        'Reco',
        'RecoFakeHLT',
        'HARVEST',
        'HARVESTFakeHLT',
        'RecoGlobal',
        'RecoGlobalFakeHLT',
        'HARVESTGlobal',
        'HARVESTGlobalFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
        'HARVESTNano',
        'HARVESTNanoFakeHLT',
        'Nano',
        'ALCA',
    ],
    PU = [
        'Reco',
        'RecoFakeHLT',
        'RecoGlobal',
        'RecoGlobalFakeHLT',
        'HARVESTGlobal',
        'HARVESTGlobalFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
        'HARVESTNano',
        'HARVESTNanoFakeHLT',
    ],
    suffix = '_seedingDeepCore',
    offset = 0.17,
)
# pixel digiMorphing workflows
class UpgradeWorkflow_siPixelDigiMorphing(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        if 'Reco' in step:
            stepDict[stepName][k] = merge([{'--procModifiers': 'siPixelDigiMorphing'}, stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        result = (fragment=="QCD_Pt_1800_2400_14" or fragment=="TTbar_14TeV" ) and any(y in key for y in run3_years)
        return result
upgradeWFs['siPixelDigiMorphing'] = UpgradeWorkflow_siPixelDigiMorphing(
    steps = [
        'Reco',
        'RecoFakeHLT',
        'RecoGlobal',
        'RecoGlobalFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
    ],
    PU = [
        'Reco',
        'RecoFakeHLT',
        'RecoGlobal',
        'RecoGlobalFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
    ],
    suffix = '_siPixelDigiMorphing',
    offset = 0.18,
)

# pixel GoodEdgeAlgo CPE workflows
class UpgradeWorkflow_siPixelGoodEdgeAlgo(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        if 'Reco' in step:
            stepDict[stepName][k] = merge([{'--procModifiers': 'siPixelGoodEdgeAlgo'}, stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        result = (fragment=="QCD_Pt_1800_2400_14" or fragment=="TTbar_14TeV" ) and any(y in key for y in ['2025','2026'])
        return result
upgradeWFs['siPixelGoodEdgeAlgo'] = UpgradeWorkflow_siPixelGoodEdgeAlgo(
    steps = [
        'Reco',
        'RecoFakeHLT',
        'RecoGlobal',
        'RecoGlobalFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
    ],
    PU = [
        'Reco',
        'RecoFakeHLT',
        'RecoGlobal',
        'RecoGlobalFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
    ],
    suffix = '_siPixelGoodEdgeAlgo',
    offset = 0.186,
)

#Workflow to enable displacedRegionalStep tracking iteration
class UpgradeWorkflow_displacedRegional(UpgradeWorkflowTracking):
    def setup__(self, step, stepName, stepDict, k, properties):
        if 'Reco' in step: stepDict[stepName][k] = merge([self.step3, stepDict[step][k]])
    def condition_(self, fragment, stepList, key, hasHarvest):
        return any(y in key for y in run3_years)
upgradeWFs['displacedRegional'] = UpgradeWorkflow_displacedRegional(
    steps = [
        'Reco',
        'RecoFakeHLT',
        'RecoGlobal',
        'RecoGlobalFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
    ],
    PU = [],
    suffix = '_displacedRegional',
    offset = 0.701,
)
upgradeWFs['displacedRegional'].step3 = {
    '--procModifiers': 'displacedRegionalTracking'
}

# Vector Hits workflows
class UpgradeWorkflow_vectorHits(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        stepDict[stepName][k] = merge([{'--procModifiers': 'vectorHits'}, stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        return (fragment=="TTbar_14TeV" or fragment=="SingleMuPt10Extended") and 'Run4' in key
upgradeWFs['vectorHits'] = UpgradeWorkflow_vectorHits(
    steps = [
        'RecoGlobal',
        'RecoGlobalFakeHLT',
        'HARVESTGlobal'
    ],
    PU = [
        'RecoGlobal',
        'RecoGlobalFakeHLT',
        'HARVESTGlobal'
    ],
    suffix = '_vectorHits',
    offset = 0.9,
)

# WeightedMeanFitter vertexing workflows
class UpgradeWorkflow_weightedVertex(UpgradeWorkflow):
    def __init__(self, **kwargs):
        # adapt the parameters for the UpgradeWorkflow init method
        super(UpgradeWorkflow_weightedVertex, self).__init__(
            steps = [
                'Reco',
                'RecoFakeHLT',
                'HARVEST',
                'HARVESTFakeHLT',
                'RecoGlobal',
                'RecoGlobalFakeHLT',
                'HARVESTGlobal',
                'HARVESTGlobalFakeHLT',
                'RecoNano',
                'RecoNanoFakeHLT',
                'HARVESTNano',
                'HARVESTNanoFakeHLT',
            ],
            PU = [
                'Reco',
                'RecoFakeHLT',
                'HARVEST',
                'HARVESTFakeHLT',
                'RecoGlobal',
                'RecoGlobalFakeHLT',
                'HARVESTGlobal',
                'HARVESTGlobalFakeHLT',
                'RecoNano',
                'RecoNanoFakeHLT',
                'HARVESTNano',
                'HARVESTNanoFakeHLT',
            ],
            **kwargs)

    def setup_(self, step, stepName, stepDict, k, properties):
        # temporarily remove trigger & downstream steps
        if 'Reco' in step:
            mod = {'--procModifiers': 'weightedVertexing,vertexInBlocks', '--datatier':'GEN-SIM-RECO,DQMIO',
            '--eventcontent':'RECOSIM,DQM'}
            stepDict[stepName][k] = merge([mod,self.step3, stepDict[step][k]])
        if 'HARVEST' in step:
            stepDict[stepName][k] = merge([self.step4,stepDict[step][k]])

    def condition(self, fragment, stepList, key, hasHarvest):
        # select only a subset of the workflows
        selected = (fragment == "TTbar_14TeV") and ('FS' not in key) and hasHarvest
        result =  selected and any(y in key for y in run3_years + ['Run4'])

        return result


upgradeWFs['weightedVertex'] = UpgradeWorkflow_weightedVertex(
    suffix = '_weightedVertex',
    offset = 0.278,
)

upgradeWFs['weightedVertex'].step3 = {}
upgradeWFs['weightedVertex'].step4 = {}

upgradeWFs['weightedVertexTrackingOnly'] = UpgradeWorkflow_weightedVertex(
    suffix = '_weightedVertexTrackingOnly',
    offset = 0.279,
)

upgradeWFs['weightedVertexTrackingOnly'].step3 = {
    '-s': 'RAW2DIGI,RECO:reconstruction_trackingOnly,VALIDATION:@trackingOnlyValidation,DQM:@trackingOnlyDQM',
    '--datatier':'GEN-SIM-RECO,DQMIO',
    '--eventcontent':'RECOSIM,DQM',
}

upgradeWFs['weightedVertexTrackingOnly'].step4 = {
    '-s': 'HARVESTING:@trackingOnlyValidation+@pixelTrackingOnlyDQM'
}




class UpgradeWorkflow_ticl_v5_superclustering(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        if ('Digi' in step and 'NoHLT' not in step) or ('HLTOnly' in step):
            stepDict[stepName][k] = merge([self.step2, stepDict[step][k]])
        if 'RecoGlobal' in step:
            stepDict[stepName][k] = merge([self.step3, stepDict[step][k]])
        if 'HARVESTGlobal' in step:
            stepDict[stepName][k] = merge([self.step4, stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        return (fragment=="ZEE_14" or 'Eta1p7_2p7' in fragment) and 'Run4' in key
upgradeWFs['ticl_v5_superclustering_mustache_ticl'] = UpgradeWorkflow_ticl_v5_superclustering(
    steps = [
        'HLTOnly',
        'DigiTrigger',
        'RecoGlobal',
        'HARVESTGlobal'
    ],
    PU = [
        'HLTOnly',
        'DigiTrigger',
        'RecoGlobal',
        'HARVESTGlobal'
    ],
    suffix = '_ticl_v5_mustache',
    offset = 0.204,
)
upgradeWFs['ticl_v5_superclustering_mustache_ticl'].step2 = {'--procModifiers': 'ticl_superclustering_mustache_ticl'}
upgradeWFs['ticl_v5_superclustering_mustache_ticl'].step3 = {'--procModifiers': 'ticl_superclustering_mustache_ticl'}
upgradeWFs['ticl_v5_superclustering_mustache_ticl'].step4 = {'--procModifiers': 'ticl_superclustering_mustache_ticl'}

class UpgradeWorkflow_TICLdumper(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        if 'RecoGlobal' in step:
            stepDict[stepName][k] = merge([self.step3, stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        return (fragment=="TTbar_14TeV" or 'CloseByP' in fragment or 'Eta1p7_2p7' in fragment) and 'Run4' in key

upgradeWFs['enableTICLdumper'] = UpgradeWorkflow_TICLdumper(
    steps = [
        'RecoGlobal',
    ],
    PU = [
        'RecoGlobal',
    ],
    suffix = '_enableTICLdumper',
    offset = 0.206,
)
upgradeWFs['enableTICLdumper'].step3 = {'--customise': 'Validation/TICLValidation/customiseTICLForDumper.customiseTICLForDumper'}


class UpgradeWorkflow_CPfromPU(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        if ('Digi' in step and 'NoHLT' not in step) or ('HLTOnly' in step):
            stepDict[stepName][k] = merge([self.step2, stepDict[step][k]])
        if 'RecoGlobal' in step:
            stepDict[stepName][k] = merge([self.step3, stepDict[step][k]])
        if 'HARVESTGlobal' in step:
            stepDict[stepName][k] = merge([self.step4, stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        return (fragment=="TTbar_14TeV" or 'CloseByP' in fragment or 'Eta1p7_2p7' in fragment) and 'Run4' in key

upgradeWFs['CPfromPU'] = UpgradeWorkflow_CPfromPU(
    steps = [
        'HLTOnly',
        'DigiTrigger',
        'RecoGlobal',
        'HARVESTGlobal'
    ],
    PU = [
        'HLTOnly',
        'DigiTrigger',
        'RecoGlobal',
        'HARVESTGlobal'
    ],
    suffix = '_withCPfromPU',
    offset = 0.208,
)

upgradeWFs['CPfromPU'].step2 = {'--procModifiers': 'simTrackstersFromPU'}
upgradeWFs['CPfromPU'].step3 = {'--procModifiers': 'simTrackstersFromPU'}
upgradeWFs['CPfromPU'].step4 = {'--procModifiers': 'simTrackstersFromPU'}

class UpgradeWorkflow_ticl_barrel(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        if ('Digi' in step and 'NoHLT' not in step) or ('HLTOnly' in step):      
            stepDict[stepName][k] = merge([self.step2, stepDict[step][k]])
        if 'RecoGlobal' in step:
            stepDict[stepName][k] = merge([self.step3, stepDict[step][k]])
        if 'HARVESTGlobal' in step:
            stepDict[stepName][k] = merge([self.step4, stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        return 'CloseByPGun_Barrel' in fragment and 'Run4' in key

upgradeWFs['ticl_barrel'] = UpgradeWorkflow_ticl_barrel(
    steps = [
        'HLTOnly',
        'DigiTrigger',
        'RecoGlobal',
        'HARVESTGlobal'
    ],
    PU = [
        'HLTOnly',
        'DigiTrigger',
        'RecoGlobal',
        'HARVESTGlobal'
    ], 
    suffix = '_ticl_barrel',
    offset = 0.209,
)
upgradeWFs['ticl_barrel'].step2 = {'--procModifiers': 'ticl_barrel'}
upgradeWFs['ticl_barrel'].step3 = {'--procModifiers': 'ticl_barrel'}
upgradeWFs['ticl_barrel'].step4 = {'--procModifiers': 'ticl_barrel'}

class UpgradeWorkflow_ticl_barrel_CPfromPU(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        if ('Digi' in step and 'NoHLT' not in step) or ('HLTOnly' in step):
            stepDict[stepName][k] = merge([self.step2, stepDict[step][k]])
        if 'RecoGlobal' in step:
            stepDict[stepName][k] = merge([self.step3, stepDict[step][k]])
        if 'HARVESTGlobal' in step:
            stepDict[stepName][k] = merge([self.step4, stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        return 'CloseByPGun_Barrel' in fragment and 'Run4' in key and 'PU' in key

upgradeWFs['ticl_barrel_CPfromPU'] = UpgradeWorkflow_ticl_barrel_CPfromPU(
    steps = [
        'HLTOnly',
        'DigiTrigger',
        'RecoGlobal',
        'HARVESTGlobal'
    ],
    PU = [
        'HLTOnly',
        'DigiTrigger',
        'RecoGlobal',
        'HARVESTGlobal'
    ],
    suffix = '_ticl_barrel_CPfromPU',
    offset = 0.2091,
)
upgradeWFs['ticl_barrel_CPfromPU'].step2 = {'--procModifiers': 'ticl_barrel,simTrackstersFromPU'}
upgradeWFs['ticl_barrel_CPfromPU'].step3 = {'--procModifiers': 'ticl_barrel,simTrackstersFromPU'}
upgradeWFs['ticl_barrel_CPfromPU'].step4 = {'--procModifiers': 'ticl_barrel,simTrackstersFromPU'}

class UpgradeWorkflow_ticlv5_TrackLinkingGNN(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        if ('Digi' in step and 'NoHLT' not in step) or ('HLTOnly' in step):
            stepDict[stepName][k] = merge([self.step2, stepDict[step][k]])
        if 'RecoGlobal' in step:
            stepDict[stepName][k] = merge([self.step3, stepDict[step][k]])
        if 'HARVESTGlobal' in step:
            stepDict[stepName][k] = merge([self.step4, stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        selected_fragments = ["TTbar_14TeV", "CloseByP", "Eta1p7_2p7", "ZEE_14"]
        return any(sf in fragment for sf in selected_fragments) and 'Run4' in key
    
upgradeWFs['ticlv5_TrackLinkingGNN'] = UpgradeWorkflow_ticlv5_TrackLinkingGNN(
    steps = [
        'HLTOnly',
        'DigiTrigger',
        'RecoGlobal',
        'HARVESTGlobal'
    ],
    PU = [
        'HLTOnly',
        'DigiTrigger',
        'RecoGlobal',
        'HARVESTGlobal'
    ],
    suffix = '_ticlv5_TrackLinkGNN',
    offset = 0.211,
)
upgradeWFs['ticlv5_TrackLinkingGNN'].step2 = {'--procModifiers': 'ticlv5_TrackLinkingGNN'}
upgradeWFs['ticlv5_TrackLinkingGNN'].step3 = {'--procModifiers': 'ticlv5_TrackLinkingGNN'}
upgradeWFs['ticlv5_TrackLinkingGNN'].step4 = {'--procModifiers': 'ticlv5_TrackLinkingGNN'}

# HLT and offline reconstruction with the ticl_v6 process modifier (TICLv6).
class UpgradeWorkflow_ticl_v6(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        if ('Digi' in step and 'NoHLT' not in step) or ('HLTOnly' in step):
            stepDict[stepName][k] = merge([self.step2, stepDict[step][k]])
        if 'RecoGlobal' in step:
            stepDict[stepName][k] = merge([self.step3, stepDict[step][k]])
        if 'HARVESTGlobal' in step:
            stepDict[stepName][k] = merge([self.step4, stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        selected_fragments = ["TTbar_14TeV", "CloseByP", "Eta1p7_2p7", "ZEE_14"]
        return any(sf in fragment for sf in selected_fragments) and 'Run4' in key

upgradeWFs['ticl_v6'] = UpgradeWorkflow_ticl_v6(
    steps = [
        'HLTOnly',
        'DigiTrigger',
        'RecoGlobal',
        'RecoGlobalFakeHLT',
        'HARVESTGlobal',
        'HARVESTGlobalFakeHLT',
    ],
    PU = [
        'HLTOnly',
        'DigiTrigger',
        'RecoGlobal',
        'RecoGlobalFakeHLT',
        'HARVESTGlobal',
        'HARVESTGlobalFakeHLT',
    ],
    suffix = '_ticl_v6',
    offset = 0.207,
)
upgradeWFs['ticl_v6'].step2 = {'--procModifiers': 'ticl_v6'}
upgradeWFs['ticl_v6'].step3 = {'--procModifiers': 'ticl_v6'}
upgradeWFs['ticl_v6'].step4 = {'--procModifiers': 'ticl_v6'}



class UpgradeWorkflow_enableTruth(UpgradeWorkflow):
    # The reco-to-truth association producers and their performance plots are not part of
    # the default validation, because they book 54242 monitor elements and 21.9 MiB of the
    # harvested DQM file on ten ttbar events. This workflow is where they are exercised.
    truthValidationCustomise = ('SimGeneral/TruthGraphAssociatorProducers/'
                                'customiseTruthGraphAssociators.customiseTruthBranchValidation')
    # A particle gun also books the signal folders, because its shot particles are the
    # signal. The reconstruction step of a gun sample is a separate step for this.
    truthGunValidationCustomise = ('SimGeneral/TruthGraphAssociatorProducers/'
                                   'customiseTruthGraphAssociators.customiseTruthBranchValidationGun')
    gunExtra = 'Gun'

    def init(self, stepDict):
        super(UpgradeWorkflow_enableTruth, self).init(stepDict)
        stepDict[self.getStepName('RecoGlobal', self.gunExtra)] = {}
        stepDict[self.getStepNamePU('RecoGlobal', self.gunExtra)] = {}

    def gunStep(self, stepDictEntry):
        gun = deepcopy(stepDictEntry)
        gun['--customise'] = gun['--customise'].replace(self.truthValidationCustomise,
                                                        self.truthGunValidationCustomise)
        return gun

    def setup_(self, step, stepName, stepDict, k, properties):
        # The modifier goes to the GenSim, RecoGlobal and HARVESTGlobal steps. The graph
        # validators run in the RecoGlobal VALIDATION and their harvesting in
        # HARVESTGlobal (step4), so the modifier must reach the harvesting step too.
        if 'GenSim' in step or 'RecoGlobal' in step or 'HARVESTGlobal' in step:
            stepDict[stepName][k] = deepcopy(stepDict[step][k])

            if '--procModifiers' in stepDict[stepName][k]:
                stepDict[stepName][k]['--procModifiers'] += ',enableTruth'
            else:
                stepDict[stepName][k]['--procModifiers'] = 'enableTruth'

            # The customise books and fills the association plots in RecoGlobal and turns
            # them into ratios in HARVESTGlobal.
            if 'RecoGlobal' in step or 'HARVESTGlobal' in step:
                if '--customise' in stepDict[stepName][k]:
                    stepDict[stepName][k]['--customise'] += ',' + self.truthValidationCustomise
                else:
                    stepDict[stepName][k]['--customise'] = self.truthValidationCustomise

            if step == 'RecoGlobal':
                stepDict[self.getStepName(step, self.gunExtra)][k] = self.gunStep(stepDict[stepName][k])

    def setupPU_(self, step, stepName, stepDict, k, properties):
        if step == 'RecoGlobal' and stepDict[stepName].get(k) is not None:
            stepDict[self.getStepNamePU(step, self.gunExtra)][k] = self.gunStep(stepDict[stepName][k])

    def condition(self, fragment, stepList, key, hasHarvest):
        return 'Run4' in key

    def workflow_(self, workflows, num, fragment, stepList, key):
        from PhysicsTools.TruthInfo.truthGraphSelections import templateForFragment
        if templateForFragment(fragment)[0] == 'gun':
            reco = (self.getStepName('RecoGlobal') + '_', self.getStepNamePU('RecoGlobal') + '_')
            gunReco = (self.getStepName('RecoGlobal', self.gunExtra) + '_',
                       self.getStepNamePU('RecoGlobal', self.gunExtra) + '_')
            stepList = [s.replace(reco[0], gunReco[0]).replace(reco[1], gunReco[1]) for s in stepList]
        super(UpgradeWorkflow_enableTruth, self).workflow_(workflows, num, fragment, stepList, key)


upgradeWFs['enableTruth'] = UpgradeWorkflow_enableTruth(
    steps = [
        'GenSim',
        'GenSimHLBeamSpot',
        'GenSimHLBeamSpot14',
        'GenSimHLBeamSpotCloseBy',
        'RecoGlobal',
        'HARVESTGlobal',
    ],
    PU = [
        'GenSim',
        'GenSimHLBeamSpot',
        'GenSimHLBeamSpot14',
        'GenSimHLBeamSpotCloseBy',
        'RecoGlobal',
        'HARVESTGlobal',
    ],
    suffix = '_enableTruth',
    offset = 0.88,
)

# L3 Tracker Muon Outside-In reconstruction first
class UpgradeWorkflow_phase2L3MuonsOIFirst(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        if ('Digi' in step and 'NoHLT' not in step) or ('HLTOnly' in step):
            stepDict[stepName][k] = merge([self.step2, stepDict[step][k]])
        if 'RecoGlobal' in step:
            stepDict[stepName][k] = merge([self.step3, stepDict[step][k]])
        if 'HARVESTGlobal' in step:
            stepDict[stepName][k] = merge([self.step4, stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        return (fragment=="ZMM_14" or 'SingleMu' in fragment or 'TTbar_14' in fragment) and 'Run4' in key

upgradeWFs['phase2L3MuonsOIFirst'] = UpgradeWorkflow_phase2L3MuonsOIFirst(
    steps = [
        'HLTOnly',
        'DigiTrigger',
        'RecoGlobal',
        'HARVESTGlobal'
    ],
    PU = [
        'HLTOnly',
        'DigiTrigger',
        'RecoGlobal',
        'HARVESTGlobal'
    ],
    suffix = '_phase2L3MuonsOIFirst',
    offset = 0.778,
)
upgradeWFs['phase2L3MuonsOIFirst'].step2 = {'-s':'DIGI:pdigi_valid,L1TrackTrigger,L1,L1P2GT,DIGI2RAW,HLT:@relvalRun4,NANO:@MUHLT',
                                            '--datatier':'GEN-SIM-DIGI-RAW,NANOAODSIM',
                                            '--eventcontent':'FEVTDEBUGHLT,NANOAODSIM',
                                            '--procModifiers':'phase2L3MuonsOIFirst'}
upgradeWFs['phase2L3MuonsOIFirst'].step3 = {'--procModifiers':'phase2L3MuonsOIFirst'}
upgradeWFs['phase2L3MuonsOIFirst'].step4 = {'--procModifiers':'phase2L3MuonsOIFirst'}

# L3 Tracker Muon single-iteration Inside-Out reconstruction seeded by Pixel Tracks selected with L1Tk Muons
upgradeWFs['phase2MuonPixelTracksSelector'] = deepcopy(upgradeWFs['phase2L3MuonsOIFirst'])
upgradeWFs['phase2MuonPixelTracksSelector'].suffix = '_phase2MuonPixelTracksSelector'
upgradeWFs['phase2MuonPixelTracksSelector'].offset = 0.7781
upgradeWFs['phase2MuonPixelTracksSelector'].step2['--procModifiers'] = 'phase2MuonPixelTracksSelector'
upgradeWFs['phase2MuonPixelTracksSelector'].step3 = {'--procModifiers':'phase2MuonPixelTracksSelector'}
upgradeWFs['phase2MuonPixelTracksSelector'].step4 = {'--procModifiers':'phase2MuonPixelTracksSelector'}

# L3 Tracker Muon single-iteration Inside-Out reconstruction seeded by LST seeds selected with L1Tk Muons
upgradeWFs['phase2MuonSeedsSelector'] = deepcopy(upgradeWFs['phase2L3MuonsOIFirst'])
upgradeWFs['phase2MuonSeedsSelector'].suffix = '_phase2MuonSeedsSelector'
upgradeWFs['phase2MuonSeedsSelector'].offset = 0.7782
upgradeWFs['phase2MuonSeedsSelector'].step2['--procModifiers'] = 'phase2MuonSeedsSelector'
upgradeWFs['phase2MuonSeedsSelector'].step3 = {'--procModifiers':'phase2MuonSeedsSelector'}
upgradeWFs['phase2MuonSeedsSelector'].step4 = {'--procModifiers':'phase2MuonSeedsSelector'}

# Track DNN workflows
class UpgradeWorkflow_trackdnn(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        stepDict[stepName][k] = merge([{'--procModifiers': 'trackdnn'}, stepDict[step][k]])

    def condition(self, fragment, stepList, key, hasHarvest):
        return fragment=="TTbar_14TeV" and '2022' in key
upgradeWFs['trackdnn'] = UpgradeWorkflow_trackdnn(
    steps = [
        'Reco',
        'RecoFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
    ],
    PU = [
        'Reco',
        'RecoFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
    ],
    suffix = '_trackdnn',
    offset = 0.91,
)


# MLPF workflows
class UpgradeWorkflow_mlpf(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        if 'Reco' in step:
            stepDict[stepName][k] = merge([self.step3, stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        return (
            (fragment == "TTbar_14TeV" or fragment == "QCD_FlatPt_15_3000HS_14")
            and ("Run4" in key or "2025" in key or "2026" in key)
        )

upgradeWFs['mlpf'] = UpgradeWorkflow_mlpf(
    steps = [
        'Reco',
        'RecoFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
        'RecoGlobal'
    ],
    PU = [
        'Reco',
        'RecoFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
        'RecoGlobal'
    ],
    suffix = '_mlpf',
    offset = 0.13,
)
upgradeWFs['mlpf'].step3 = {
    '--datatier': 'GEN-SIM-RECO,RECOSIM,MINIAODSIM,NANOAODSIM,DQMIO',
    '--eventcontent': 'FEVTDEBUGHLT,RECOSIM,MINIAODSIM,NANOEDMAODSIM,DQM',
    '--procModifiers': 'mlpf'
}


# ECAL DeepSC clustering studies workflow
class UpgradeWorkflow_ecalclustering(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        if 'Reco' in step:
            stepDict[stepName][k] = merge([self.step3, stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        return (fragment=="ZEE_14" or fragment=="TTbar_14TeV" or fragment=="WprimeTolNu_M3000_13TeV_pythia8"
            or fragment=="DisplacedSUSY_stopToBottom_M_300_1000mm_13" or fragment=="RunEGamma2018D" )

upgradeWFs['ecalDeepSC'] = UpgradeWorkflow_ecalclustering(
    steps = [
        'Reco',
        'RecoFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
    ],
    PU = [
        'Reco',
        'RecoFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
    ],
    suffix = '_ecalDeepSC',
    offset = 0.19,
)
upgradeWFs['ecalDeepSC'].step3 = {
    '--datatier': 'RECOSIM,MINIAODSIM,NANOAODSIM,DQMIO',
    '--eventcontent': 'RECOSIM,MINIAODSIM,NANOEDMAODSIM,DQM',
    '--procModifiers': 'ecal_deepsc'
}


# photonDRN workflows
class UpgradeWorkflow_photonDRN(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        if 'Reco' in step:
            stepDict[stepName][k] = merge([self.step3, stepDict[step][k]])

    def condition(self, fragment, stepList, key, hasHarvest):
        return '2018' in key and 'SingleGamma' in fragment

upgradeWFs['photonDRN'] = UpgradeWorkflow_photonDRN(
    steps = [
        'RecoFakeHLT',
        'RecoNanoFakeHLT',
    ],
    PU = [
        'RecoFakeHLT',
        'RecoNanoFakeHLT',
    ],
    suffix = '_photonDRN',
    offset = 0.31,
)
upgradeWFs['photonDRN'].step3 = {
    '--procModifiers': 'enableSonicTriton,photonDRN'
}

# workflows with a displaced vertex
class UpgradeWorkflow_displacedVertex(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        if 'Gen' in step:
            stepDict[stepName][k] = merge([{'--beamspot': 'Displaced'}, stepDict[step][k]])

    def condition(self, fragment, stepList, key, hasHarvest):
        return any(x in fragment for x in ('SingleElectron', 'SingleGamma'))

upgradeWFs['displacedVertex'] = UpgradeWorkflow_displacedVertex(
    steps = [
        'GenSim',
        'GenSimHLBeamSpot',
    ],
    PU = [
        'GenSim',
        'GenSimHLBeamSpot',
    ],
    suffix = '_displacedVertex',
    offset = 0.82
)

# Patatrack workflows (NoPU and PU):
#   - TTbar_14, ZMM_14", ZEE_14, ZTT_14, NuGun, SingleMu, QCD_Pt15To7000_Flat for
#       > 2022, 2023, 2024, 2025, 2026 and Run4 conditions, TTbar
#   - Hydjet for HI conditions
class PatatrackWorkflow(UpgradeWorkflow):
    def __init__(self, digi = {}, reco = {}, mini = {}, harvest = {}, **kwargs):
        # adapt the parameters for the UpgradeWorkflow init method
        super(PatatrackWorkflow, self).__init__(
            steps = [
                'Digi',
                'HLTOnly',
                'DigiTrigger',
                'Reco',
                'RecoFakeHLT',
                'HARVEST',
                'HARVESTFakeHLT',
                'RecoGlobal',
                'RecoGlobalFakeHLT',
                'HARVESTGlobal',
                'HARVESTGlobalFakeHLT',
                'RecoNano',
                'RecoNanoFakeHLT',
                'HARVESTNano',
                'HARVESTNanoFakeHLT',
                'MiniAOD',
                'Nano',
                'ALCA',
                'ALCAPhase2'
            ],
            PU = [
                'Digi',
                'HLTOnly',
                'DigiTrigger',
                'Reco',
                'RecoFakeHLT',
                'HARVEST',
                'HARVESTFakeHLT',
                'RecoGlobal',
                'RecoGlobalFakeHLT',
                'HARVESTGlobal',
                'HARVESTGlobalFakeHLT',
                'RecoNano',
                'RecoNanoFakeHLT',
                'HARVESTNano',
                'HARVESTNanoFakeHLT',
                'MiniAOD',
                'Nano',
                'ALCA',
                'ALCAPhase2'
            ],
            **kwargs)
        self.__digi = digi
        self.__reco = reco
        if 'DQM' in self.__reco:
            self.__reco.update({
                '--datatier':     'GEN-SIM-RECO,DQMIO',
                '--eventcontent': 'RECOSIM,DQM'
            })
        self.__mini = mini
        self.__harvest = harvest

    years = run3_years + ['Run4']
    fragments = ["TTbar_14","ZMM_14","ZEE_14","ZTT_14","NuGun","SingleMu","QCD_Pt15To7000_Flat"]

    def condition(self, fragment, stepList, key, hasHarvest):
        # select only a subset of the workflows
        selected = (
            (any(y in key for y in self.years) and ('FS' not in key) and any( f in fragment for f in self.fragments)) or
            (('HI' in key) and ('Hydjet' in fragment) and ("PixelOnly" in self.suffix) )
        )
        result = selected and hasHarvest

        return result

    def setup_(self, step, stepName, stepDict, k, properties):
        # skip ALCA and Nano steps (but not RecoNano or HARVESTNano for Run3)
        if 'ALCA' in step or 'Nano'==step:
            stepDict[stepName][k] = None
        elif ('Digi' in step and "NoHLT" not in step) or 'HLTOnly' in step:
            if self.__digi is None:
              stepDict[stepName][k] = None
            else:
              stepDict[stepName][k] = merge([self.__digi, stepDict[step][k]])
        elif 'Reco' in step:
            if self.__reco is None:
              stepDict[stepName][k] = None
            else:
              stepDict[stepName][k] = merge([self.__reco, stepDict[step][k]])
            if 'Phase2' in stepDict[stepName][k]['--era']:
                if 'DQM:@standardDQM+@ExtraHLT' in stepDict[stepName][k]['-s']:
                    stepDict[stepName][k]['-s'] = stepDict[stepName][k]['-s'].replace('DQM:@standardDQM+@ExtraHLT','DQM:@phase2')
                if 'VALIDATION:@standardValidation' in stepDict[stepName][k]['-s']:
                    stepDict[stepName][k]['-s'] = stepDict[stepName][k]['-s'].replace('VALIDATION:@standardValidation','VALIDATION:@phase2Validation')


        elif 'MiniAOD' in step:
            if self.__mini is None:
              stepDict[stepName][k] = None
            else:
              stepDict[stepName][k] = merge([self.__mini, stepDict[step][k]])
        elif 'HARVEST' in step:
            if self.__harvest is None:
              stepDict[stepName][k] = None
            else:
              stepDict[stepName][k] = merge([self.__harvest, stepDict[step][k]])

###############################################################################################################
### Calorimeter-only reco
### these are not technically Patarack workflows but for
### the moment we can still leverage on the PatatrackWorkflow
### constructor for simplicity

# ECAL-only workflow running on CPU
#  - HLT on CPU
#  - ECAL-only reconstruction on CPU, with DQM and validation
#  - harvesting
upgradeWFs['ECALOnlyCPU'] = PatatrackWorkflow(
    digi = {
        # the HLT menu is already set up for using GPUs if available and if the "gpu" modifier is enabled
    },
    reco = {
        '-s': 'RAW2DIGI:RawToDigi_ecalOnly,RECO:reconstruction_ecalOnly,VALIDATION:@ecalOnlyValidation,DQM:@ecalOnly',
    },
    harvest = {
        '-s': 'HARVESTING:@ecalOnlyValidation+@ecal'
    },
    suffix = 'ECALOnlyCPU',
    offset = 0.511,
)

# HCAL-only workflow running on CPU
#  - HLT on CPU
#  - HCAL-only reconstruction on CPU, with DQM and validation
#  - harvesting
upgradeWFs['HCALOnlyCPU'] = PatatrackWorkflow(
    digi = {
        # the HLT menu is already set up for using GPUs if available and if the "gpu" modifier is enabled
    },
    reco = {
        '-s': 'RAW2DIGI:RawToDigi_hcalOnly,RECO:reconstruction_hcalOnly,VALIDATION:@hcalOnlyValidation,DQM:@hcalOnly+@hcal2Only',
    },
    harvest = {
        '-s': 'HARVESTING:@hcalOnlyValidation+@hcalOnly+@hcal2Only'
    },
    suffix = 'HCALOnlyCPU',
    offset = 0.521,
)

# HGCal-only local reconstruction and validation, without general tracking
#  - Phase-2 only (HGCal does not exist in Run3)
#  - RAW2DIGI + HGCal-only reconstruction, with DQM and validation
#  - harvesting
class UpgradeWorkflow_HGCalOnly(PatatrackWorkflow):
    def condition(self, fragment, stepList, key, hasHarvest):
        return ('Run4' in key) and (fragment == "TTbar_14TeV") and hasHarvest

upgradeWFs['HGCalOnly'] = UpgradeWorkflow_HGCalOnly(
    digi = {
        # nothing special needed for the HGCal-only reconstruction
    },
    reco = {
        '-s': 'RAW2DIGI:RawToDigi,RECO:reconstruction_hgcalOnly,VALIDATION:@HGCalOnlyValidation',
        '--customise': 'Validation/Configuration/customiseHGCalOnly.customiseHGCalOnly',
    },
    harvest = {
        '-s': 'HARVESTING:@HGCalOnlyValidation'
    },
    suffix = 'HGCalOnly',
    offset = 0.531,
)

# HGCal-only workflow with the ticl_v6 process modifier (TICLv6)
#  - HLT with ticl_v6
#  - RAW2DIGI + HGCal-only reconstruction with ticl_v6, with DQM and validation
#  - harvesting
upgradeWFs['HGCalOnlyTICLv6'] = UpgradeWorkflow_HGCalOnly(
    digi = {
        '--procModifiers': 'ticl_v6',
    },
    reco = {
        '-s': 'RAW2DIGI:RawToDigi,RECO:reconstruction_hgcalOnly,VALIDATION:@HGCalOnlyValidation',
        '--procModifiers': 'ticl_v6',
        '--customise': 'Validation/Configuration/customiseHGCalOnly.customiseHGCalOnly',
    },
    harvest = {
        '-s': 'HARVESTING:@HGCalOnlyValidation',
        '--procModifiers': 'ticl_v6',
    },
    suffix = 'HGCalOnlyTICLv6',
    offset = 0.532,
)

###############################################################################################################
### Alpaka workflows
###

# ECAL-only workflow running on CPU or GPU with Alpaka code
#  - HLT with Alpaka
#  - ECAL-only reconstruction with Alpaka, with DQM and validation
#  - harvesting
upgradeWFs['PatatrackECALOnlyAlpaka'] = PatatrackWorkflow(
    digi = {
        # customize the ECAL Local Reco part of the HLT menu for Alpaka
        '--customise' : 'HeterogeneousCore/AlpakaServices/customiseAlpakaServiceMemoryFilling.customiseAlpakaServiceMemoryFilling',
    },
    reco = {
        '-s': 'RAW2DIGI:RawToDigi_ecalOnly,RECO:reconstruction_ecalOnly,VALIDATION:@ecalOnlyValidation,DQM:@ecalOnly+@hltGPUvsCPU',
        '--procModifiers': 'alpaka',
        '--customise' : 'HeterogeneousCore/AlpakaServices/customiseAlpakaServiceMemoryFilling.customiseAlpakaServiceMemoryFilling',
    },
    harvest = {
        '-s': 'HARVESTING:@ecalOnlyValidation+@ecal+@hltGPUvsCPU'
    },
    suffix = 'Patatrack_ECALOnlyAlpaka',
    offset = 0.412,
)

# ECAL-only workflow running on CPU or GPU with Alpaka code
#  - HLT with Alpaka
#  - ECAL-only reconstruction with Alpaka on both CPU and GPU, with DQM and validation for GPU-vs-CPU comparisons
#  - harvesting
upgradeWFs['PatatrackECALOnlyAlpakaValidation'] = PatatrackWorkflow(
    digi = {
        # customize the ECAL Local Reco part of the HLT menu for Alpaka
        '--procModifiers': 'alpaka',
        '--customise' : 'HeterogeneousCore/AlpakaServices/customiseAlpakaServiceMemoryFilling.customiseAlpakaServiceMemoryFilling',
    },
    reco = {
        '-s': 'RAW2DIGI:RawToDigi_ecalOnly,RECO:reconstruction_ecalOnly,VALIDATION:@ecalOnlyValidation,DQM:@ecalOnly+@hltGPUvsCPU',
        '--procModifiers': 'alpakaValidation',
        '--customise' : 'HeterogeneousCore/AlpakaServices/customiseAlpakaServiceMemoryFilling.customiseAlpakaServiceMemoryFilling',
    },
    harvest = {
        '-s': 'HARVESTING:@ecalOnlyValidation+@ecal+@hltGPUvsCPU'
    },
    suffix = 'Patatrack_ECALOnlyAlpakaValidation',
    offset = 0.413,
)

# HCAL-PF Only workflow running HCAL local reco on GPU and PF with Alpaka with DQM and Validation
# - HLT-alpaka
# - HCAL-only reconstruction using Alpaka with DQM and Validation
upgradeWFs['PatatrackHCALOnlyAlpakaValidation'] = PatatrackWorkflow(
    digi = { 
        '--customise' : 'HeterogeneousCore/AlpakaServices/customiseAlpakaServiceMemoryFilling.customiseAlpakaServiceMemoryFilling',
    },
    reco = {
        '-s': 'RAW2DIGI:RawToDigi_hcalOnly,RECO:reconstruction_hcalOnly,VALIDATION:@hcalOnlyValidation,DQM:@hcalOnly+@hcal2Only+@hltGPUvsCPU',
        '--procModifiers': 'alpaka',
        '--customise' : 'HeterogeneousCore/AlpakaServices/customiseAlpakaServiceMemoryFilling.customiseAlpakaServiceMemoryFilling',
    },
    harvest = {
        '-s': 'HARVESTING:@hcalOnlyValidation+@hltGPUvsCPU'
    },
    suffix = 'Patatrack_HCALOnlyAlpaka_Validation',
    offset = 0.422,
)

# HCAL-PF Only workflow running HCAL local reco and PF with Alpaka with cluster level-validation
# - HLT-alpaka
# - HCAL-only reconstruction using GPU and Alpaka with DQM and Validation for PF Alpaka vs CPU comparisons
upgradeWFs['PatatrackHCALOnlyGPUandAlpakaValidation'] = PatatrackWorkflow(
    digi = {
        '--customise' : 'HeterogeneousCore/AlpakaServices/customiseAlpakaServiceMemoryFilling.customiseAlpakaServiceMemoryFilling',
    },
    reco = {
        '-s': 'RAW2DIGI:RawToDigi_hcalOnly,RECO:reconstruction_hcalOnlyLegacy+reconstruction_hcalOnly,VALIDATION:@hcalOnlyValidation,DQM:@hcalOnly+@hcal2Only+hcalOnlyOfflineSourceSequenceAlpaka+@hltGPUvsCPU+@gpuvsCPU',
        '--procModifiers': 'alpaka',
        '--customise' : 'HeterogeneousCore/AlpakaServices/customiseAlpakaServiceMemoryFilling.customiseAlpakaServiceMemoryFilling',
    },
    harvest = {
        '-s': 'HARVESTING:@hcalOnlyValidation+@hltGPUvsCPU+@gpuvsCPU'
    },
    suffix = 'Patatrack_HCALOnlyGPUandAlpaka_Validation',
    offset = 0.423,
)

# HCAL-PF Only workflow running HCAL local reco on CPU and PF with Alpaka slimmed for benchmarking
# - HLT-alpaka
# - HCAL-only reconstruction using Alpaka
upgradeWFs['PatatrackHCALOnlyAlpakaProfiling'] = PatatrackWorkflow(
    digi = {
    },
    reco = {
        '-s': 'RAW2DIGI:RawToDigi_hcalOnly,RECO:reconstruction_hcalOnly',
        '--procModifiers': 'alpaka'
    },
    harvest = None,
    suffix = 'Patatrack_HCALOnlyAlpaka_Profiling',
    offset = 0.424,
)

# Workflow running the Pixel quadruplets, ECAL and HCAL reconstruction on GPU (optional), PF using Alpaka, together with the full offline reconstruction on CPU
#  - HLT on GPU (optional)
#  - reconstruction on Alpaka, with DQM and validation
#  - harvesting
upgradeWFs['PatatrackFullRecoAlpaka'] = PatatrackWorkflow(
    digi = {
        '--customise' : 'HeterogeneousCore/AlpakaServices/customiseAlpakaServiceMemoryFilling.customiseAlpakaServiceMemoryFilling',
    },
    reco = {
        # skip the @pixelTrackingOnlyValidation which cannot run together with the full reconstruction
        '-s': 'RAW2DIGI:RawToDigi+RawToDigi_pixelOnly,L1Reco,RECO:reconstruction+reconstruction_pixelTrackingOnly,RECOSIM,PAT,VALIDATION:@standardValidation+@miniAODValidation,DQM:@standardDQM+@ExtraHLT+@miniAODDQM+@pixelTrackingOnlyDQM+@hltGPUvsCPU',
        '--procModifiers': 'alpaka',
        '--customise' : 'HeterogeneousCore/AlpakaServices/customiseAlpakaServiceMemoryFilling.customiseAlpakaServiceMemoryFilling',
    },
    harvest = {
        # skip the @pixelTrackingOnlyDQM harvesting
    },
    suffix = 'Patatrack_FullRecoAlpaka',
    offset = 0.492,
)

# Workflow running the Pixel triplets, ECAL and HCAL reconstruction on GPU (optional), PF using Alpaka, together with the full offline reconstruction on CPU
#  - HLT on GPU (optional)
#  - reconstruction on Alpaka, with DQM and validation
#  - harvesting

upgradeWFs['PatatrackFullRecoAlpaka'] = PatatrackWorkflow(
    digi = {
        '--customise' : 'HeterogeneousCore/AlpakaServices/customiseAlpakaServiceMemoryFilling.customiseAlpakaServiceMemoryFilling',
    },
    reco = {
        # skip the @pixelTrackingOnlyValidation which cannot run together with the full reconstruction
        '-s': 'RAW2DIGI:RawToDigi+RawToDigi_pixelOnly,L1Reco,RECO:reconstruction+reconstruction_pixelTrackingOnly,RECOSIM,PAT,VALIDATION:@standardValidation+@miniAODValidation,DQM:@standardDQM+@ExtraHLT+@miniAODDQM+@pixelTrackingOnlyDQM+@hltGPUvsCPU',
        '--procModifiers': 'alpaka',
        '--customise' : 'RecoTracker/Configuration/customizePixelTracksForTriplets.customizePixelTracksForTriplets,HeterogeneousCore/AlpakaServices/customiseAlpakaServiceMemoryFilling.customiseAlpakaServiceMemoryFilling',
    },
    harvest = {
        # skip the @pixelTrackingOnlyDQM harvesting
    },
    suffix = 'Patatrack_FullRecoAlpakaTriplets',
    offset = 0.496,
)

# Pixel-only quadruplets workflow running on GPU (optional)
#  - Pixel-only reconstruction with Alpaka, with DQM and validation
#  - harvesting

upgradeWFs['PatatrackPixelOnlyAlpaka'] = PatatrackWorkflow(
    digi = {
        '--procModifiers': 'alpaka', 
        '--customise' : 'HeterogeneousCore/AlpakaServices/customiseAlpakaServiceMemoryFilling.customiseAlpakaServiceMemoryFilling',
    },
    reco = {
        '-s': 'RAW2DIGI:RawToDigi_pixelOnly,RECO:reconstruction_pixelTrackingOnly,VALIDATION:@pixelTrackingOnlyValidation,DQM:@pixelTrackingOnlyDQM+@hltGPUvsCPU',
        '--procModifiers': 'alpaka',
        '--customise' : 'HeterogeneousCore/AlpakaServices/customiseAlpakaServiceMemoryFilling.customiseAlpakaServiceMemoryFilling',
    },
    harvest = {
        '-s': 'HARVESTING:@trackingOnlyValidation+@pixelTrackingOnlyDQM+@hltGPUvsCPU'
    },
    suffix = 'Patatrack_PixelOnlyAlpaka',
    offset = 0.402,
)


# Pixel-only quadruplets with CA Extension workflow running on GPU (optional)
#  - Pixel-only with CA Extension reconstruction with Alpaka, with DQM and validation
#  - harvesting

upgradeWFs['PatatrackPixelOnlyAlpakaCAExtension'] = PatatrackWorkflow(
    digi = {
        '--procModifiers': 'alpaka,phase2CAExtension',
        '--customise' : 'HeterogeneousCore/AlpakaServices/customiseAlpakaServiceMemoryFilling.customiseAlpakaServiceMemoryFilling',
    },
    reco = {
        '-s': 'RAW2DIGI:RawToDigi_pixelOnly,RECO:reconstruction_pixelTrackingOnly,VALIDATION:@pixelTrackingOnlyValidation,DQM:@pixelTrackingOnlyDQM',
        '--procModifiers': 'alpaka,phase2CAExtension',
        '--customise' : 'HeterogeneousCore/AlpakaServices/customiseAlpakaServiceMemoryFilling.customiseAlpakaServiceMemoryFilling',
    },
    harvest = {
        '-s': 'HARVESTING:@trackingOnlyValidation+@pixelTrackingOnlyDQM'
    },
    suffix = 'Patatrack_PixelOnlyAlpakaCAExtension',
    offset = 0.4021,
)

# Pixel-only quadruplets with CA Extension and recHit masking workflow running on GPU (optional)
#  - Pixel-only with CA Extension and recHit masking reconstruction with Alpaka, with DQM and validation
#  - harvesting

upgradeWFs['PatatrackPixelOnlyAlpakaCAExtensionMask'] = PatatrackWorkflow(
    digi = {
        '--procModifiers': 'alpaka,phase2CAExtension,caTwoIterations',
        '--customise' : 'HeterogeneousCore/AlpakaServices/customiseAlpakaServiceMemoryFilling.customiseAlpakaServiceMemoryFilling',
    },
    reco = {
        '-s': 'RAW2DIGI:RawToDigi_pixelOnly,RECO:reconstruction_pixelTrackingOnly,VALIDATION:@pixelTrackingOnlyValidation,DQM:@pixelTrackingOnlyDQM',
        '--procModifiers': 'alpaka,phase2CAExtension,caTwoIterations',
        '--customise' : 'HeterogeneousCore/AlpakaServices/customiseAlpakaServiceMemoryFilling.customiseAlpakaServiceMemoryFilling',
    },
    harvest = {
        '-s': 'HARVESTING:@trackingOnlyValidation+@pixelTrackingOnlyDQM'
    },
    suffix = 'Patatrack_PixelOnlyAlpakaCAExtensionMask',
    offset = 0.4022,
)

# Pixel-only quadruplets workflow running on GPU (optional)
#  - Pixel-only reconstruction with Alpaka, with standard and CPUvsGPU DQM and validation
#  - harvesting for CPUvsGPU validation

upgradeWFs['PatatrackPixelOnlyAlpakaValidation'] = PatatrackWorkflow(
    digi = {
        '--procModifiers': 'alpaka', 
        '--customise' : 'HeterogeneousCore/AlpakaServices/customiseAlpakaServiceMemoryFilling.customiseAlpakaServiceMemoryFilling',
    },
    reco = {
        '-s': 'RAW2DIGI:RawToDigi_pixelOnly,RECO:reconstruction_pixelTrackingOnly,VALIDATION:@pixelTrackingOnlyValidation,DQM:@pixelTrackingOnlyDQM+@hltGPUvsCPU',
        '--procModifiers': 'alpakaValidation',
        '--customise' : 'HeterogeneousCore/AlpakaServices/customiseAlpakaServiceMemoryFilling.customiseAlpakaServiceMemoryFilling',
    },
    harvest = {
        '-s': 'HARVESTING:@trackingOnlyValidation+@pixelTrackingOnlyDQM+@hltGPUvsCPU',
        '--procModifiers': 'alpakaValidation',
    },
    suffix = 'Patatrack_PixelOnlyAlpaka_Validation',
    offset = 0.403,
)

# Pixel-only quadruplets workflow running on CPU or GPU, trimmed down for benchmarking

upgradeWFs['PatatrackPixelOnlyAlpakaProfiling'] = PatatrackWorkflow(
    digi = {
        '--procModifiers': 'alpaka', 
    },
    reco = {
        '-s': 'RAW2DIGI:RawToDigi_pixelOnly,RECO:reconstruction_pixelTrackingOnly',
        '--procModifiers': 'alpaka',
        '--customise' : 'RecoTracker/Configuration/customizePixelOnlyForProfiling.customizePixelOnlyForProfilingGPUOnly'
    },
    harvest = None,
    suffix = 'Patatrack_PixelOnlyAlpaka_Profiling',
    offset = 0.404,
)


# The CA extended to outer-tracker vector hits (phase2CAVectorHits) is Phase-2 only: its workflows exist for Run4 alone
class PatatrackWorkflowRun4(PatatrackWorkflow):
    def condition(self, fragment, stepList, key, hasHarvest):
        return ('Run4' in key) and super().condition(fragment, stepList, key, hasHarvest)

# Pixel-only workflow running the Phase-2 pixel CA extended to outer-tracker vector hits on GPU (optional)
#  - Pixel-only reconstruction with Alpaka, with standard and CPUvsGPU DQM and validation
#  - harvesting for CPUvsGPU validation

upgradeWFs['PatatrackPixelOnlyCAVectorHitsAlpaka'] = PatatrackWorkflowRun4(
    digi = {
        '--procModifiers': 'alpaka,phase2CAVectorHits',
        '--customise' : 'HeterogeneousCore/AlpakaServices/customiseAlpakaServiceMemoryFilling.customiseAlpakaServiceMemoryFilling',
    },
    reco = {
        '-s': 'RAW2DIGI:RawToDigi_pixelOnly,RECO:reconstruction_pixelTrackingOnly,VALIDATION:@pixelTrackingOnlyValidation,DQM:@pixelTrackingOnlyDQM+@hltGPUvsCPU',
        '--procModifiers': 'alpaka,phase2CAVectorHits',
        '--customise' : 'HeterogeneousCore/AlpakaServices/customiseAlpakaServiceMemoryFilling.customiseAlpakaServiceMemoryFilling'
    },
    harvest = {
        '-s': 'HARVESTING:@trackingOnlyValidation+@pixelTrackingOnlyDQM+@hltGPUvsCPU',
        '--procModifiers': 'phase2CAVectorHits',
    },
    suffix = 'Patatrack_PixelOnlyCAVectorHitsAlpaka',
    offset = 0.406,
)

# Pixel-only CA-with-vector-hits workflow running on GPU (optional), alpakaValidation variant
#  - Pixel-only reconstruction with Alpaka, with standard and CPUvsGPU DQM and validation
#  - harvesting for CPUvsGPU validation

upgradeWFs['PatatrackPixelOnlyCAVectorHitsAlpakaValidation'] = PatatrackWorkflowRun4(
    digi = { 
        '--procModifiers': 'alpaka,phase2CAVectorHits',
        '--customise' : 'HeterogeneousCore/AlpakaServices/customiseAlpakaServiceMemoryFilling.customiseAlpakaServiceMemoryFilling',
    },
    reco = {
        '-s': 'RAW2DIGI:RawToDigi_pixelOnly,RECO:reconstruction_pixelTrackingOnly,VALIDATION:@pixelTrackingOnlyValidation,DQM:@pixelTrackingOnlyDQM+@hltGPUvsCPU',
        '--procModifiers': 'alpakaValidation,phase2CAVectorHits',
        '--customise' : 'HeterogeneousCore/AlpakaServices/customiseAlpakaServiceMemoryFilling.customiseAlpakaServiceMemoryFilling'
    },
    harvest = {
        '-s': 'HARVESTING:@trackingOnlyValidation+@pixelTrackingOnlyDQM+@hltGPUvsCPU',
        '--procModifiers': 'alpakaValidation,phase2CAVectorHits',
    },
    suffix = 'Patatrack_PixelOnlyCAVectorHitsAlpaka_Validation',
    offset = 0.407,
)

upgradeWFs['PatatrackPixelOnlyCAVectorHitsAlpakaProfiling'] = PatatrackWorkflowRun4(
    digi = { 
        '--procModifiers': 'alpaka,phase2CAVectorHits',
    },
    reco = {
        '-s': 'RAW2DIGI:RawToDigi_pixelOnly,RECO:reconstruction_pixelTrackingOnly',
        '--procModifiers': 'alpaka,phase2CAVectorHits',
        '--customise' : 'RecoTracker/Configuration/customizePixelOnlyForProfiling.customizePixelOnlyForProfilingGPUOnly'
    },
    harvest = None,
    suffix = 'Patatrack_PixelOnlyCAVectorHitsAlpaka_Profiling',
    offset = 0.408,
)

# end of Patatrack workflows
###############################################################################################################

class UpgradeWorkflow_ProdLike(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        thisStep = stepDict[step][k]["-s"]
        if 'GenSimHLBeamSpot14' in step:
            stepDict[stepName][k] = merge([{'--eventcontent': 'RAWSIM', '--datatier': 'GEN-SIM'},stepDict[step][k]])
        elif 'Digi' in step and 'Trigger' not in step:
            stepDict[stepName][k] = merge([{'-s': thisStep.replace("DIGI:pdigi_valid","DIGI"),'--datatier':'GEN-SIM-RAW', '--eventcontent':'RAWSIM'}, stepDict[step][k]])
        elif 'DigiTrigger' in step: # for Phase-2
            stepDict[stepName][k] = merge([{'-s': thisStep.replace("DIGI:pdigi_valid","DIGI"), '--datatier':'GEN-SIM-RAW', '--eventcontent':'RAWSIM'}, stepDict[step][k]])
        elif 'Reco' in step:
            stepDict[stepName][k] = merge([{'-s': 'RAW2DIGI,L1Reco,RECO,RECOSIM', '--datatier':'AODSIM', '--eventcontent':'AODSIM'}, stepDict[step][k]])
        elif 'MiniAOD' in step:
            # the separate miniAOD step is used here
            stepDict[stepName][k] = deepcopy(stepDict[step][k])
        elif 'ALCA' in step or 'HARVEST' in step:
            # remove step
            stepDict[stepName][k] = None
        elif 'Nano'==step:
            stepDict[stepName][k] = merge([{'--filein':'file:step4.root','-s':'NANO','--datatier':'NANOAODSIM','--eventcontent':'NANOEDMAODSIM'}, stepDict[step][k]])
    def setupPU_(self, step, stepName, stepDict, k, properties):
        # No need for PU replay for ProdLike
        if "Digi" not in step and stepDict[stepName][k] is not None and '--pileup' in stepDict[stepName][k]:
            stepDict[stepName][k].pop('--pileup', None)
            stepDict[stepName][k].pop('--pileup_input', None)
    def condition(self, fragment, stepList, key, hasHarvest):
        years = run3_years + ['Run4']
        return fragment=="TTbar_14TeV" and any(y in key for y in years)
upgradeWFs['ProdLike'] = UpgradeWorkflow_ProdLike(
    steps = [
        'GenSimHLBeamSpot14',
        'Digi',
        'DigiTrigger',
        'Reco',
        'RecoFakeHLT',
        'RecoGlobal',
        'RecoGlobalFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
        'HARVEST',
        'HARVESTFakeHLT',
        'HARVESTGlobal',
        'HARVESTGlobalFakeHLT',
        'HARVESTNano',
        'HARVESTNanoFakeHLT',
        'MiniAOD',
        'ALCA',
        'ALCAPhase2',
        'Nano',
    ],
    PU = [
        'GenSimHLBeamSpot14',
        'Digi',
        'DigiTrigger',
        'Reco',
        'RecoFakeHLT',
        'RecoGlobal',
        'RecoGlobalFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
        'HARVEST',
        'HARVESTFakeHLT',
        'HARVESTGlobal',
        'HARVESTGlobalFakeHLT',
        'HARVESTNano',
        'HARVESTNanoFakeHLT',
        'MiniAOD',
        'ALCA',
        'ALCAPhase2',
        'Nano',
    ],
    suffix = '_ProdLike',
    offset = 0.21,
)

class UpgradeWorkflow_ProdLikeRunningPU(UpgradeWorkflow_ProdLike):
    def __init__(self, suffix, offset, fixedPU,
         steps = [],
        PU = [
            'GenSimHLBeamSpot14',
            'Digi',
            'DigiTrigger',
            'Reco',
            'RecoFakeHLT',
            'RecoGlobal',
            'RecoGlobalFakeHLT',
            'RecoNano',
            'RecoNanoFakeHLT',
            'HARVEST',
            'HARVESTFakeHLT',
            'HARVESTGlobal',
            'HARVESTGlobalFakeHLT',
            'HARVESTNano',
            'HARVESTNanoFakeHLT',
            'MiniAOD',
            'ALCA',
            'ALCAPhase2',
            'Nano',
        ]):
        super(UpgradeWorkflow_ProdLikeRunningPU, self).__init__(steps, PU, suffix, offset)
        self.__fixedPU = fixedPU
    def setupPU_(self, step, stepName, stepDict, k, properties):
        #  change PU skipping ALCA and HARVEST
        if stepDict[stepName][k] is not None and '--pileup' in stepDict[stepName][k] and "Digi" in step:
            stepDict[stepName][k]['--pileup'] = 'AVE_' + str(self.__fixedPU) + '_BX_25ns'
    def condition(self, fragment, stepList, key, hasHarvest):
        # lower PUs for Run3
        return (fragment=="TTbar_14TeV") and (('Run4' in key) or ('2022' in key and self.__fixedPU<=100))

# The numbering below is following the 0.21 for ProdLike wfs
# 0.21N would have been a more natural choice but the
# trailing zeros are ignored. Thus 0.21N1 is used

upgradeWFs['ProdLikePU10'] = UpgradeWorkflow_ProdLikeRunningPU(
    suffix = '_ProdLikePU10',
    offset = 0.21101,
    fixedPU = 10,
)

upgradeWFs['ProdLikePU20'] = UpgradeWorkflow_ProdLikeRunningPU(
    suffix = '_ProdLikePU20',
    offset = 0.21201,
    fixedPU = 20,
)

upgradeWFs['ProdLikePU30'] = UpgradeWorkflow_ProdLikeRunningPU(
    suffix = '_ProdLikePU30',
    offset = 0.21301,
    fixedPU = 30,
)

upgradeWFs['ProdLikePU40'] = UpgradeWorkflow_ProdLikeRunningPU(
    suffix = '_ProdLikePU40',
    offset = 0.21401,
    fixedPU = 40,
)

upgradeWFs['ProdLikePU50'] = UpgradeWorkflow_ProdLikeRunningPU(
    suffix = '_ProdLikePU50',
    offset = 0.21501,
    fixedPU = 50,
)

upgradeWFs['ProdLikePU55'] = UpgradeWorkflow_ProdLikeRunningPU(
    suffix = '_ProdLikePU55',
    offset = 0.21551,
    fixedPU = 55,
)

upgradeWFs['ProdLikePU60'] = UpgradeWorkflow_ProdLikeRunningPU(
    suffix = '_ProdLikePU60',
    offset = 0.21601,
    fixedPU = 60,
)

upgradeWFs['ProdLikePU65'] = UpgradeWorkflow_ProdLikeRunningPU(
    suffix = '_ProdLikePU65',
    offset = 0.21651,
    fixedPU = 65,
)

upgradeWFs['ProdLikePU70'] = UpgradeWorkflow_ProdLikeRunningPU(
    suffix = '_ProdLikePU70',
    offset = 0.21701,
    fixedPU = 70,
)

upgradeWFs['ProdLikePU80'] = UpgradeWorkflow_ProdLikeRunningPU(
    suffix = '_ProdLikePU80',
    offset = 0.21801,
    fixedPU = 80,
)

upgradeWFs['ProdLikePU90'] = UpgradeWorkflow_ProdLikeRunningPU(
    suffix = '_ProdLikePU90',
    offset = 0.21901,
    fixedPU = 90,
)

upgradeWFs['ProdLikePU100'] = UpgradeWorkflow_ProdLikeRunningPU(
    suffix = '_ProdLikePU100',
    offset = 0.211001,
    fixedPU = 100,
)

upgradeWFs['ProdLikePU120'] = UpgradeWorkflow_ProdLikeRunningPU(
    suffix = '_ProdLikePU120',
    offset = 0.211201,
    fixedPU = 120,
)

upgradeWFs['ProdLikePU140'] = UpgradeWorkflow_ProdLikeRunningPU(
    suffix = '_ProdLikePU140',
    offset = 0.211401,
    fixedPU = 140,
)

upgradeWFs['ProdLikePU160'] = UpgradeWorkflow_ProdLikeRunningPU(
    suffix = '_ProdLikePU160',
    offset = 0.211601,
    fixedPU = 160,
)

upgradeWFs['ProdLikePU180'] = UpgradeWorkflow_ProdLikeRunningPU(
    suffix = '_ProdLikePU180',
    offset = 0.211801,
    fixedPU = 180,
)

class UpgradeWorkflow_HLT75e33Timing(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        # skip RECO, ALCA and HLT
        if ('ALCA' in step) or ('Reco' in step) or ('HLT' in step):
            stepDict[stepName][k] = None
        elif 'DigiTrigger' in step:
            # Add the aging customization
            mergedStep = merge([self.step2, stepDict[step][k]])
            if '--customise' in mergedStep:
                mergedStep['--customise'] += ',SLHCUpgradeSimulations/Configuration/aging.customise_aging_1000'
            else:
                mergedStep['--customise'] = 'SLHCUpgradeSimulations/Configuration/aging.customise_aging_1000'
            stepDict[stepName][k] = mergedStep
        elif 'HARVEST' in step:
            stepDict[stepName][k] = merge([self.step3, stepDict[step][k]])
        else:
            stepDict[stepName][k] = merge([stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        fragments = ["TTbar_14","ZMM_14","ZEE_14","NuGun","SingleMu"]
        return any(f in fragment for f in fragments) and 'Run4' in key
    
upgradeWFs['HLTTiming75e33'] = UpgradeWorkflow_HLT75e33Timing(
    steps = [
        'Reco',
        'RecoGlobal',
        'RecoNano',
        'DigiTrigger',
        'ALCA',
        'ALCAPhase2',
        'RecoGlobalFakeHLT',
        'HLT75e33',
        'HARVESTGlobal',
        'HARVESTGlobalFakeHLT',
    ],
    PU = [
        'Reco',
        'RecoGlobal',
        'RecoNano',
        'DigiTrigger',
        'ALCA',
        'ALCAPhase2',
        'HARVESTGlobal',
        'RecoGlobalFakeHLT',
        'HLT75e33',
        'HARVESTGlobal',
        'HARVESTGlobalFakeHLT',
    ],
    suffix = '_HLT75e33Timing',
    offset = 0.75,
)
upgradeWFs['HLTTiming75e33'].step2 = {
    '-s':'DIGI:pdigi_valid,L1TrackTrigger,L1,L1P2GT,DIGI2RAW,HLT:@relvalRun4_timing,VALIDATION:@hltValidation',
    '--datatier':'GEN-SIM-DIGI-RAW,DQMIO',
    '--eventcontent':'FEVTDEBUGHLT,DQMIO'
}
upgradeWFs['HLTTiming75e33'].step3 = {
    '-s':'HARVESTING:@hltValidation'
}

upgradeWFs['HLTTrackingOnly75e33'] = deepcopy(upgradeWFs['HLTTiming75e33'])
upgradeWFs['HLTTrackingOnly75e33'].suffix = '_HLT75e33TrackingOnly'
upgradeWFs['HLTTrackingOnly75e33'].offset = 0.7501
upgradeWFs['HLTTrackingOnly75e33'].step2['-s'] = upgradeWFs['HLTTrackingOnly75e33'].step2['-s'].replace(
    'HLT:@relvalRun4_timing', 'HLT:@relvalRun4_trk'
).replace(
    'VALIDATION:@hltValidation', 'VALIDATION::hltMultiTrackValidation+hltMultiPVValidation'
)

upgradeWFs['HLTDev75e33'] = deepcopy(upgradeWFs['HLTTiming75e33'])
upgradeWFs['HLTDev75e33'].suffix = '_HLT75e33Dev'
upgradeWFs['HLTDev75e33'].offset = 0.7504
# the development menu runs on the v0p0_2026 L1 menu, as some of its paths
# (e.g. HLT_Mu9_Barrel_IP6_FromL1TkMuon) are seeded by v0p0_2026-only algorithms
upgradeWFs['HLTDev75e33'].step2['-s'] = upgradeWFs['HLTDev75e33'].step2['-s'].replace(
    'HLT:@relvalRun4_timing', 'HLT:@relvalRun4_dev'
).replace(
    'L1P2GT,', 'L1P2GT:v0p0_2026,'
)
upgradeWFs['HLTDev75e33'].step2['--customise'] = 'HLTrigger/Configuration/customizeHLTforCMSSW.customizeHLTforL1P2GTv0p0_2026'

class UpgradeWorkflow_HLT75e33TrackingNtuple(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        # skip RECO, ALCA and HLT
        if ('ALCA' in step) or ('Reco' in step) or ('HLT' in step):
            stepDict[stepName][k] = None
        elif 'DigiTrigger' in step:
            # Add the aging customization
            mergedStep = merge([self.step2, stepDict[step][k]])
            if '--customise' in mergedStep:
                mergedStep['--customise'] += ',SLHCUpgradeSimulations/Configuration/aging.customise_aging_1000'
            else:
                mergedStep['--customise'] = 'SLHCUpgradeSimulations/Configuration/aging.customise_aging_1000'
            stepDict[stepName][k] = mergedStep
        elif 'HARVEST' in step:
                stepDict[stepName][k] = None
        else:
            stepDict[stepName][k] = merge([stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        fragments = ["TTbar_14","ZMM_14","ZEE_14","NuGun","SingleMu"]
        return any(f in fragment for f in fragments) and 'Run4' in key

upgradeWFs['HLTTrackingNtuple75e33'] = UpgradeWorkflow_HLT75e33TrackingNtuple(
    steps = [
        'Reco',
        'RecoGlobal',
        'RecoNano',
        'DigiTrigger',
        'ALCA',
        'ALCAPhase2',
        'RecoGlobalFakeHLT',
        'HLT75e33',
        'HARVESTGlobal',
        'HARVESTGlobalFakeHLT',
    ],
    PU = [
        'Reco',
        'RecoGlobal',
        'RecoNano',
        'DigiTrigger',
        'ALCA',
        'ALCAPhase2',
        'HARVESTGlobal',
        'RecoGlobalFakeHLT',
        'HLT75e33',
        'HARVESTGlobal',
        'HARVESTGlobalFakeHLT',
    ],
    suffix = '_HLT75e33TrackingNtuple',
    offset = 0.7502,
)
upgradeWFs['HLTTrackingNtuple75e33'].step2 = {
    '-s':'DIGI:pdigi_valid,DIGI2RAW,L1TrackTrigger,L1,L1P2GT,HLT:@relvalRun4,VALIDATION:@hltValidation',
    '--datatier':'GEN-SIM-DIGI-RAW,DQMIO',
    '--eventcontent':'FEVTDEBUGHLT,DQMIO',
    '--customise' : 'Validation/RecoTrack/customiseTrackingNtuple.customiseTrackingNtupleHLT,Validation/RecoTrack/customiseTrackingNtuple.extendedContent'
}

upgradeWFs['HLTHeterogeneousValid'] = deepcopy(upgradeWFs['HLTTiming75e33'])
upgradeWFs['HLTHeterogeneousValid'].suffix = '_HLTHeterogeneousValid'
upgradeWFs['HLTHeterogeneousValid'].offset = 0.7503
upgradeWFs['HLTHeterogeneousValid'].step2['-s'] = upgradeWFs['HLTHeterogeneousValid'].step2['-s'].replace(
    'HLT:@relvalRun4_timing', 'HLT:@relvalRun4'
)
upgradeWFs['HLTHeterogeneousValid'].step2['--procModifiers'] = 'alpakaValidationHLT'
upgradeWFs['HLTHeterogeneousValid'].step3['-s'] = upgradeWFs['HLTHeterogeneousValid'].step3['-s'].replace(
    'HARVESTING:@hltValidation', 'HARVESTING:@hltValidation+HLTHeterogeneousMonitoringHarvesting'
)
upgradeWFs['HLTHeterogeneousValid'].step3['--procModifiers'] = 'alpakaValidationHLT'

# Phase-2 HLT timing menu variants, grouped by topic:
#   0.751x : heterogeneous (Alpaka) backend
#   0.753x : tracking reconstruction variants
#   0.756x : calorimetry (TICL) and timing (MTD) reconstruction variants

upgradeWFs['HLTTiming75e33Alpaka'] = deepcopy(upgradeWFs['HLTTiming75e33'])
upgradeWFs['HLTTiming75e33Alpaka'].suffix = '_HLT75e33TimingAlpaka'
upgradeWFs['HLTTiming75e33Alpaka'].offset = 0.751
upgradeWFs['HLTTiming75e33Alpaka'].step2['--procModifiers'] = 'alpaka'

upgradeWFs['HLTTiming75e33EgammaSeedingPortable'] = deepcopy(upgradeWFs['HLTTiming75e33'])
upgradeWFs['HLTTiming75e33EgammaSeedingPortable'].suffix = '_HLT75e33TimingEgammaSeedingPortable'
upgradeWFs['HLTTiming75e33EgammaSeedingPortable'].offset = 0.7511
upgradeWFs['HLTTiming75e33EgammaSeedingPortable'].step2['--procModifiers'] = 'egammaPixelSeedingPortable'

upgradeWFs['HLTTiming75e33LegacyTracking'] = deepcopy(upgradeWFs['HLTTiming75e33'])
upgradeWFs['HLTTiming75e33LegacyTracking'].suffix = '_HLT75e33TimingLegacyTracking'
upgradeWFs['HLTTiming75e33LegacyTracking'].offset = 0.753
upgradeWFs['HLTTiming75e33LegacyTracking'].step2['--procModifiers'] = 'hltPhase2LegacyTracking'

upgradeWFs['HLTTiming75e33LST'] = deepcopy(upgradeWFs['HLTTiming75e33'])
upgradeWFs['HLTTiming75e33LST'].suffix = '_HLT75e33TimingLST'
upgradeWFs['HLTTiming75e33LST'].offset = 0.7531
upgradeWFs['HLTTiming75e33LST'].step2['--procModifiers'] = 'trackingLST'

upgradeWFs['HLTTiming75e33MkFitFit'] = deepcopy(upgradeWFs['HLTTiming75e33'])
upgradeWFs['HLTTiming75e33MkFitFit'].suffix = '_HLT75e33TimingMkFitFit'
upgradeWFs['HLTTiming75e33MkFitFit'].offset = 0.7532
upgradeWFs['HLTTiming75e33MkFitFit'].step2['--procModifiers'] = 'trackingMkFitFit'

# Vector-hit-based CA tracking workflow
upgradeWFs['HLTTiming75e33CAVectorHits'] = deepcopy(upgradeWFs['HLTTiming75e33'])
upgradeWFs['HLTTiming75e33CAVectorHits'].suffix = '_HLT75e33TimingCAVectorHits'
upgradeWFs['HLTTiming75e33CAVectorHits'].offset = 0.7533
upgradeWFs['HLTTiming75e33CAVectorHits'].step2['--procModifiers'] = 'phase2CAVectorHits'
upgradeWFs['HLTTiming75e33CAVectorHits'].step3['--procModifiers'] = 'phase2CAVectorHits'

upgradeWFs['HLTTiming75e33TiclBarrel'] = deepcopy(upgradeWFs['HLTTiming75e33'])
upgradeWFs['HLTTiming75e33TiclBarrel'].suffix = '_HLT75e33TimingTiclBarrel'
upgradeWFs['HLTTiming75e33TiclBarrel'].offset = 0.756
upgradeWFs['HLTTiming75e33TiclBarrel'].step2['--procModifiers'] = 'ticl_barrel'

upgradeWFs['HLTTiming75e33TiclV5TrackLinkingGNN'] = deepcopy(upgradeWFs['HLTTiming75e33'])
upgradeWFs['HLTTiming75e33TiclV5TrackLinkingGNN'].suffix = '_HLT75e33TimingTiclV5TrackLinkGNN'
upgradeWFs['HLTTiming75e33TiclV5TrackLinkingGNN'].offset = 0.7561
upgradeWFs['HLTTiming75e33TiclV5TrackLinkingGNN'].step2['--procModifiers'] = 'ticlv5_TrackLinkingGNN'

upgradeWFs['HLTTiming75e33MTDatHLT'] = deepcopy(upgradeWFs['HLTTiming75e33'])
upgradeWFs['HLTTiming75e33MTDatHLT'].suffix = '_HLT75e33TimingMTDatHLT'
upgradeWFs['HLTTiming75e33MTDatHLT'].offset = 0.7562
upgradeWFs['HLTTiming75e33MTDatHLT'].step2['--procModifiers'] = 'mtd_at_hlt'
upgradeWFs['HLTTiming75e33MTDatHLT'].step3['--procModifiers'] = 'mtd_at_hlt'

class UpgradeWorkflow_HLTPhase2_WithNano(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        # skip RECO, ALCA and HLT
        if ('ALCA' in step) or ('Reco' in step) or ('HLT' in step) or ('HARVEST' in step):
            stepDict[stepName][k] = None
        elif 'DigiTrigger' in step:
            # Add the aging customization
            mergedStep = merge([self.step2, stepDict[step][k]])
            if '--customise' in mergedStep:
                mergedStep['--customise'] += ',SLHCUpgradeSimulations/Configuration/aging.customise_aging_1000'
            else:
                mergedStep['--customise'] = 'SLHCUpgradeSimulations/Configuration/aging.customise_aging_1000'
            stepDict[stepName][k] = mergedStep
        else:
            stepDict[stepName][k] = merge([stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        return fragment=="TTbar_14TeV" and 'Run4' in key
    
upgradeWFs['HLTPhase2WithNano'] = UpgradeWorkflow_HLTPhase2_WithNano(
    steps = [
        'Reco',
        'RecoGlobal',
        'RecoNano',
        'DigiTrigger',
        'ALCA',
        'ALCAPhase2',
        'RecoGlobalFakeHLT',
        'HLT75e33',
        'HARVESTGlobal',
        'HARVESTGlobalFakeHLT',
    ],
    PU = [
        'Reco',
        'RecoGlobal',
        'RecoNano',
        'DigiTrigger',
        'ALCA',
        'ALCAPhase2',
        'RecoGlobalFakeHLT',
        'HLT75e33',
        'HARVESTGlobal',
        'HARVESTGlobalFakeHLT',
    ],
    suffix = '_HLTPhase2WithNano',
    offset = 0.759,
)
upgradeWFs['HLTPhase2WithNano'].step2 = {
    '-s':'DIGI:pdigi_valid,L1TrackTrigger,L1,L1P2GT,DIGI2RAW,HLT:@relvalRun4,NANO:@Phase2HLT',
    '--datatier':'NANOAODSIM',
    '--eventcontent':'NANOAODSIM'
}

upgradeWFs['HLTPhase2WithNanoValid'] = deepcopy(upgradeWFs['HLTPhase2WithNano'])
upgradeWFs['HLTPhase2WithNanoValid'].suffix = '_HLTPhase2WithNanoValid'
upgradeWFs['HLTPhase2WithNanoValid'].offset = 0.7591
upgradeWFs['HLTPhase2WithNanoValid'].step2['-s'] = upgradeWFs['HLTPhase2WithNanoValid'].step2['-s'].replace(
    'NANO:@Phase2HLT', 'VALIDATION:@hltValidation,NANO:@Phase2HLTVal'
)

upgradeWFs['NGTScoutingWithNano'] = deepcopy(upgradeWFs['HLTPhase2WithNano'])
upgradeWFs['NGTScoutingWithNano'].suffix = '_NGTScoutingWithNano'
upgradeWFs['NGTScoutingWithNano'].offset = 0.772
upgradeWFs['NGTScoutingWithNano'].step2['-s'] = upgradeWFs['NGTScoutingWithNano'].step2['-s'].replace(
    'HLT:@relvalRun4', 'HLT:@relvalRun4_scouting'
).replace(
    'NANO:@Phase2HLT', 'NANO:@NGTScouting'
)
upgradeWFs['NGTScoutingWithNano'].step2['--procModifiers'] = 'alpaka,ngtScouting'

upgradeWFs['NGTScoutingWithNanoValid'] = deepcopy(upgradeWFs['HLTPhase2WithNano'])
upgradeWFs['NGTScoutingWithNanoValid'].suffix = '_NGTScoutingWithNanoValid'
upgradeWFs['NGTScoutingWithNanoValid'].offset = 0.7722
upgradeWFs['NGTScoutingWithNanoValid'].step2['-s'] = upgradeWFs['NGTScoutingWithNanoValid'].step2['-s'].replace(
    'HLT:@relvalRun4', 'HLT:@relvalRun4_scouting'
).replace(
    'NANO:@Phase2HLT', 'VALIDATION:@hltValidation,NANO:@NGTScoutingVal'
)
upgradeWFs['NGTScoutingWithNanoValid'].step2['--procModifiers'] = 'alpaka,ngtScouting'

upgradeWFs['L1NGTScoutingWithNanoValid'] = deepcopy(upgradeWFs['NGTScoutingWithNanoValid'])
upgradeWFs['L1NGTScoutingWithNanoValid'].suffix = '_L1NGTScoutingWithNanoValid'
upgradeWFs['L1NGTScoutingWithNanoValid'].offset = 0.7723
upgradeWFs['L1NGTScoutingWithNanoValid'].step2['-s'] = upgradeWFs['L1NGTScoutingWithNanoValid'].step2['-s'].replace(
    'NANO:@NGTScoutingVal', 'NANO:@NGTScoutingVal+@Phase2L1DPGwithGen'
)
upgradeWFs['L1NGTScoutingWithNanoValid'].step2['--datatier'] += ',GEN-SIM-DIGI-RAW'
upgradeWFs['L1NGTScoutingWithNanoValid'].step2['--procModifiers'] += ',nano_l1_hlt'
upgradeWFs['L1NGTScoutingWithNanoValid'].step2['--eventcontent'] += ',FEVTDEBUGHLT'

# Phase-2 HLT-based tracker alignment PCL (SiPixelAliHLTHGCombined):
# GEN-SIM -> DIGI+HLT -> ALCA:TkAlHLTTracks+TkAlHLTTracksZMuMu+PromptCalibProdSiPixelAliHLTHGC -> ALCAHARVEST
# The ALCARECO paths and the PromptCalibProd run in the same process: the customise
# selectOnALCARECOPathsOfThisProcess selects the events on the status of the ALCARECO paths.
# The HLT products (hltGeneralTracks, hltPhase2L3Muons, clusters) are read from the step2 FEVTDEBUGHLT output.
# The ALCA and ALCAHARVEST steps need an AlignPCLThresholdsHGRcd payload with the Phase-2 partitions
# in the Phase-2 global tag (see CondFormats/PCLConfig/python/ThresholdsHG_cff.py, 'phase2').
class UpgradeWorkflow_HLTAlCaPCLPhase2(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        if step == 'ALCAHarvestHLTPCL':
            stepDict[stepName][k] = merge([self.stepHarvest,
                                           {'--conditions': properties.get('GT'),
                                            '--geometry': properties.get('Geom'),
                                            '--era': properties.get('Era')}])
        elif stepDict[step][k] is None:
            return
        elif step == 'ALCAPhase2':
            stepDict[stepName][k] = merge([self.stepAlCa, stepDict[step][k]])
        elif ('ALCA' in step) or ('Reco' in step) or ('HARVEST' in step) or ('HLT75e33' in step):
            # offline RECO, its harvesting and the standard ALCARECOs are not needed
            stepDict[stepName][k] = None
        else:
            stepDict[stepName][k] = merge([stepDict[step][k]])
    conditionUsesStepList = True
    def condition(self, fragment, stepList, key, hasHarvest):
        selected = (fragment=='TTbar_14TeV' or fragment=='ZMM_14') and 'Run4' in key
        if selected and stepList is not None:
            # the PU workflows have no ALCA step by default: append it, then the harvesting
            alca = 'ALCAPhase2'+self.suffix+'_'+key
            harvest = 'ALCAHarvestHLTPCL'+self.suffix+'_'+key
            if alca not in stepList:
                stepList.append(alca)
            if harvest not in stepList:
                stepList.insert(stepList.index(alca)+1, harvest)
        return selected

upgradeWFs['HLTAlCaPCLPhase2'] = UpgradeWorkflow_HLTAlCaPCLPhase2(
    steps = [
        'Reco',
        'RecoGlobal',
        'RecoNano',
        'ALCA',
        'ALCAPhase2',
        'ALCAHarvestHLTPCL',
        'RecoGlobalFakeHLT',
        'HLT75e33',
        'HARVESTGlobal',
        'HARVESTGlobalFakeHLT',
    ],
    PU = [
        'Reco',
        'RecoGlobal',
        'RecoNano',
        'RecoGlobalFakeHLT',
        'HLT75e33',
        'HARVESTGlobal',
        'HARVESTGlobalFakeHLT',
    ],
    suffix = '_HLTAlCaPCL',
    offset = 0.79,
)
upgradeWFs['HLTAlCaPCLPhase2'].stepAlCa = {
    '-s': 'ALCA:TkAlHLTTracks+TkAlHLTTracksZMuMu+PromptCalibProdSiPixelAliHLTHGC',
    '-n': '-1',
    '--customise': 'Alignment/CommonAlignmentProducer/customizeLSNumberFilterForRelVals.doNotFilterLS,'
                   'Alignment/CommonAlignmentProducer/customizeSiPixelAliHLTForSameProcess.selectOnALCARECOPathsOfThisProcess',
}
upgradeWFs['HLTAlCaPCLPhase2'].stepHarvest = {
    '-s': 'ALCAHARVEST:SiPixelAliHLTHGCombined',
    '--mc': '',
    '--scenario': 'pp',
    '-n': '-1',
    '--filein': 'file:PromptCalibProdSiPixelAliHLTHGC.root',
    '--customise': 'Alignment/CommonAlignmentProducer/customizeLSNumberFilterForRelVals.lowerHitsPerStructureHLT',
}

# same, for the low-granularity (half-barrels and half-cylinders) pixel alignment PCL with HLT tracks:
# ALCA:TkAlHLTTracks+PromptCalibProdSiPixelAliHLT -> ALCAHARVEST:SiPixelAliHLT
upgradeWFs['HLTAlCaPCLLGPhase2'] = deepcopy(upgradeWFs['HLTAlCaPCLPhase2'])
upgradeWFs['HLTAlCaPCLLGPhase2'].suffix = '_HLTAlCaPCLLG'
upgradeWFs['HLTAlCaPCLLGPhase2'].offset = 0.791
upgradeWFs['HLTAlCaPCLLGPhase2'].stepAlCa['-s'] = 'ALCA:TkAlHLTTracks+PromptCalibProdSiPixelAliHLT'
upgradeWFs['HLTAlCaPCLLGPhase2'].stepHarvest['-s'] = 'ALCAHARVEST:SiPixelAliHLT'
upgradeWFs['HLTAlCaPCLLGPhase2'].stepHarvest['--filein'] = 'file:PromptCalibProdSiPixelAliHLT.root'

class UpgradeWorkflow_HLTPhase2_WithNanoAndDQM(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        # skip ALCA and HLT-only steps
        if ('ALCA' in step) or ('HLT' in step):
            stepDict[stepName][k] = None
        elif 'DigiTrigger' in step:
            # Add the aging customization
            mergedStep = merge([self.step2, stepDict[step][k]])
            if '--customise' in mergedStep:
                mergedStep['--customise'] += ',SLHCUpgradeSimulations/Configuration/aging.customise_aging_1000'
            else:
                mergedStep['--customise'] = 'SLHCUpgradeSimulations/Configuration/aging.customise_aging_1000'
            stepDict[stepName][k] = mergedStep
        elif step == 'RecoGlobal':
            # replace default RECO+MiniAOD+DQM with NANO+DQM production
            stepDict[stepName][k] = merge([self.step3, stepDict[step][k]])
        elif 'HARVESTGlobal' in step:
            # real harvesting, reading back the DQM output of step3
            stepDict[stepName][k] = merge([self.step4, stepDict[step][k]])
        else:
            stepDict[stepName][k] = merge([stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        return fragment=="TTbar_14TeV" and 'Run4' in key

upgradeWFs['HLTPhase2WithNanoAndDQM'] = UpgradeWorkflow_HLTPhase2_WithNanoAndDQM(
    steps = [
        'Reco',
        'RecoGlobal',
        'RecoNano',
        'DigiTrigger',
        'ALCA',
        'ALCAPhase2',
        'RecoGlobalFakeHLT',
        'HLT75e33',
        'HARVESTGlobal',
        'HARVESTGlobalFakeHLT',
    ],
    PU = [
        'Reco',
        'RecoGlobal',
        'RecoNano',
        'DigiTrigger',
        'ALCA',
        'ALCAPhase2',
        'RecoGlobalFakeHLT',
        'HLT75e33',
        'HARVESTGlobal',
        'HARVESTGlobalFakeHLT',
    ],
    suffix = '_HLTPhase2WithNanoAndDQM',
    offset = 0.7592,
)
upgradeWFs['HLTPhase2WithNanoAndDQM'].step2 = {
    '-s':'DIGI:pdigi_valid,L1TrackTrigger,L1,L1P2GT,DIGI2RAW,HLT:@relvalRun4',
    '--datatier':'GEN-SIM-DIGI-RAW',
    '--eventcontent':'FEVTDEBUGHLT'
}

upgradeWFs['HLTPhase2WithNanoAndDQM'].step3 = {
    '-s':'NANO:@Phase2HLT,DQM:@nanohltDQM',
    '--datatier':'NANOAODSIM,DQMIO',
    '--eventcontent':'NANOAODSIM,DQMIO'
}

upgradeWFs['HLTPhase2WithNanoAndDQM'].step4 = {
    '-s':'HARVESTING:@nanohltDQM',
    '--filetype':'DQM'
}

upgradeWFs['NGTScoutingWithNanoAndDQM'] = deepcopy(upgradeWFs['HLTPhase2WithNanoAndDQM'])
upgradeWFs['NGTScoutingWithNanoAndDQM'].suffix = '_NGTScoutingWithNanoAndDQM'
upgradeWFs['NGTScoutingWithNanoAndDQM'].offset = 0.7721
upgradeWFs['NGTScoutingWithNanoAndDQM'].step2['-s'] = upgradeWFs['NGTScoutingWithNanoAndDQM'].step2['-s'].replace(
    'HLT:@relvalRun4', 'HLT:@relvalRun4_scouting'
)

upgradeWFs['NGTScoutingWithNanoAndDQM'].step2['--procModifiers'] = 'alpaka,ngtScouting'

upgradeWFs['NGTScoutingWithNanoAndDQM'].step3['-s'] =  upgradeWFs['NGTScoutingWithNanoAndDQM'].step3['-s'].replace(
    'NANO:@Phase2HLT,DQM:@nanohltDQM', 'NANO:@NGTScouting,DQM:@nanohltDQM'
)

upgradeWFs['NGTScoutingWithNanoAndDQM'].step3['--procModifiers'] = 'ngtScouting'

class UpgradeWorkflow_HLTwDIGI75e33(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        if 'DigiTrigger' in step:
            stepDict[stepName][k] = merge([{'-s':'DIGI:pdigi_valid,L1TrackTrigger,L1,DIGI2RAW,HLT:@relvalRun4'}, stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        return fragment=="TTbar_14TeV" and 'Run4' in key
upgradeWFs['HLTwDIGI75e33'] = UpgradeWorkflow_HLTwDIGI75e33(
    steps = [
        'DigiTrigger',
    ],
    PU = [
        'DigiTrigger',
    ],
    suffix = '_HLTwDIGI75e33',
    offset = 0.76,
)

class UpgradeWorkflow_NGTScouting(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        # skip RECO, ALCA and HARVEST
        if any(x in step for x in ('ALCA', 'Reco', 'HLT')):
            stepDict[stepName][k] = None
        elif 'DigiTrigger' in step:
            # Add the aging customization
            mergedStep = merge([self.step2, stepDict[step][k]])
            if '--customise' in mergedStep:
                mergedStep['--customise'] += ',SLHCUpgradeSimulations/Configuration/aging.customise_aging_1000'
            else:
                mergedStep['--customise'] = 'SLHCUpgradeSimulations/Configuration/aging.customise_aging_1000'
            stepDict[stepName][k] = mergedStep
        elif 'HARVEST' in step:
            stepDict[stepName][k] = merge([self.step3, stepDict[step][k]])
        else:
            stepDict[stepName][k] = merge([stepDict[step][k]])

    def condition(self, fragment, stepList, key, hasHarvest):
        return (fragment=='TTbar_14TeV' or fragment=='SingleMuPt15Eta0p_0p4' or 'Displaced' in fragment) and 'Run4' in key
    
upgradeWFs['NGTScouting'] = UpgradeWorkflow_NGTScouting(
    steps = [
        'Reco',
        'RecoGlobal',
        'RecoNano',
        'DigiTrigger',
        'ALCA',
        'ALCAPhase2',
        'HARVESTGlobal',
    ],
    PU = [
        'Reco',
        'RecoGlobal',
        'RecoNano',
        'DigiTrigger',
        'ALCA',
        'ALCAPhase2',
        'HARVESTGlobal'
    ],
    suffix = '_NGTScouting',
    offset = 0.77,
)
upgradeWFs['NGTScouting'].step2 = {
    '-s':'DIGI:pdigi_valid,L1TrackTrigger,L1,L1P2GT,DIGI2RAW,HLT:@relvalRun4_scouting,VALIDATION:@hltValidation',
    '--procModifiers': 'alpaka,ngtScouting',
    '--datatier':'GEN-SIM-DIGI-RAW,DQMIO',
    '--eventcontent':'FEVTDEBUGHLT,DQMIO'
}
upgradeWFs['NGTScouting'].step3 = {
    '--procModifiers': 'alpaka,ngtScouting',
    '-s':'HARVESTING:@hltValidation'
}

upgradeWFs['NGTScoutingAll'] = deepcopy(upgradeWFs['NGTScouting'])
upgradeWFs['NGTScoutingAll'].suffix = '_NGTScoutingAll'
upgradeWFs['NGTScoutingAll'].offset = 0.771
upgradeWFs['NGTScoutingAll'].step2['--procModifiers'] += ',alpaka,ticl_barrel'
upgradeWFs['NGTScoutingAll'].step3['--procModifiers'] += ',alpaka,ticl_barrel'

upgradeWFs['NGTScoutingCAExtensionMergeT5'] = deepcopy(upgradeWFs['NGTScouting'])
upgradeWFs['NGTScoutingCAExtensionMergeT5'].suffix = '_NGTScoutingCAExtensionMergeT5'
upgradeWFs['NGTScoutingCAExtensionMergeT5'].offset = 0.7711
upgradeWFs['NGTScoutingCAExtensionMergeT5'].step2['-s'] = upgradeWFs['NGTScoutingCAExtensionMergeT5'].step2['-s'].replace(
    'HLT:@relvalRun4_scouting', 'HLT:@relvalRun4_timing'
)
upgradeWFs['NGTScoutingCAExtensionMergeT5'].step2['--procModifiers'] += ',trackingLST'
del upgradeWFs['NGTScoutingCAExtensionMergeT5'].step3['--procModifiers']

class UpgradeWorkflow_L1Complete(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        if 'Digi' in step and 'NoHLT' not in step:
            stepDict[stepName][k] = merge([{'-s': 'DIGI:pdigi_valid,L1,L1TrackTrigger,L1P2GT,DIGI2RAW,HLT:@relvalRun4'}, stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        return 'Run4' in key

upgradeWFs['L1Complete'] = UpgradeWorkflow_L1Complete(
    steps = [
        'DigiTrigger',
    ],
    PU = [
        'DigiTrigger',
    ],
    suffix = '_L1Complete',
    offset = 0.78
)

class UpgradeWorkflow_L1CompleteNano(UpgradeWorkflow_HLT75e33Timing):
    def setup_(self, step, stepName, stepDict, k, properties):
        # step2 of these workflows runs no VALIDATION/DQM sequence and writes only
        # FEVTDEBUGHLT and/or NANOAODSIM, so step2_inDQM.root is never produced. The
        # HARVESTING step inherited from the HLTTiming75e33 template can therefore only
        # fail with a FileOpenError; drop it rather than schedule it.
        if 'HARVEST' in step:
            stepDict[stepName][k] = None
        else:
            super().setup_(step, stepName, stepDict, k, properties)

# use HLTTiming75e33 template as it skips the steps after DIGI
upgradeWFs['L1CompleteWithNano'] = UpgradeWorkflow_L1CompleteNano(
    steps = deepcopy(upgradeWFs['HLTTiming75e33'].steps),
    PU = deepcopy(upgradeWFs['HLTTiming75e33'].PU),
    suffix = '_L1CompleteWithNano',
    offset = 0.781,
)
upgradeWFs['L1CompleteWithNano'].step2 = {
    '-s': 'DIGI:pdigi_valid,L1,L1TrackTrigger,L1P2GT,DIGI2RAW,HLT:@relvalRun4,NANO:@Phase2L1DPG',
    '--datatier':'GEN-SIM-DIGI-RAW,NANOAODSIM',
    '--eventcontent':'FEVTDEBUGHLT,NANOAODSIM'
}

upgradeWFs['L1CompleteOnlyNano'] = deepcopy(upgradeWFs['L1CompleteWithNano'])
upgradeWFs['L1CompleteOnlyNano'].suffix = '_L1CompleteOnlyNano'
upgradeWFs['L1CompleteOnlyNano'].offset = 0.782
upgradeWFs['L1CompleteOnlyNano'].step2['--datatier'] = 'NANOAODSIM'
upgradeWFs['L1CompleteOnlyNano'].step2['--eventcontent'] = 'NANOAODSIM'

class UpgradeWorkflow_Neutron(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        if 'GenSim' in step:
            custNew = "SimG4Core/Application/NeutronBGforMuonsXS_cff.customise"
        else:
            custNew = "SLHCUpgradeSimulations/Configuration/customise_mixing.customise_Mix_LongLived_Neutrons"
        stepDict[stepName][k] = deepcopy(stepDict[step][k])
        if '--customise' in stepDict[stepName][k].keys():
            stepDict[stepName][k]['--customise'] += ","+custNew
        else:
            stepDict[stepName][k]['--customise'] = custNew
    def condition(self, fragment, stepList, key, hasHarvest):
        return any(fragment==nfrag for nfrag in self.neutronFrags) and any(nkey in key for nkey in self.neutronKeys)
upgradeWFs['Neutron'] = UpgradeWorkflow_Neutron(
    steps = [
        'GenSim',
        'GenSimHLBeamSpot',
        'GenSimHLBeamSpot14',
        'Digi',
        'DigiTrigger',
    ],
    PU = [
        'Digi',
        'DigiTrigger',
    ],
    suffix = '_Neutron',
    offset = 0.12,
)
# add some extra info
upgradeWFs['Neutron'].neutronKeys = [x for x in upgradeKeys['Run4'] if 'PU' not in x]
upgradeWFs['Neutron'].neutronFrags = ['ZMM_14','MinBias_14TeV']

class UpgradeWorkflow_heCollapse(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        stepDict[stepName][k] = merge([{'--procModifiers': 'run2_HECollapse_2018'}, stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        return fragment=="TTbar_13" and '2018' in key
upgradeWFs['heCollapse'] = UpgradeWorkflow_heCollapse(
    steps = [
        'GenSim',
        'Digi',
        'Reco',
#        'RecoFakeHLT',
        'HARVEST',
        'HARVESTFakeHLT',
        'ALCA',
    ],
    PU = [
        'Digi',
        'Reco',
#        'RecoFakeHLT',
        'HARVEST',
        'HARVESTFakeHLT',
    ],
    suffix = '_heCollapse',
    offset = 0.6,
)

# ECAL Phase 2 development WF
class UpgradeWorkflow_ecalDevel(UpgradeWorkflow):
    def __init__(self, digi = {}, reco = {}, harvest = {}, **kwargs):
        # adapt the parameters for the UpgradeWorkflow init method
        super(UpgradeWorkflow_ecalDevel, self).__init__(
            steps = [
                'DigiTrigger',
                'RecoGlobal',
                'RecoGlobalFakeHLT',
                'HARVESTGlobal',
                'HARVESTGlobalFakeHLT',
                'ALCAPhase2',
            ],
            PU = [
                'DigiTrigger',
                'RecoGlobal',
                'RecoGlobalFakeHLT',
                'HARVESTGlobal',
                'HARVESTGlobalFakeHLT',
                'ALCAPhase2',
            ],
            **kwargs)
        self.__digi = digi
        self.__reco = reco
        self.__harvest = harvest

    def setup_(self, step, stepName, stepDict, k, properties):
        # run the ECAL devel modules and the Phase 2 ECAL TP
        mods = {'--era': stepDict[step][k]['--era']+',phase2_ecal_devel,phase2_ecalTP_devel'}
        # temporarily remove trigger & downstream steps
        if 'Digi' in step:
            mods['-s'] = 'DIGI:pdigi_valid,DIGI2RAW'
            mods['--custom_conditions'] = 'EcalSimPulseShapePhaseII,EcalSimPulseShapeRcd,frontier://FrontierProd/CMS_CONDITIONS+EcalADCToGeVConstant_upgrade_tdr_mc,EcalADCToGeVConstantRcd,frontier://FrontierProd/CMS_CONDITIONS'
            mods |= self.__digi
        elif 'Reco' in step:
            mods['-s'] = 'RAW2DIGI:RawToDigi_ecalOnly,RECO:reconstruction_ecalOnly,VALIDATION:@ecalOnlyValidation,DQM:@ecalOnly'
            mods['--datatier'] = 'GEN-SIM-RECO,DQMIO'
            mods['--eventcontent'] = 'FEVTDEBUGHLT,DQM'
            mods['--custom_conditions'] = 'EcalSimPulseShapePhaseII,EcalSimPulseShapeRcd,frontier://FrontierProd/CMS_CONDITIONS+EcalADCToGeVConstant_upgrade_tdr_mc,EcalADCToGeVConstantRcd,frontier://FrontierProd/CMS_CONDITIONS'
            mods |= self.__reco
        elif 'HARVEST' in step:
            mods['-s'] = 'HARVESTING:@ecalOnlyValidation+@ecal'
            mods |= self.__harvest
        stepDict[stepName][k] = merge([mods, stepDict[step][k]])
        # skip ALCA step
        if 'ALCA' in step:
            stepDict[stepName][k] = None

    def condition(self, fragment, stepList, key, hasHarvest):
        return any([f in fragment for f in [
                                            "SingleElectron",
                                            "SingleEFlat",
                                            "SingleGamma",
                                            "CloseByPGun_Barrel_Front",
                                            "TTbar_14TeV",
                                            "ZEE_14",
                                            "DYToLL_M_50_14TeV",
                                            "H125GGgluonfusion_14"
                                           ]]) and not 'Eta1p7_2p7' in fragment and 'Run4' in key

# ECAL Phase 2 workflow running on CPU
upgradeWFs['ecalDevel'] = UpgradeWorkflow_ecalDevel(
    suffix = '_ecalDevel',
    offset = 0.61,
)

# ECAL Phase 2 workflow running on CPU or GPU with Alpaka code
upgradeWFs['ecalDevelAlpaka'] = UpgradeWorkflow_ecalDevel(
    reco = {
        '--procModifiers': 'alpaka',
        '--customise' : 'HeterogeneousCore/AlpakaServices/customiseAlpakaServiceMemoryFilling.customiseAlpakaServiceMemoryFilling'
    },
    suffix = '_ecalDevelAlpaka',
    offset = 0.612,
)

# ECAL Phase 2 workflow with APD spikes added to the digis and reconstruction with Alpaka
upgradeWFs['ecalDevelSpikesAlpaka'] = UpgradeWorkflow_ecalDevel(
    digi = {
        '--procModifiers': 'ecal_addspikes',
        '--custom_conditions': 'EcalSimPulseShapes_TB2025_v1,EcalSimPulseShapeRcd,frontier://FrontierProd/CMS_CONDITIONS+EcalADCToGeVConstant_upgrade_tdr_mc,EcalADCToGeVConstantRcd,frontier://FrontierProd/CMS_CONDITIONS'
    },
    reco = {
        '--procModifiers': 'alpaka',
        '--customise' : 'HeterogeneousCore/AlpakaServices/customiseAlpakaServiceMemoryFilling.customiseAlpakaServiceMemoryFilling',
        '--custom_conditions': 'EcalSimPulseShapes_TB2025_v1,EcalSimPulseShapeRcd,frontier://FrontierProd/CMS_CONDITIONS+EcalADCToGeVConstant_upgrade_tdr_mc,EcalADCToGeVConstantRcd,frontier://FrontierProd/CMS_CONDITIONS'
    },
    suffix = '_ecalDevelSpikesAlpaka',
    offset = 0.622,
)

# ECAL Phase 2 workflow with Alpaka reconstruction and PU from premix
class UpgradeWorkflowPremix_ecalDevel(UpgradeWorkflow):
    def __init__(self, digi = {}, reco = {}, harvest = {}, **kwargs):
        # adapt the parameters for the UpgradeWorkflow init method
        super(UpgradeWorkflowPremix_ecalDevel, self).__init__(
            steps = [],
            PU = [
                'GenSimHLBeamSpot14',
                'DigiTrigger',
                'RecoGlobal',
                'RecoGlobalFakeHLT',
                'HARVESTGlobal',
                'HARVESTGlobalFakeHLT',
                'ALCAPhase2',
            ],
            **kwargs)
        self.__digi = digi
        self.__reco = reco
        self.__harvest = harvest
    def setup_(self, step, stepName, stepDict, k, properties):
        # just copy steps
        stepDict[stepName][k] = merge([stepDict[step][k]])
    def setupPU_(self, step, stepName, stepDict, k, properties):
        # setup for stage 1
        if "GenSim" in stepName:
            stepNamePmx = stepName.replace('GenSim','Premix')
            if not stepNamePmx in stepDict: stepDict[stepNamePmx] = {}
            stepDict[stepNamePmx][k] = merge([
                {
                    '-s': 'GEN,SIM,DIGI:pdigi_valid',
                    '--era': stepDict[step][k]['--era']+',phase2_ecal_devel,phase2_ecalTP_devel',
                    '--datatier': 'PREMIX',
                    '--eventcontent': 'PREMIX',
                    '--procModifiers': 'premix_stage1',
                    '--custom_conditions': 'EcalSimPulseShapePhaseII,EcalSimPulseShapeRcd,frontier://FrontierProd/CMS_CONDITIONS+EcalADCToGeVConstant_upgrade_tdr_mc,EcalADCToGeVConstantRcd,frontier://FrontierProd/CMS_CONDITIONS'
                },
                stepDict[stepName][k]
            ])
        # setup for stage 2
        elif 'Digi' in step or 'Reco' in step:
            # run the ECAL devel modules and the Phase 2 ECAL TP
            mods = {'--era': stepDict[step][k]['--era']+',phase2_ecal_devel,phase2_ecalTP_devel'}
            # temporarily remove trigger & downstream steps
            if 'Digi' in step:
                mods['-s'] = 'DIGI:pdigi_valid,DATAMIX,DIGI2RAW'
                mods['--datamix'] = 'PreMix'
                mods['--custom_conditions'] = 'EcalSimPulseShapePhaseII,EcalSimPulseShapeRcd,frontier://FrontierProd/CMS_CONDITIONS+EcalADCToGeVConstant_upgrade_tdr_mc,EcalADCToGeVConstantRcd,frontier://FrontierProd/CMS_CONDITIONS'
                mods['--filein'] = 'file:step1.root'
                mods['--pileup_input'] = 'file:step2.root'
                mods |= self.__digi
                mods['--procModifiers'] = mods['--procModifiers']+',premix_stage2' if '--procModifiers' in mods else 'premix_stage2'
            elif 'Reco' in step:
                mods['-s'] = 'RAW2DIGI:RawToDigi_ecalOnly,RECO:reconstruction_ecalOnly,VALIDATION:@ecalOnlyValidation,DQM:@ecalOnly'
                mods['--datatier'] = 'GEN-SIM-RECO,DQMIO'
                mods['--eventcontent'] = 'FEVTDEBUGHLT,DQM'
                mods['--custom_conditions'] = 'EcalSimPulseShapePhaseII,EcalSimPulseShapeRcd,frontier://FrontierProd/CMS_CONDITIONS+EcalADCToGeVConstant_upgrade_tdr_mc,EcalADCToGeVConstantRcd,frontier://FrontierProd/CMS_CONDITIONS'
                mods |= self.__reco
                mods['--procModifiers'] = mods['--procModifiers']+',premix_stage2' if '--procModifiers' in mods else 'premix_stage2'
            stepDict[stepName][k] = merge([mods, stepDict[step][k]])
        if 'HARVEST' in stepName:
            # run the ECAL devel modules and the Phase 2 ECAL TP
            mods = {'--era': stepDict[step][k]['--era']+',phase2_ecal_devel,phase2_ecalTP_devel'}
            mods['-s'] = 'HARVESTING:@ecalOnlyValidation+@ecal'
            mods |= self.__harvest
            stepDict[stepName][k] = merge([mods, stepDict[step][k]])
        # skip ALCA step
        if 'ALCA' in step:
            stepDict[stepName][k] = None

    def condition(self, fragment, stepList, key, hasHarvest):
        if not 'PU' in key:
            return False
        return any([f in fragment for f in [
                                            "SingleElectron",
                                            "SingleEFlat",
                                            "SingleGamma",
                                            "CloseByPGun_Barrel_Front",
                                            "TTbar_14TeV",
                                            "ZEE_14",
                                            "DYToLL_M_50_14TeV",
                                            "H125GGgluonfusion_14"
                                           ]]) and not 'Eta1p7_2p7' in fragment and 'Run4' in key

    def workflow_(self, workflows, num, fragment, stepList, key):
        fragmentTmp = fragment
        super(UpgradeWorkflowPremix_ecalDevel,self).workflow_(workflows, num, fragmentTmp, stepList, key)

# ECAL developemnt workflow on CPU with premix combined stage1+stage2
upgradeWFs['ecalDevelPMXS1S2'] = UpgradeWorkflowPremix_ecalDevel(
    suffix = '_ecalDevelPMXS1S2',
    offset = 0.6199,
)

# ECAL developemnt Alpaka workflow with premix combined stage1+stage2
upgradeWFs['ecalDevelAlpakaPMXS1S2'] = UpgradeWorkflowPremix_ecalDevel(
    reco = {
        '--procModifiers': 'alpaka',
        '--customise' : 'HeterogeneousCore/AlpakaServices/customiseAlpakaServiceMemoryFilling.customiseAlpakaServiceMemoryFilling'
    },
    suffix = '_ecalDevelAlpakaPMXS1S2',
    offset = 0.61299,
)

# ECAL component
class UpgradeWorkflow_ECalComponent(UpgradeWorkflow):
    def __init__(self, suffix, offset, ecalTPPh2, ecalMod,
                 steps = [
                     'GenSim',
                     'GenSimHLBeamSpot',
                     'GenSimHLBeamSpot14',
                     'GenSimHLBeamSpotCloseBy',
                     'Digi',
                     'DigiTrigger',
                     'RecoGlobal',
                     'HARVESTGlobal',
                     'ALCAPhase2',
                 ],
                 PU = [
                     'GenSim',
                     'GenSimHLBeamSpot',
                     'GenSimHLBeamSpot14',
                     'GenSimHLBeamSpotCloseBy',
                     'Digi',
                     'DigiTrigger',
                     'RecoGlobal',
                     'HARVESTGlobal',
                     'ALCAPhase2',
                 ]):
        super(UpgradeWorkflow_ECalComponent, self).__init__(steps, PU, suffix, offset)
        self.__ecalTPPh2 = ecalTPPh2
        self.__ecalMod = ecalMod

    def setup_(self, step, stepName, stepDict, k, properties):
        stepDict[stepName][k] = deepcopy(stepDict[step][k])
        if 'Sim' in step:
            if self.__ecalMod is not None:
                stepDict[stepName][k] = merge([{'--procModifiers':self.__ecalMod},stepDict[step][k]])
        if 'Digi' in step and 'NoHLT' not in step:
            if self.__ecalMod is not None:
                stepDict[stepName][k] = merge([{'--procModifiers':self.__ecalMod},stepDict[step][k]])
            if self.__ecalTPPh2 is not None:
                mods = {'--era': stepDict[step][k]['--era']+',phase2_ecal_devel,phase2_ecalTP_devel'}
                mods['-s'] = 'DIGI:pdigi_valid,DIGI2RAW,HLT:@fake2'
                stepDict[stepName][k] = merge([mods, stepDict[step][k]])
        if 'RecoGlobal' in step:
            stepDict[stepName][k] = merge([{'-s': 'RAW2DIGI,RECO,RECOSIM,PAT',
                                            '--datatier':'GEN-SIM-RECO',
                                            '--eventcontent':'FEVTDEBUGHLT',
                                        }, stepDict[step][k]])
        if 'HARVESTGlobal' in step:
            stepDict[stepName][k] = None
        if 'ALCAPhase2' in step:
            stepDict[stepName][k] = None

    def condition(self, fragment, stepList, key, hasHarvest):
        return any([f in fragment for f in [
                                            "SingleElectron",
                                            "SingleEFlat",
                                            "SingleGamma",
                                            "CloseByPGun_Barrel_Front",
                                            "TTbar_14TeV",
                                            "ZEE_14",
                                            "DYToLL_M_50_14TeV",
                                            "H125GGgluonfusion_14"
                                           ]]) and not 'Eta1p7_2p7' in fragment and ('2022' in key or '2023' in key or 'Run4' in key)

upgradeWFs['ECALComponent'] = UpgradeWorkflow_ECalComponent(
    suffix = '_ecalComponent',
    offset = 0.631,
    ecalTPPh2 = None,
    ecalMod = 'ecal_component',
)

upgradeWFs['ECALComponentFSW'] = UpgradeWorkflow_ECalComponent(
    suffix = '_ecalComponentFSW',
    offset = 0.632,
    ecalTPPh2 = None,
    ecalMod = 'ecal_component_finely_sampled_waveforms',
)

upgradeWFs['ECALTPPh2'] = UpgradeWorkflow_ECalComponent(
    suffix = '_ecalTPPh2',
    offset = 0.633,
    ecalTPPh2 = 'phase2_ecal_devel,phase2_ecalTP_devel',
    ecalMod = None,
)

upgradeWFs['ECALTPPh2Component'] = UpgradeWorkflow_ECalComponent(
    suffix = '_ecalTPPh2Component',
    offset = 0.634,
    ecalTPPh2 = 'phase2_ecal_devel,phase2_ecalTP_devel',
    ecalMod = 'ecal_component',
)

upgradeWFs['ECALTPPh2ComponentFSW'] = UpgradeWorkflow_ECalComponent(
    suffix = '_ecalTPPh2ComponentFSW',
    offset = 0.635,
    ecalTPPh2 = 'phase2_ecal_devel,phase2_ecalTP_devel',
    ecalMod = 'ecal_component_finely_sampled_waveforms',
)

# Offline HGCAL NanoAOD workflows
class UpgradeWorkflow_HGCALNano(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        if 'RecoGlobal' in step:
            stepDict[stepName][k] = merge([self.step3, stepDict[step][k]])
        else:
            stepDict[stepName][k] = merge([stepDict[step][k]])

    def condition(self, fragment, stepList, key, hasHarvest):
        # Apply to all Run4 workflows
        return 'Run4' in key

upgradeWFs['HGCALNano'] = UpgradeWorkflow_HGCALNano(
    steps = [
        'RecoGlobal',
        'HARVESTGlobal',
        'ALCAPhase2',
    ],
    PU = [
        'RecoGlobal',
        'HARVESTGlobal',
        'ALCAPhase2',
    ],
    suffix = '_HGCALNano',
    offset = 0.212,
)

upgradeWFs['HGCALNano'].step3 = {
    '-s': 'RAW2DIGI,RECO,RECOSIM,PAT,NANO:@HGCAL,VALIDATION:@phase2Validation+@miniAODValidation,DQM:@phase2+@miniAODDQM',
    '--datatier': 'GEN-SIM-RECO,MINIAODSIM,DQMIO,NANOAODSIM',
    '--eventcontent': 'FEVTDEBUGHLT,MINIAODSIM,DQM,NANOAODSIM'
}

# Offline HGCAL NanoAOD with validation objects 
class UpgradeWorkflow_HGCALNanoVal(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        if 'RecoGlobal' in step:
            stepDict[stepName][k] = merge([self.step3, stepDict[step][k]])
        else:
            stepDict[stepName][k] = merge([stepDict[step][k]])

    def condition(self, fragment, stepList, key, hasHarvest):
        # Apply to all Run4 workflows
        return 'Run4' in key

upgradeWFs['HGCALNanoVal'] = UpgradeWorkflow_HGCALNanoVal(
    steps = [
        'RecoGlobal',
        'HARVESTGlobal',
        'ALCAPhase2',
    ],
    PU = [
        'RecoGlobal',
        'HARVESTGlobal',
        'ALCAPhase2',
    ],
    suffix = '_HGCALNanoVal',
    offset = 0.213,
)

upgradeWFs['HGCALNanoVal'].step3 = {
    '-s': 'RAW2DIGI,RECO,RECOSIM,PAT,NANO:@HGCALVal,VALIDATION:@phase2Validation+@miniAODValidation,DQM:@phase2+@miniAODDQM',
    '--datatier': 'GEN-SIM-RECO,MINIAODSIM,DQMIO,NANOAODSIM',
    '--eventcontent': 'FEVTDEBUGHLT,MINIAODSIM,DQM,NANOAODSIM'
}

class UpgradeWorkflow_0T(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        myGT=stepDict[step][k]['--conditions']
        myGT+="_0T"
        stepDict[stepName][k] = merge([{'-n':'1','--magField':'0T','--conditions':myGT}, stepDict[step][k]])
    def setupPU_(self, step, stepName, stepDict, k, properties):
        # override '-n' setting from PUDataSets in relval_steps.py
        stepDict[stepName][k] = merge([{'-n':'1'}, stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        return (fragment=="TTbar_13" or fragment=="TTbar_14TeV") and any(y in key for y in ['2017','2018'] + run3_years) and ('FS' not in key)
upgradeWFs['0T'] = UpgradeWorkflow_0T(
    steps = [
        'GenSim',
        'Digi',
        'Reco',
        'RecoFakeHLT',
        'HARVEST',
        'HARVESTFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
        'HARVESTNano',
        'HARVESTNanoFakeHLT',
        'ALCA',
    ],
    PU = [
        'Digi',
        'Reco',
        'RecoFakeHLT',
        'HARVEST',
        'HARVESTFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
        'HARVESTNano',
        'HARVESTNanoFakeHLT',
    ],
    suffix = '_0T',
    offset = 0.24,
)

class UpgradeWorkflow_ParkingBPH(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        if 'Reco' in step and 'Run2_2018' in stepDict[step][k]['--era']:
            stepDict[stepName][k] = merge([{'--era': 'Run2_2018,bParking'}, stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        return fragment=="TTbar_13" and '2018' in key
upgradeWFs['ParkingBPH'] = UpgradeWorkflow_ParkingBPH(
    steps = [
        'Reco',
        'RecoFakeHLT',
    ],
    PU = [],
    suffix = '_ParkingBPH',
    offset = 0.8,
)

## Wf to add Heavy Flavor DQM to whichever DQM is already there
class UpgradeWorkflow_HeavyFlavor(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        self.__frags = ["B0","Psi2S","Bu","Bd","Xi","Bs"]
        thisStep = stepDict[step][k]["-s"]
        if "Reco" in step:
            if "DQM:" in thisStep:
                stepDict[stepName][k] = merge([{'-s': thisStep.replace("DQM:","DQM:@heavyFlavor+")}, stepDict[step][k]])
            elif "DQM" in thisStep:
                stepDict[stepName][k] = merge([{'-s': thisStep.replace("DQM","DQM:@heavyFlavor")}, stepDict[step][k]])
            else:
                stepDict[stepName][k] = merge([{'-s': thisStep + ",DQM:@heavyFlavor"}, stepDict[step][k]])

    def condition(self, fragment, stepList, key, hasHarvest):
        return any(frag in fragment for frag in self.__frags)

upgradeWFs['HeavyFlavor'] = UpgradeWorkflow_HeavyFlavor(
    steps = [
        'Reco',
        'RecoFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
    ],
    PU = [],
    suffix = '_HeavyFlavor',
    offset = 0.81,
)


class UpgradeWorkflow_JMENano(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        if 'Nano' in step:
            stepDict[stepName][k] = merge([{'--customise': 'PhysicsTools/NanoAOD/custom_jme_cff.PrepJMECustomNanoAOD'}, stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        return (fragment=="TTbar_13" or fragment=="TTbar_14TeV") and ('2017' in key or '2018' in key or '2022' in key) and ('FS' not in key)
upgradeWFs['JMENano'] = UpgradeWorkflow_JMENano(
    steps = [
        'Nano',
        'RecoNano',
        'RecoNanoFakeHLT',
    ],
    PU = [],
    suffix = '_JMENano',
    offset = 0.15,
)


# common operations for aging workflows
class UpgradeWorkflowAging(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        if 'Digi' in step or 'Reco' in step:
            stepDict[stepName][k] = merge([{'--customise': 'SLHCUpgradeSimulations/Configuration/aging.customise_aging_'+self.lumi}, stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        return 'Run4' in key
# define several of them
upgradeWFs['Aging1000'] = UpgradeWorkflowAging(
    steps =  [
        'Digi',
        'DigiTrigger',
        'RecoLocal',
        'Reco',
        'RecoFakeHLT',
        'RecoGlobal',
        'RecoGlobalFakeHLT',
    ],
    PU =  [
        'Digi',
        'DigiTrigger',
        'RecoLocal',
        'Reco',
        'RecoFakeHLT',
        'RecoGlobal',
        'RecoGlobalFakeHLT',
    ],
    suffix = 'Aging1000',
    offset = 0.101,
)
upgradeWFs['Aging1000'].lumi = '1000'
upgradeWFs['Aging3000'] = deepcopy(upgradeWFs['Aging1000'])
upgradeWFs['Aging3000'].suffix = 'Aging3000'
upgradeWFs['Aging3000'].offset = 0.103
upgradeWFs['Aging3000'].lumi = '3000'

class UpgradeWorkflow_PixelClusterSplitting(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        stepDict[stepName][k] = merge([{'--procModifiers': 'splitClustersInPhase2Pixel'}, stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        return 'Run4' in key

upgradeWFs['PixelClusterSplitting'] = UpgradeWorkflow_PixelClusterSplitting(
    steps = [
        'RecoLocal',
        'Reco',
        'RecoFakeHLT',
        'RecoGlobal',
    ],
    PU = [
        'RecoLocal',
        'Reco',
        'RecoFakeHLT',
        'RecoGlobal',
    ],
    suffix = '_ClusterSplittingInPixel',
    offset = 0.19001,
)

class UpgradeWorkflow_JetCore(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        stepDict[stepName][k] = merge([{'--procModifiers': 'splitClustersInPhase2Pixel,jetCoreInPhase2'}, stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        return 'Run4' in key

upgradeWFs['JetCore'] = UpgradeWorkflow_JetCore(
    steps = [
        'RecoLocal',
        'Reco',
        'RecoFakeHLT',
        'RecoGlobal',
    ],
    PU = [
        'RecoLocal',
        'Reco',
        'RecoFakeHLT',
        'RecoGlobal',
    ],
    suffix = '_JetCore',
    offset = 0.19002,
)

class UpgradeWorkflow_SplittingFromHLT(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        stepDict[stepName][k] = merge([{'--procModifiers': 'hltClusterSplitting'}, stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        return any(y in key for y in run3_years) and fragment=="TTbar_14TeV"

upgradeWFs['SplittingFromHLT'] = UpgradeWorkflow_SplittingFromHLT(
    steps = [
        'DigiTrigger',
        'Digi',
        'HLTOnly',
        'RecoLocal',
        'Reco',
        'RecoFakeHLT',
        'RecoGlobal',
    ],
    PU = [
        'DigiTrigger',
        'Digi',
        'HLTOnly',
        'RecoLocal',
        'Reco',
        'RecoFakeHLT',
        'RecoGlobal',
    ],
    suffix = '_SplittingFromHLT',
    offset = 0.19003,
)

class UpgradeWorkflow_SplittingProdLike(UpgradeWorkflow_ProdLike):
    def __init__(self, suffix, offset,steps, PU):
        super(UpgradeWorkflow_SplittingProdLike, self).__init__(steps, PU, suffix, offset)

    def setup_(self, step, stepName, stepDict, k, properties):
        # copy steps, then apply specializations
        stepDict[stepName][k] = merge([{'--procModifiers': 'hltClusterSplitting'}, stepDict[step][k]])

    def condition(self, fragment, stepList, key, hasHarvest):
        return any(y in key for y in run3_years) and fragment=="TTbar_14TeV"

upgradeWFs['SplittingFromHLTProdLike'] = UpgradeWorkflow_SplittingProdLike(
    steps = [
    ],
    PU = [
        'GenSimHLBeamSpot14',
        'Digi',
        'DigiTrigger',
        'HLTOnly',
        'Reco',
        'RecoFakeHLT',
        'RecoGlobal',
        'RecoNano',
        'RecoNanoFakeHLT',
        'HARVEST',
        'HARVESTFakeHLT',
        'HARVESTGlobal',
        'HARVESTNano',
        'HARVESTNanoFakeHLT',
        'MiniAOD',
        'ALCA',
        'Nano',
    ],
    suffix = '_SplittingFromHLTProdLike',
    offset = 0.1900321,
)

#
# Simulates Bias Rail in Phase-2 OT PS modules and X% random bad Strips
# in PS-s and SS sensors
#
class UpgradeWorkflow_OTInefficiency(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        if 'Digi' in step:
            stepDict[stepName][k] = merge([{'--customise': 'SimTracker/SiPhase2Digitizer/customizeForOTInefficiency.customizeSiPhase2OTInefficiency'+self.percent+'Percent'}, stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        return fragment=="TTbar_14TeV" and 'Run4' in key
# define several of them
upgradeWFs['OTInefficiency'] = UpgradeWorkflow_OTInefficiency(
    steps =  [
        'Digi',
        'DigiTrigger',
    ],
    PU =  [
        'Digi',
        'DigiTrigger',
    ],
    suffix = '_OTInefficiency',
    offset = 0.111,
)
upgradeWFs['OTInefficiency'].percent = 'Zero'

# 1% bad strips
upgradeWFs['OTInefficiency1PC'] = deepcopy(upgradeWFs['OTInefficiency'])
upgradeWFs['OTInefficiency1PC'].suffix = '_OTInefficiency1PC'
upgradeWFs['OTInefficiency1PC'].offset = 0.112
upgradeWFs['OTInefficiency1PC'].percent = 'One'

# 5% bad strips
upgradeWFs['OTInefficiency5PC'] = deepcopy(upgradeWFs['OTInefficiency'])
upgradeWFs['OTInefficiency5PC'].suffix = '_OTInefficiency5PC'
upgradeWFs['OTInefficiency5PC'].offset = 0.113
upgradeWFs['OTInefficiency5PC'].percent = 'Five'

# 10% bad strips
upgradeWFs['OTInefficiency10PC'] = deepcopy(upgradeWFs['OTInefficiency'])
upgradeWFs['OTInefficiency10PC'].suffix = '_OTInefficiency10PC'
upgradeWFs['OTInefficiency10PC'].offset = 0.114
upgradeWFs['OTInefficiency10PC'].percent = 'Ten'

#
# Simulates CROC signal shape in IT modules
#
class UpgradeWorkflow_ITSignalShape(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        if 'Digi' in step:
            stepDict[stepName][k] = merge([{'--customise': 'SimTracker/SiPhase2Digitizer/customizeForPhase2TrackerSignalShape.customizeSiPhase2ITSignalShape'}, stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        return 'Run4' in key
# define several of them
upgradeWFs['ITSignalShape'] = UpgradeWorkflow_ITSignalShape(
    steps =  [
        'Digi',
        'DigiTrigger',
    ],
    PU =  [
        'Digi',
        'DigiTrigger',
    ],
    suffix = '_ITSignalShape',
    offset = 0.141
)

# Specifying explicitly the --filein is not nice but that was the
# easiest way to "skip" the output of step2 (=premixing stage1) for
# filein (as it goes to pileup_input). It works (a bit accidentally
# though) also for "-i all" because in that case the --filein for DAS
# input is after this one in the list of command line arguments to
# cmsDriver, and gets then used in practice.
digiPremixLocalPileup = {
    "--filein": "file:step1.root",
    "--pileup_input": "file:step2.root"
}

# for premix
class UpgradeWorkflowPremix(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        # just copy steps
        stepDict[stepName][k] = merge([stepDict[step][k]])
    def setupPU_(self, step, stepName, stepDict, k, properties):
        # fastsim version
        if 'FS' in k:
            # setup for stage 1 fastsim
            if "Gen" in stepName:
                stepNamePmx = stepName.replace('Gen','Premix')
                if not stepNamePmx in stepDict: stepDict[stepNamePmx] = {}
                stepDict[stepNamePmx][k] = merge([
                    {
                        '-s': 'GEN,SIM,RECOBEFMIX,DIGI:pdigi_valid',
                        '--fast':'',
                        '--datatier': 'PREMIX',
                        '--eventcontent': 'PREMIX',
                        '--procModifiers': 'premix_stage1'
                    },
                    stepDict[stepName][k]
                ])
                if "ProdLike" in self.suffix:
                    # todo
                    pass
            # setup for stage 2 fastsim
            elif "FastSimRun3" in step:
                # go back to non-PU step version
                d = merge([stepDict[self.getStepName(step)][k]])
                if d is None: return
                tmpsteps = []
                for s in d["-s"].split(","):
                    if s == "DIGI" or "DIGI:" in s:
                        tmpsteps.extend([s, "DATAMIX"])
                    else:
                        tmpsteps.append(s)
                d = merge([{"-s"             : ",".join(tmpsteps),
                            "--datamix"      : "PreMix"},
                           d])
                if "--procModifiers" in d:
                    d["--procModifiers"] += ",premix_stage2"
                else:
                    d["--procModifiers"] = "premix_stage2"
                # for combined stage1+stage2
                if "_PMXS1S2" in self.suffix:
                    d = merge([digiPremixLocalPileup, d])
                stepDict[stepName][k] = d
            elif "HARVESTFastRun3" in step:
                # increment input step number
                stepDict[stepName][k] = merge([{'--filein':'file:step3_inDQM.root'},stepDict[stepName][k]])
        else:
            # setup for stage 1
            if "GenSim" in stepName:
                stepNamePmx = stepName.replace('GenSim','Premix')
                if not stepNamePmx in stepDict: stepDict[stepNamePmx] = {}
                stepDict[stepNamePmx][k] = merge([
                    {
                        '-s': 'GEN,SIM,DIGI:pdigi_valid',
                        '--datatier': 'PREMIX',
                        '--eventcontent': 'PREMIX',
                        '--procModifiers': 'premix_stage1'
                    },
                    stepDict[stepName][k]
                ])
                if "ProdLike" in self.suffix:
                    stepDict[stepNamePmx][k] = merge([{'-s': 'GEN,SIM,DIGI'},stepDict[stepNamePmx][k]])
            # setup for stage 2
            elif "Digi" in step or "Reco" in step:
                # go back to non-PU step version
                d = merge([stepDict[self.getStepName(step)][k]])
                if d is None: return
                if "Digi" in step:
                    tmpsteps = []
                    for s in d["-s"].split(","):
                        if s == "DIGI" or "DIGI:" in s:
                            tmpsteps.extend([s, "DATAMIX"])
                        else:
                            tmpsteps.append(s)
                    d = merge([{"-s"             : ",".join(tmpsteps),
                                "--datamix"      : "PreMix",
                                "--procModifiers": "premix_stage2"},
                               d])
                    # for combined stage1+stage2
                    if "_PMXS1S2" in self.suffix:
                        d = merge([digiPremixLocalPileup, d])
                elif "Reco" in step:
                    if "--procModifiers" in d:
                        d["--procModifiers"] += ",premix_stage2"
                    else:
                        d["--procModifiers"] = "premix_stage2"
                stepDict[stepName][k] = d
            # separate nano step now only used in ProdLike workflows for Run3/Phase2
            elif "Nano"==step:
                # go back to non-PU step version
                d = merge([stepDict[self.getStepName(step)][k]])
                if "_PMXS1S2" in self.suffix and "--filein" in d:
                    filein = d["--filein"]
                    m = re.search("step(?P<ind>\\d+)", filein)
                    if m:
                        d["--filein"] = filein.replace(m.group(), "step%d"%(int(m.group("ind"))+1))
                stepDict[stepName][k] = d
                # run2/3 WFs use Nano (not NanoPU) in PU WF
                stepDict[self.getStepName(step)][k] = merge([d])
    def condition(self, fragment, stepList, key, hasHarvest):
        if not 'PU' in key:
            return False
        if not any(y in key for y in run3_years + ['Run4']):
            return False
        if self.suffix.endswith("S1"):
            return "NuGun" in fragment
        return True
    def workflow_(self, workflows, num, fragment, stepList, key):
        fragmentTmp = fragment
        if self.suffix.endswith("S1"):
            fragmentTmp = 'PREMIXUP' + key[2:].replace("n4", "").replace("PU", "").replace("Design", "") + '_PU25'
        super(UpgradeWorkflowPremix,self).workflow_(workflows, num, fragmentTmp, stepList, key)
# Premix stage1
upgradeWFs['PMXS1'] = UpgradeWorkflowPremix(
    steps = [
    ],
    PU = [
        'Gen',
        'GenSim',
        'GenSimHLBeamSpot',
        'GenSimHLBeamSpot14',
    ],
    suffix = '_PMXS1',
    offset = 0.97,
)
# Premix stage2
upgradeWFs['PMXS2'] = UpgradeWorkflowPremix(
    steps = [],
    PU = [
        'Digi',
        'DigiTrigger',
        'RecoLocal',
        'Reco',
        'RecoFakeHLT',
        'RecoGlobal',
        'RecoGlobalFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
        'Nano',
        'FastSimRun3',
        'HARVESTFastRun3',
    ],
    suffix = '_PMXS2',
    offset = 0.98,
)
# Premix combined stage1+stage2
upgradeWFs['PMXS1S2'] = UpgradeWorkflowPremix(
    steps = [],
    PU = [
        'Gen',
        'GenSim',
        'GenSimHLBeamSpot',
        'GenSimHLBeamSpot14',
        'Digi',
        'DigiTrigger',
        'RecoLocal',
        'Reco',
        'RecoFakeHLT',
        'RecoGlobal',
        'RecoGlobalFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
        'Nano',
        'FastSimRun3',
        'HARVESTFastRun3',
    ],
    suffix = '_PMXS1S2',
    offset = 0.99,
)
# Alternative version of above w/ less PU for PR tests
class UpgradeWorkflowAdjustPU(UpgradeWorkflowPremix):
    def setupPU_(self, step, stepName, stepDict, k, properties):
        # adjust first, so it gets copied into new Premix step
        if '--pileup' in stepDict[stepName][k]:
            stepDict[stepName][k]['--pileup'] = 'AVE_50_BX_25ns_m3p3'
        super(UpgradeWorkflowAdjustPU,self).setupPU_(step, stepName, stepDict, k, properties)
    def condition(self, fragment, stepList, key, hasHarvest):
        # restrict to phase2
        return super(UpgradeWorkflowAdjustPU,self).condition(fragment, stepList, key, hasHarvest) and 'Run4' in key
upgradeWFs['PMXS1S2PR'] = UpgradeWorkflowAdjustPU(
    steps = [],
    PU = [
        'GenSim',
        'GenSimHLBeamSpot',
        'GenSimHLBeamSpot14',
        'Digi',
        'DigiTrigger',
        'RecoLocal',
        'Reco',
        'RecoFakeHLT',
        'RecoGlobal',
        'RecoGlobalFakeHLT',
        'Nano',
        'HARVEST',
        'HARVESTFakeHLT',
        'HARVESTGlobal',
        'HARVESTGlobalFakeHLT',
    ],
    suffix = '_PMXS1S2PR',
    offset = 0.999,
)

class UpgradeWorkflowPremixProdLike(UpgradeWorkflowPremix,UpgradeWorkflow_ProdLike):
    def setup_(self, step, stepName, stepDict, k, properties):
        # copy steps, then apply specializations
        UpgradeWorkflowPremix.setup_(self, step, stepName, stepDict, k, properties)
        UpgradeWorkflow_ProdLike.setup_(self, step, stepName, stepDict, k, properties)
        #
        if 'Digi' in step:
            d = merge([stepDict[self.getStepName(step)][k]])
            tmpsteps = []
            for s in d["-s"].split(","):
                if "DIGI:pdigi_valid" in s:
                    tmpsteps.append("DIGI")
                else:
                    tmpsteps.append(s)
            d = merge([{"-s" : ",".join(tmpsteps),
                        "--eventcontent": "PREMIXRAW"},
                       d])
            stepDict[stepName][k] = d
    def condition(self, fragment, stepList, key, hasHarvest):
        # use both conditions
        return UpgradeWorkflowPremix.condition(self, fragment, stepList, key, hasHarvest) and UpgradeWorkflow_ProdLike.condition(self, fragment, stepList, key, hasHarvest)
# premix stage2
upgradeWFs['PMXS2ProdLike'] = UpgradeWorkflowPremixProdLike(
    steps = [],
    PU = [
        'Digi',
        'DigiTrigger',
        'RecoLocal',
        'Reco',
        'RecoFakeHLT',
        'RecoGlobal',
        'RecoGlobalFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
        'Nano',
        'HARVEST',
        'HARVESTFakeHLT',
        'HARVESTGlobal',
        'HARVESTGlobalFakeHLT',
        'HARVESTNano',
        'HARVESTNanoFakeHLT',
        'MiniAOD',
        'ALCA',
    ],
    suffix = '_PMXS2ProdLike',
    offset = 0.9821,
)
# premix combined stage1+stage2
upgradeWFs['PMXS1S2ProdLike'] = UpgradeWorkflowPremixProdLike(
    steps = [],
    PU = [
        'GenSim',
        'GenSimHLBeamSpot',
        'GenSimHLBeamSpot14',
        'Digi',
        'DigiTrigger',
        'RecoLocal',
        'Reco',
        'RecoFakeHLT',
        'RecoGlobal',
        'RecoGlobalFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
        'Nano',
        'HARVEST',
        'HARVESTFakeHLT',
        'HARVESTGlobal',
        'HARVESTGlobalFakeHLT',
        'HARVESTNano',
        'HARVESTNanoFakeHLT',
        'MiniAOD',
        'ALCA',
    ],
    suffix = '_PMXS1S2ProdLike',
    offset = 0.9921,
)

class UpgradeWorkflowHybridPU(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        if 'MinBias' in step:
            stepMap = {
                'MinBias': 'MinBiasFSRun3', 'MinBias13': 'MinBiasFSRun3',
                'MinBiasHLBeamSpot': 'MinBiasFSRun4', 'MinBiasHLBeamSpot14': 'MinBiasFSRun4',
            }
            if 'S1S2' in self.suffix:
                # swap to FastSim version of MinBias
                # remove unnecessary step
                stepDict[stepName][k] = merge([{'-s': 'GEN,SIM', '--datatier': 'GEN-SIM'},stepDict[stepMap[step]][k]])
            else:
                # remove local PU step
                stepDict[stepName][k] = None
        else:
            # just copy steps
            stepDict[stepName][k] = merge([stepDict[step][k]])
    def setupPU_(self, step, stepName, stepDict, k, properties):
        # include modifier in all subsequent steps in case any of them use PU replay
        if "--procModifiers" in stepDict[stepName][k]:
            stepDict[stepName][k]["--procModifiers"] += ",fastSimPU"
        else:
            stepDict[stepName][k]["--procModifiers"] = "fastSimPU"

        stepDict[stepName][k] = merge([{'--pileup_input': f'file:{localPUname}'}, stepDict[stepName][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        return (fragment=='TTbar_14TeV' and 'PU' in key and key.startswith('202') and not 'FS' in key)
# stage1 is just FastSim MinBias, no separate workflow needed
# HybridPU stage2
upgradeWFs['HybridPUS2'] = UpgradeWorkflowHybridPU(
    steps = [
        'MinBias13',
        'MinBias',
        'MinBiasHLBeamSpot',
        'MinBiasHLBeamSpot14',
    ],
    PU = [
        'Digi',
        'DigiTrigger',
    ],
    suffix = '_HybridPUS2',
    offset = 0.95,
)
# HybridPU combined stage1+stage2
upgradeWFs['HybridPUS1S2'] = UpgradeWorkflowHybridPU(
    steps = [
        'MinBias13',
        'MinBias',
        'MinBiasHLBeamSpot',
        'MinBiasHLBeamSpot14',
    ],
    PU = [
        'Digi',
        'DigiTrigger',
        'RecoLocal',
        'Reco',
        'RecoFakeHLT',
        'RecoGlobal',
        'RecoGlobalFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
        'Nano',
        'HARVESTNano',
        'HARVESTNanoFakeHLT',
        'ALCA',
    ],
    suffix = '_HybridPUS1S2',
    offset = 0.96,
)

class UpgradeWorkflow_Run3FStrackingOnly(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        if 'HARVESTFastRun3' in step:
            stepDict[stepName][k] = merge([{'-s':'HARVESTING:@trackingOnlyValidation+@trackingOnlyDQM',
                                            '--fast':'',
                                            '--filein':'file:step1_inDQM.root'}, stepDict[step][k]])
        else:
            stepDict[stepName][k] = merge([stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        return fragment=="TTbar_14TeV" and ('FS' in key)
upgradeWFs['Run3FStrackingOnly'] = UpgradeWorkflow_Run3FStrackingOnly(
    steps = [
        'Gen',
        'FastSimRun3',
        'HARVESTFastRun3'
    ],
    PU = [
        'FastSimRun3',
        'HARVESTFastRun3'
    ],
    suffix = '_Run3FSTrackingOnly',
    offset = 0.302,
)

class UpgradeWorkflow_Run3FSMBMixing(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        if 'Gen' in step and 'GenOnly' not in step:
            stepDict[stepName][k] = merge([{'-s':'GEN,SIM,RECOBEFMIX',
                                            '--fast':'',
                                            '--eventcontent':'FASTPU',
                                            '--datatier':'GEN-SIM-RECO',
                                            '--relval':'27000,3000'}, stepDict[step][k]])
        else:
            stepDict[stepName][k] = None
    def condition(self, fragment, stepList, key, hasHarvest):
        return ('FS' in key) and fragment=="MinBias_14TeV"
upgradeWFs['Run3FSMBMixing'] = UpgradeWorkflow_Run3FSMBMixing(
    steps = [
        'Gen',
        'FastSimRun3',
        'HARVESTFastRun3'
    ],
    PU = [],
    suffix = '_Run3FSMBMixing',
    offset = 0.303,
)


class UpgradeWorkflow_DD4hep(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        if 'Phase2' in stepDict[step][k]['--era']:
            dd4hepGeom="DD4hep"
            dd4hepGeom+=stepDict[step][k]['--geometry']
            stepDict[stepName][k] = merge([{'--geometry' : dd4hepGeom, '--procModifiers': 'dd4hep'}, stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        return ('Run4' in key) and ('FS' not in key)
upgradeWFs['DD4hep'] = UpgradeWorkflow_DD4hep(
    steps = [
        'GenSim',
        'GenSimHLBeamSpot',
        'GenSimHLBeamSpot14',
        'Digi',
        'DigiTrigger',
        'Reco',
        'RecoFakeHLT',
        'RecoGlobal',
        'RecoGlobalFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
        'HARVEST',
        'HARVESTFakeHLT',
        'HARVESTGlobal',
        'HARVESTGlobalFakeHLT',
        'HARVESTNano',
        'HARVESTNanoFakeHLT',
        'ALCA',
    ],
    PU = [],
    suffix = '_DD4hep',
    offset = 0.911,
)
upgradeWFs['DD4hep'].allowReuse = False

#This workflow is now obsolete, it becomes default for Run-3.
#Keep it for future use in Phase-2, then delete
class UpgradeWorkflow_DD4hepDB(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        if 'Run3' in stepDict[step][k]['--era'] and 'Fast' not in stepDict[step][k]['--era']:
            stepDict[stepName][k] = merge([{'--conditions': 'auto:phase1_2022_realistic', '--geometry': 'DB:Extended'}, stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        return fragment=="TTbar_14TeV" and '2022' in key and 'FS' not in key
upgradeWFs['DD4hepDB'] = UpgradeWorkflow_DD4hepDB(
    steps = [
        'GenSim',
        'GenSimHLBeamSpot',
        'GenSimHLBeamSpot14',
        'Digi',
        'DigiTrigger',
        'Reco',
        'RecoFakeHLT',
        'RecoGlobal',
        'RecoGlobalFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
        'HARVEST',
        'HARVESTFakeHLT',
        'HARVESTGlobal',
        'HARVESTGlobalFakeHLT',
        'HARVESTNano',
        'HARVESTNanoFakeHLT',
        'ALCA',
    ],
    PU = [],
    suffix = '_DD4hepDB',
    offset = 0.912,
)
upgradeWFs['DD4hepDB'].allowReuse = False

class UpgradeWorkflow_DDDDB(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        the_era = stepDict[step][k]['--era']
        exclude = ['2026','2025','2024','2023','Fast','Pb']
        if 'Run3' in the_era and not any(e in the_era for e in exclude):
            # retain any other eras
            tmp_eras = the_era.split(',')
            tmp_eras[tmp_eras.index("Run3")] = 'Run3_DDD'
            tmp_eras = ','.join(tmp_eras)
            stepDict[stepName][k] = merge([{'--conditions': 'auto:phase1_2022_realistic_ddd', '--geometry': 'DB:Extended', '--era': tmp_eras}, stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        return fragment=="TTbar_14TeV" and '2022' in key and 'FS' not in key and "HI" not in key
upgradeWFs['DDDDB'] = UpgradeWorkflow_DDDDB(
    steps = [
        'GenSim',
        'GenSimHLBeamSpot',
        'GenSimHLBeamSpot14',
        'Digi',
        'DigiTrigger',
        'Reco',
        'RecoFakeHLT',
        'RecoGlobal',
        'RecoGlobalFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
        'HARVEST',
        'HARVESTFakeHLT',
        'HARVESTGlobal',
        'HARVESTGlobalFakeHLT',
        'HARVESTNano',
        'HARVESTNanoFakeHLT',
        'ALCA',
    ],
    PU = [],
    suffix = '_DDDDB',
    offset = 0.914,
)
upgradeWFs['DDDDB'].allowReuse = False

# SIM from a GenHDF5 file holding the baseline's own GEN events
class UpgradeWorkflow_GenHDF5(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        if 'GenSim' in step:
            stepDict[stepName][k] = merge([{'-s': 'SIM', '--customise': 'GeneratorInterface/GenHDF5Interface/customise.simFromHDF5RelVal'}, stepDict[step][k]])
        elif 'Digi' in step:
            # keep the generator truth from the file: no genParticles rebuild from the SIM-level HepMC
            stepDict[stepName][k] = merge([{'--customise': 'GeneratorInterface/GenHDF5Interface/customise.digiFromHDF5'}, stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        return fragment == 'TTbar_14TeV' and key == '2025'
upgradeWFs['GenHDF5'] = UpgradeWorkflow_GenHDF5(
    steps = [
        'GenSim',
        'Digi',
    ],
    PU = [],
    suffix = '_FromHDF5',
    offset = 0.86,
)
upgradeWFs['GenHDF5'].allowReuse = False

class UpgradeWorkflow_SonicTriton(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        stepDict[stepName][k] = merge([{'--procModifiers': 'allSonicTriton'}, stepDict[step][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        return ((fragment=='TTbar_13' or fragment=='TTbar_14TeV') and key.startswith('202')) \
            or (fragment=='TTbar_14TeV' and 'Run4' in key)
upgradeWFs['SonicTriton'] = UpgradeWorkflow_SonicTriton(
    steps = [
        'GenSim',
        'GenSimHLBeamSpot',
        'GenSimHLBeamSpot14',
        'Digi',
        'DigiTrigger',
        'Reco',
        'RecoFakeHLT',
        'RecoGlobal',
        'RecoGlobalFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
        'HARVEST',
        'HARVESTFakeHLT',
        'HARVESTGlobal',
        'HARVESTGlobalFakeHLT',
        'HARVESTNano',
        'HARVESTNanoFakeHLT',
        'ALCA',
    ],
    PU = [
        'GenSim',
        'GenSimHLBeamSpot',
        'GenSimHLBeamSpot14',
        'Digi',
        'DigiTrigger',
        'Reco',
        'RecoFakeHLT',
        'RecoGlobal',
        'RecoGlobalFakeHLT',
        'RecoNano',
        'RecoNanoFakeHLT',
        'HARVEST',
        'HARVESTFakeHLT',
        'HARVESTGlobal',
        'HARVESTGlobalFakeHLT',
        'HARVESTNano',
        'HARVESTNanoFakeHLT',
        'ALCA',
    ],
    suffix = '_SonicTriton',
    offset = 0.9001,
)

class UpgradeWorkflow_Phase2_HeavyIon(UpgradeWorkflow):
    def setup_(self, step, stepName, stepDict, k, properties):
        stepDict[stepName][k] = merge([{'--procModifiers': 'phase2_pp_on_AA'}, stepDict[step][k]])
        # override '-n' setting from PUDataSets in relval_steps.py
        stepDict[stepName][k] = merge([{'-n':'1'}, stepDict[step][k]])
        if 'GenSim' in step:
            stepDict[stepName][k] = merge([{'--conditions': stepDict[step][k]["--conditions"].replace('_13TeV',''), '-n': 1}, stepDict[stepName][k]])
        elif 'Digi' in step:
            stepDict[stepName][k] = merge([{'-s': stepDict[step][k]["-s"].replace("DIGI:pdigi_valid","DIGI:pdigi_hi"), '--pileup': 'HiMixNoPU'}, stepDict[stepName][k]])
    def condition(self, fragment, stepList, key, hasHarvest):
        return fragment=='HydjetQMinBias_5519GeV' and 'Run4' in key and 'PU' not in key

upgradeWFs['Phase2_HeavyIon'] = UpgradeWorkflow_Phase2_HeavyIon(
    steps = [
        'GenSimHLBeamSpot',
        'DigiTrigger',
        'RecoGlobal',
        'HARVESTGlobal',
        'ALCAPhase2'
    ],
    PU = [],
    suffix = '_hi',
    offset = 0.85,
)

# RPC development WF
class UpgradeWorkflow_rpcDevel(UpgradeWorkflow):
    def __init__(self, digi = {}, reco = {}, harvest = {}, **kwargs):
        super(UpgradeWorkflow_rpcDevel, self).__init__(
            steps = [
                'DigiTrigger',
                'RecoGlobal',
                'RecoGlobalFakeHLT',
                'HARVESTGlobal',
                'HARVESTGlobalFakeHLT',
                'ALCAPhase2',
            ],
            PU = [
                'DigiTrigger',
                'RecoGlobal',
                'RecoGlobalFakeHLT',
                'HARVESTGlobal',
                'HARVESTGlobalFakeHLT',
                'ALCAPhase2',
            ],
            **kwargs
        )
        self.__digi = digi
        self.__reco = reco
        self.__harvest = harvest

    def setup_(self, step, stepName, stepDict, k, properties):
        # run the RPC Phase2 devel modules
        mods = {'--era': stepDict[step][k]['--era'] + ',phase2_rpc_devel'}
        # temporarily skip RECO, HARVEST and ALCA
        if 'Digi' in step:
            mods |= self.__digi
            stepDict[stepName][k] = merge([mods, stepDict[step][k]])
        elif 'Reco' in step:
            stepDict[stepName][k] = None
        elif 'HARVEST' in step:
            stepDict[stepName][k] = None
        elif 'ALCA' in step or 'Nano'==step:
            stepDict[stepName][k] = None

    def condition(self, fragment, stepList, key, hasHarvest):
        return fragment == "TTbar_14TeV" and 'Run4' in key


upgradeWFs['rpcDevel'] = UpgradeWorkflow_rpcDevel(
    suffix = '_rpcDevel',
    offset = 0.62,
)

# check for duplicates in offsets or suffixes
offsets  = [specialWF.offset for specialType,specialWF in upgradeWFs.items()]
suffixes = [specialWF.suffix for specialType,specialWF in upgradeWFs.items()]

dups = check_dups(offsets)
if len(dups)>0:
    raise ValueError("Duplicate special workflow offsets not allowed: "+','.join([str(x) for x in dups]))

dups = check_dups(suffixes)
if len(dups)>0:
    raise ValueError("Duplicate special workflow suffixes not allowed: "+','.join([str(x) for x in dups]))

upgradeProperties = {}

upgradeProperties[2017] = {
    '2017' : {
        'Geom' : 'DB:Extended',
        'GT' : 'auto:phase1_2017_realistic',
        'HLTmenu': '@relval2017',
        'Era' : 'Run2_2017',
        'ScenToRun' : ['GenSim','Digi','RecoFakeHLT','HARVESTFakeHLT','ALCA','Nano'],
    },
    '2017Design' : {
        'Geom' : 'DB:Extended',
        'GT' : 'auto:phase1_2017_design',
        'HLTmenu': '@relval2017',
        'Era' : 'Run2_2017',
        'BeamSpot': 'DBdesign',
        'ScenToRun' : ['GenSim','Digi','RecoFakeHLT','HARVESTFakeHLT'],
    },
    '2018' : {
        'Geom' : 'DB:Extended',
        'GT' : 'auto:phase1_2018_realistic',
        'HLTmenu': '@relval2018',
        'Era' : 'Run2_2018',
        'BeamSpot': 'DBrealistic',
        'ScenToRun' : ['GenSim','Digi','RecoFakeHLT','HARVESTFakeHLT','ALCA','Nano'],
    },
    '2018Design' : {
        'Geom' : 'DB:Extended',
        'GT' : 'auto:phase1_2018_design',
        'HLTmenu': '@relval2018',
        'Era' : 'Run2_2018',
        'BeamSpot': 'DBdesign',
        'ScenToRun' : ['GenSim','Digi','RecoFakeHLT','HARVESTFakeHLT'],
    },
    '2022' : {
        'Geom' : 'DB:Extended',
        'GT' : 'auto:phase1_2022_realistic',
        'HLTmenu': '@relval2022',
        'Era' : 'Run3',
        'BeamSpot': 'DBrealistic',
        'ScenToRun' : ['GenSim','Digi','RecoNanoFakeHLT','HARVESTNanoFakeHLT','ALCA'],
    },
    '2022Design' : {
        'Geom' : 'DB:Extended',
        'GT' : 'auto:phase1_2022_design',
        'HLTmenu': '@relval2022',
        'Era' : 'Run3',
        'BeamSpot': 'DBdesign',
        'ScenToRun' : ['GenSim','Digi','RecoNanoFakeHLT','HARVESTNanoFakeHLT'],
    },
    '2023' : {
        'Geom' : 'DB:Extended',
        'GT' : 'auto:phase1_2023_realistic',
        'HLTmenu': '@relval2023',
        'Era' : 'Run3_2023',
        'BeamSpot': 'DBrealistic',
        'ScenToRun' : ['GenSim','Digi','RecoNanoFakeHLT','HARVESTNanoFakeHLT','ALCA'],
    },
    '2024' : {
        'Geom' : 'DB:Extended',
        'GT' : 'auto:phase1_2024_realistic',
        'HLTmenu': '@relval2024',
        'Era' : 'Run3_2024',
        'BeamSpot': 'DBrealistic',
        'ScenToRun' : ['GenSim','Digi','RecoNanoFakeHLT','HARVESTNanoFakeHLT','ALCA'],
    },
    '2024HLTOnDigi' : {
        'Geom' : 'DB:Extended',
        'GT' : 'auto:phase1_2024_realistic',
        'HLTmenu': '@relval2024',
        'Era' : 'Run3',
        'BeamSpot': 'DBrealistic',
        'ScenToRun' : ['GenSim','DigiNoHLT','HLTOnly','RecoNanoFakeHLT','HARVESTNanoFakeHLT','ALCA'],
    },
    '2022FS' : {
        'Geom' : 'DB:Extended',
        'GT' : 'auto:phase1_2022_realistic',
        'HLTmenu': '@relval2022',
        'Era' : 'Run3',
        'BeamSpot': 'DBrealistic',
        'ScenToRun' : ['Gen','FastSimRun3','HARVESTFastRun3'],
    },
    '2022postEE' : {
        'Geom' : 'DB:Extended',
        'GT' : 'auto:phase1_2022_realistic_postEE',
        'HLTmenu': '@relval2022',
        'Era' : 'Run3',
        'BeamSpot': 'DBrealistic',
        'ScenToRun' : ['GenSim','Digi','RecoNanoFakeHLT','HARVESTNanoFakeHLT','ALCA'],
    },
    '2023FS' : {
        'Geom' : 'DB:Extended',
        'GT' : 'auto:phase1_2023_realistic',
        'HLTmenu': '@relval2023',
        'Era' : 'Run3_2023',
        'BeamSpot': 'DBrealistic',
        'ScenToRun' : ['Gen','FastSimRun3','HARVESTFastRun3'],
    },
    '2022HI' : {
        'Geom' : 'DB:Extended',
        'GT':'auto:phase1_2022_realistic_hi',
        'HLTmenu': '@fake2',
        'Era':'Run3_pp_on_PbPb',
        'BeamSpot': 'DBrealistic',
        'ScenToRun' : ['GenSim','Digi','RecoNano','HARVESTNano','ALCA'],
    },
    '2022HIRP' : {
        'Geom' : 'DB:Extended',
        'GT':'auto:phase1_2022_realistic_hi',
        'HLTmenu': '@fake2',
        'Era':'Run3_pp_on_PbPb_approxSiStripClusters',
        'BeamSpot': 'DBrealistic',
        'ScenToRun' : ['GenSim','Digi','RecoNano','HARVESTNano','ALCA'],
    },
    '2023HI' : {
        'Geom' : 'DB:Extended',
        'GT':'auto:phase1_2023_realistic_hi',
        'HLTmenu': '@fake2',
        'Era':'Run3_pp_on_PbPb',
        'BeamSpot': 'DBrealistic',
        'ScenToRun' : ['GenSim','Digi','RecoNano','HARVESTNano','ALCA'],
    },
    '2023HIRP' : {
        'Geom' : 'DB:Extended',
        'GT':'auto:phase1_2023_realistic_hi',
        'HLTmenu': '@fake2',
        'Era':'Run3_pp_on_PbPb_approxSiStripClusters',
        'BeamSpot': 'DBrealistic',
        'ScenToRun' : ['GenSim','Digi','RecoNano','HARVESTNano','ALCA'],
    },
    '2024GenOnly' : {
        'Geom' : 'DB:Extended',
        'GT' : 'auto:phase1_2024_realistic',
        'Era' : 'Run3',
        'BeamSpot': 'DBrealistic',
        'ScenToRun' : ['Gen'],
    },
    '2024SimOnGen' : {
        'Geom' : 'DB:Extended',
        'GT' : 'auto:phase1_2024_realistic',
        'HLTmenu': '@relval2024',
        'Era' : 'Run3',
        'BeamSpot': 'DBrealistic',
        'ScenToRun' : ['Gen','Sim','Digi','RecoNanoFakeHLT','HARVESTNanoFakeHLT','ALCA'],
    },
    '2024FS' : {
        'Geom' : 'DB:Extended',
        'GT' : 'auto:phase1_2024_realistic',
        'HLTmenu': '@relval2024',
        'Era' : 'Run3_2024',
        'BeamSpot': 'DBrealistic',
        'ScenToRun' : ['Gen','FastSimRun3','HARVESTFastRun3'],
    },
    '2025' : {
        'Geom' : 'DB:Extended',
        'GT' : 'auto:phase1_2025_realistic',
        'HLTmenu': '@relval2025',
        'Era' : 'Run3_2025',
        'BeamSpot': 'DBrealistic',
        'ScenToRun' : ['GenSim','Digi','RecoNanoFakeHLT','HARVESTNanoFakeHLT','ALCA'],
    },
    '2025HLTOnDigi' : {
        'Geom' : 'DB:Extended',
        'GT' : 'auto:phase1_2025_realistic',
        'HLTmenu': '@relval2025',
        'Era' : 'Run3_2025',
        'BeamSpot': 'DBrealistic',
        'ScenToRun' : ['GenSim','DigiNoHLT','HLTOnly','RecoNanoFakeHLT','HARVESTNanoFakeHLT','ALCA'],
    },
    '2025GenOnly' : {
        'Geom' : 'DB:Extended',
        'GT' : 'auto:phase1_2025_realistic',
        'HLTmenu': '@relval2025',
        'Era' : 'Run3_2025',
        'BeamSpot': 'DBrealistic',
        'ScenToRun' : ['Gen'],
    },
    '2025SimOnGen' : {
        'Geom' : 'DB:Extended',
        'GT' : 'auto:phase1_2025_realistic',
        'HLTmenu': '@relval2025',
        'Era' : 'Run3_2025',
        'BeamSpot': 'DBrealistic',
        'ScenToRun' : ['Gen','Sim','Digi','RecoNanoFakeHLT','HARVESTNanoFakeHLT','ALCA'],
    },
    '2025FS' : {
        'Geom' : 'DB:Extended',
        'GT' : 'auto:phase1_2025_realistic',
        'HLTmenu': '@relval2025',
        'Era' : 'Run3_2025',
        'BeamSpot': 'DBrealistic',
        'ScenToRun' : ['Gen','FastSimRun3','HARVESTFastRun3'],
    },
    #### 2026
    '2026' : {
        'Geom' : 'DB:Extended',
        'GT' : 'auto:phase1_2026_realistic',
        'HLTmenu': '@relval2026',
        'Era' : 'Run3_2026',
        'BeamSpot': 'DBrealistic',
        'ScenToRun' : ['GenSim','Digi','RecoNano','HARVESTNano','ALCA'],
    },
    '2026HLTOnDigi' : {
        'Geom' : 'DB:Extended',
        'GT' : 'auto:phase1_2026_realistic',
        'HLTmenu': '@relval2026',
        'Era' : 'Run3_2026',
        'BeamSpot': 'DBrealistic',
        'ScenToRun' : ['GenSim','DigiNoHLT','HLTOnly','RecoNano','HARVESTNano','ALCA'],
    },
    '2026GenOnly' : {   
        'Geom' : 'DB:Extended',
        'GT' : 'auto:phase1_2026_realistic',
        'HLTmenu': '@relval2026',
        'Era' : 'Run3_2026',
        'BeamSpot': 'DBrealistic',
        'ScenToRun' : ['Gen'],
    },
    '2026SimOnGen' : {
        'Geom' : 'DB:Extended',
        'GT' : 'auto:phase1_2026_realistic',
        'HLTmenu': '@relval2026',
        'Era' : 'Run3_2026',
        'BeamSpot': 'DBrealistic',
        'ScenToRun' : ['Gen','Sim','Digi','RecoNano','HARVESTNano','ALCA'],
    },
    '2026FS' : {
        'Geom' : 'DB:Extended',
        'GT' : 'auto:phase1_2026_realistic',
        'HLTmenu': '@relval2026',
        'Era' : 'Run3_2026',
        'BeamSpot': 'DBrealistic',
        'ScenToRun' : ['Gen','FastSimRun3','HARVESTFastRun3'],
    }
}

# standard PU sequences
for key in list(upgradeProperties[2017].keys()):
    if "GenOnly" in key:
        continue
    upgradeProperties[2017][key+'PU'] = deepcopy(upgradeProperties[2017][key])
    if 'FS' not in key:
        # update ScenToRun list
        scenToRun = upgradeProperties[2017][key+'PU']['ScenToRun']
        for idx,val in enumerate(scenToRun):
            # Digi -> DigiPU, Reco* -> Reco*PU, HARVEST* -> HARVEST*PU
            scenToRun[idx] += 'PU'*(val.startswith('Digi') or val.startswith('Reco') or val.startswith('HARVEST'))
        # remove ALCA
        upgradeProperties[2017][key+'PU']['ScenToRun'] = [foo for foo in scenToRun if foo != 'ALCA']
        # insert minbias at beginning
        upgradeProperties[2017][key+'PU']['ScenToRun'].insert(0, 'MinBias13' if key.startswith('201') else 'MinBias')
    else:
        upgradeProperties[2017][key+'PU']['ScenToRun'] = ['MinBiasFSRun3','Gen','FastSimRun3PU','HARVESTFastRun3PU']

upgradeProperties['Run4'] = {
    'Run4D104' : {
        'Geom' : 'ExtendedRun4D104',
        'HLTmenu': '@relvalRun4',
        'GT' : 'auto:phase2_realistic_T35',
        'Era' : 'Phase2C22I13M9',
        'ScenToRun' : ['GenSimHLBeamSpot','DigiTrigger','RecoGlobal', 'HARVESTGlobal', 'ALCAPhase2'],
    },
    'Run4D110' : {
        'Geom' : 'ExtendedRun4D110',
        'HLTmenu': '@relvalRun4',
        'GT' : 'auto:phase2_realistic_T35',
        'Era' : 'Phase2C17I13M9',
        'ScenToRun' : ['GenSimHLBeamSpot','DigiTrigger','RecoGlobal', 'HARVESTGlobal', 'ALCAPhase2'],
    },
   'Run4D111' : {
        'Geom' : 'ExtendedRun4D111',
        'HLTmenu': '@relvalRun4',
        'GT' : 'auto:phase2_realistic_T36',
        'Era' : 'Phase2C22I13M9',
        'ScenToRun' : ['GenSimHLBeamSpot','DigiTrigger','RecoGlobal', 'HARVESTGlobal', 'ALCAPhase2'],
    },
    'Run4D112' : {
        'Geom' : 'ExtendedRun4D112',
        'HLTmenu': '@relvalRun4',
        'GT' : 'auto:phase2_realistic_T37',
        'Era' : 'Phase2C22I13M9',
        'ScenToRun' : ['GenSimHLBeamSpot','DigiTrigger','RecoGlobal', 'HARVESTGlobal', 'ALCAPhase2'],
    },
    'Run4D113' : {
        'Geom' : 'ExtendedRun4D113',
        'HLTmenu': '@relvalRun4',
        'GT' : 'auto:phase2_realistic_T38',
        'Era' : 'Phase2C22I13M9',
        'ScenToRun' : ['GenSimHLBeamSpot','DigiTrigger','RecoGlobal', 'HARVESTGlobal', 'ALCAPhase2'],
    },
    'Run4D114' : {
        'Geom' : 'ExtendedRun4D114',
        'HLTmenu': '@relvalRun4',
        'GT' : 'auto:phase2_realistic_T35',
        'Era' : 'Phase2C17I13M9',
        'ScenToRun' : ['GenSimHLBeamSpot','DigiTrigger','RecoGlobal', 'HARVESTGlobal', 'ALCAPhase2'],
    },
    'Run4D110GenOnly' : {
        'Geom' : 'ExtendedRun4D110',
        'BeamSpot' : 'DBrealisticHLLHC',
        'GT' : 'auto:phase2_realistic_T35',
        'Era' : 'Phase2C17I13M9',
        'ScenToRun' : ['GenHLBeamSpot'],
    },
    'Run4D110SimOnGen' : {
        'Geom' : 'ExtendedRun4D110',
        'HLTmenu': '@relvalRun4',
        'BeamSpot' : 'DBrealisticHLLHC',
        'GT' : 'auto:phase2_realistic_T35',
        'Era' : 'Phase2C17I13M9',
        'ScenToRun' : ['GenHLBeamSpot','Sim','DigiTrigger','RecoGlobal', 'HARVESTGlobal', 'ALCAPhase2'],
    },
    'Run4D115' : {
        'Geom' : 'ExtendedRun4D115',
        'HLTmenu': '@relvalRun4',
        'GT' : 'auto:phase2_realistic_T35',
        'Era' : 'Phase2C20I13M9',
        'ScenToRun' : ['GenSimHLBeamSpot','DigiTrigger','RecoGlobal', 'HARVESTGlobal', 'ALCAPhase2'],
    },
    'Run4D120' : {
        'Geom' : 'ExtendedRun4D120',
        'HLTmenu': '@relvalRun4',
        'GT' : 'auto:phase2_realistic_T35',
        'Era' : 'Phase2C26I13M9',
        'ScenToRun' : ['GenSimHLBeamSpot','DigiTrigger','RecoGlobal', 'HARVESTGlobal', 'ALCAPhase2'],
    },
    'Run4D121' : {
        'Geom' : 'ExtendedRun4D121',
        'HLTmenu': '@relvalRun4',
        'GT' : 'auto:phase2_realistic_T35',
        'Era' : 'Phase2C22I13M9',
        'ScenToRun' : ['GenSimHLBeamSpot','DigiTrigger','RecoGlobal', 'HARVESTGlobal', 'ALCAPhase2'],
    },
    'Run4D122' : {
        'Geom' : 'ExtendedRun4D122',
        'HLTmenu': '@relvalRun4',
        'GT' : 'auto:phase2_realistic_T35',
        'Era' : 'Phase2C26I13M9',
        'ScenToRun' : ['GenSimHLBeamSpot','DigiTrigger','RecoGlobal', 'HARVESTGlobal', 'ALCAPhase2'],
    },
    'Run4D123' : {
        'Geom' : 'ExtendedRun4D123',
        'HLTmenu': '@relvalRun4',
        'GT' : 'auto:phase2_realistic_T35',
        'Era' : 'Phase2C26I13M9',
        'ScenToRun' : ['GenSimHLBeamSpot','DigiTrigger','RecoGlobal', 'HARVESTGlobal', 'ALCAPhase2'],
    },
    'Run4D124' : {
        'Geom' : 'ExtendedRun4D124',
        'HLTmenu': '@relvalRun4',
        'GT' : 'auto:phase2_realistic_T35',
        'Era' : 'Phase2C22I13M9',
        'ScenToRun' : ['GenSimHLBeamSpot','DigiTrigger','RecoGlobal', 'HARVESTGlobal', 'ALCAPhase2'],
    },
    'Run4D125' : {
        'Geom' : 'ExtendedRun4D125',
        'HLTmenu': '@relvalRun4',
        'GT' : 'auto:phase2_realistic_T35',
        'Era' : 'Phase2C22I13M9',
        'ScenToRun' : ['GenSimHLBeamSpot','DigiTrigger','RecoGlobal', 'HARVESTGlobal', 'ALCAPhase2'],
    },
    'Run4D110FS' : {
        'Geom' : 'ExtendedRun4D110',
        'HLTmenu': '@relvalRun4',
        'GT' : 'auto:phase2_realistic_T35',
        'Era' : 'Phase2C17I13M9_FastSim',
        'ScenToRun' : ['GenHLBeamSpot','FastSimRun4','HARVESTFastRun4'],
    },
    'Run4D121FS' : {
        'Geom' : 'ExtendedRun4D121',
        'HLTmenu': '@relvalRun4',
        'GT' : 'auto:phase2_realistic_T35',
        'Era' : 'Phase2C22I13M9_FastSim',
        'ScenToRun' : ['GenHLBeamSpot','FastSimRun4','HARVESTFastRun4'],
    },
    'Run4D126' : {
        'Geom' : 'ExtendedRun4D126',
        'HLTmenu': '@relvalRun4',
        'GT' : 'auto:phase2_realistic_T37',
        'Era' : 'Phase2C26I13M9',
        'ScenToRun' : ['GenSimHLBeamSpot','DigiTrigger','RecoGlobal', 'HARVESTGlobal', 'ALCAPhase2'],
    },
    'Run4D127' : {
        'Geom' : 'ExtendedRun4D127',
        'HLTmenu': '@relvalRun4',
        'GT' : 'auto:phase2_realistic_T35',
        'Era' : 'Phase2C26I13M9',
        'ScenToRun' : ['GenSimHLBeamSpot','DigiTrigger','RecoGlobal', 'HARVESTGlobal', 'ALCAPhase2'],
    },
    'Run4D128' : {
        'Geom' : 'ExtendedRun4D128',
        'HLTmenu': '@relvalRun4',
        'GT' : 'auto:phase2_realistic_T35',
        'Era' : 'Phase2C26I13M9',
        'ScenToRun' : ['GenSimHLBeamSpot','DigiTrigger','RecoGlobal', 'HARVESTGlobal', 'ALCAPhase2'],
    },
    'Run4D121GenOnly' : {
        'Geom' : 'ExtendedRun4D121',
        'BeamSpot' : 'DBrealisticHLLHC',
        'GT' : 'auto:phase2_realistic_T35',
        'Era' : 'Phase2C22I13M9',
        'ScenToRun' : ['GenHLBeamSpot'],
    },
    'Run4D121SimOnGen' : {
        'Geom' : 'ExtendedRun4D121',
        'HLTmenu': '@relvalRun4',
        'BeamSpot' : 'DBrealisticHLLHC',
        'GT' : 'auto:phase2_realistic_T35',
        'Era' : 'Phase2C22I13M9',
        'ScenToRun' : ['GenHLBeamSpot','Sim','DigiTrigger','RecoGlobal', 'HARVESTGlobal', 'ALCAPhase2'],
    },
    'Run4D129' : {
        'Geom' : 'ExtendedRun4D129',
        'HLTmenu': '@relvalRun4',
        'GT' : 'auto:phase2_realistic_T40',
        'Era' : 'Phase2C26I13M9',
        'ScenToRun' : ['GenSimHLBeamSpot','DigiTrigger','RecoGlobal', 'HARVESTGlobal', 'ALCAPhase2'],
    },
    'Run4D130' : {
        'Geom' : 'ExtendedRun4D130',
        'HLTmenu': '@relvalRun4',
        'GT' : 'auto:phase2_realistic_T41',
        'Era' : 'Phase2C26I13M9',
        'ScenToRun' : ['GenSimHLBeamSpot','DigiTrigger','RecoGlobal', 'HARVESTGlobal', 'ALCAPhase2'],
    },
}

# standard PU sequences
for key in list(upgradeProperties['Run4'].keys()):
    if "GenOnly" in key:
        continue
    upgradeProperties['Run4'][key+'PU'] = deepcopy(upgradeProperties['Run4'][key])
    if 'FS' not in key:
        upgradeProperties['Run4'][key+'PU']['ScenToRun'] = ['MinBiasHLBeamSpot','GenSimHLBeamSpot','DigiTriggerPU','RecoGlobalPU', 'HARVESTGlobalPU']
    else:
        upgradeProperties['Run4'][key+'PU']['ScenToRun'] = ['MinBiasFSRun4','GenHLBeamSpot','FastSimRun4PU','HARVESTFastRun4PU']

# for relvals
defaultDataSets = {}
for year in upgradeKeys:
    for key in upgradeKeys[year]:
        if 'PU' in key: continue
        defaultDataSets[key] = ''


class UpgradeFragment(object):
    def __init__(self, howMuch, dataset):
        self.howMuch = howMuch
        self.dataset = dataset

upgradeFragments = OrderedDict([
    ('FourMuPt_1_200_pythia8_cfi', UpgradeFragment(Kby(10,100),'FourMuPt1_200')),
    ('SingleElectronPt10_pythia8_cfi', UpgradeFragment(Kby(9,100),'SingleElectronPt10')),
    ('SingleElectronPt35_pythia8_cfi', UpgradeFragment(Kby(9,100),'SingleElectronPt35')),
    ('SingleElectronPt1000_pythia8_cfi', UpgradeFragment(Kby(9,50),'SingleElectronPt1000')),
    ('SingleGammaPt10_pythia8_cfi', UpgradeFragment(Kby(9,100),'SingleGammaPt10')),
    ('SingleGammaPt35_pythia8_cfi', UpgradeFragment(Kby(9,50),'SingleGammaPt35')),
    ('SingleMuPt1_pythia8_cfi', UpgradeFragment(Kby(25,100),'SingleMuPt1')),
    ('SingleMuPt10_Eta2p85_cfi', UpgradeFragment(Kby(9,100),'SingleMuPt10')),
    ('SingleMuPt100_Eta2p85_cfi', UpgradeFragment(Kby(9,100),'SingleMuPt100')),
    ('SingleMuPt1000_Eta2p85_cfi', UpgradeFragment(Kby(9,100),'SingleMuPt1000')),
    ('FourMuExtendedPt_1_200_pythia8_cfi', UpgradeFragment(Kby(10,100),'FourMuExtendedPt1_200')),
    ('TenMuExtendedE_0_200_pythia8_cfi', UpgradeFragment(Kby(10,100),'TenMuExtendedE_0_200')),
    ('DoubleElectronPt10Extended_pythia8_cfi', UpgradeFragment(Kby(9,100),'SingleElPt10Extended')),
    ('DoubleElectronPt35Extended_pythia8_cfi', UpgradeFragment(Kby(9,100),'SingleElPt35Extended')),
    ('DoubleElectronPt1000Extended_pythia8_cfi', UpgradeFragment(Kby(9,50),'SingleElPt1000Extended')),
    ('DoubleGammaPt10Extended_pythia8_cfi', UpgradeFragment(Kby(9,100),'SingleGammaPt10Extended')),
    ('DoubleGammaPt35Extended_pythia8_cfi', UpgradeFragment(Kby(9,50),'SingleGammaPt35Extended')),
    ('DoubleMuPt1Extended_pythia8_cfi', UpgradeFragment(Kby(25,100),'SingleMuPt1Extended')),
    ('DoubleMuPt10Extended_pythia8_cfi', UpgradeFragment(Kby(25,100),'SingleMuPt10Extended')),
    ('DoubleMuPt100Extended_pythia8_cfi', UpgradeFragment(Kby(9,100),'SingleMuPt100Extended')),
    ('DoubleMuPt1000Extended_pythia8_cfi', UpgradeFragment(Kby(9,100),'SingleMuPt1000Extended')),
    ('TenMuE_0_200_pythia8_cfi', UpgradeFragment(Kby(10,100),'TenMuE_0_200')),
    ('SinglePiE50HCAL_pythia8_cfi', UpgradeFragment(Kby(50,500),'SinglePiE50HCAL')),
    ('MinBias_13TeV_pythia8_TuneCUETP8M1_cfi', UpgradeFragment(Kby(90,100),'MinBias_13')),
    ('TTbar_13TeV_TuneCUETP8M1_cfi', UpgradeFragment(Kby(9,50),'TTbar_13')),
    ('ZEE_13TeV_TuneCUETP8M1_cfi', UpgradeFragment(Kby(9,100),'ZEE_13')),
    ('QCD_Pt_600_800_13TeV_TuneCUETP8M1_cfi', UpgradeFragment(Kby(9,50),'QCD_Pt_600_800_13')),
    ('Wjet_Pt_80_120_14TeV_TuneCUETP8M1_cfi', UpgradeFragment(Kby(9,100),'Wjet_Pt_80_120_14TeV')),
    ('Wjet_Pt_3000_3500_14TeV_TuneCUETP8M1_cfi', UpgradeFragment(Kby(9,50),'Wjet_Pt_3000_3500_14TeV')),
    ('LM1_sfts_14TeV_cfi', UpgradeFragment(Kby(9,100),'LM1_sfts_14TeV')),
    ('QCD_Pt_3000_3500_14TeV_TuneCUETP8M1_cfi', UpgradeFragment(Kby(9,50),'QCD_Pt_3000_3500_14TeV')),
    ('QCD_Pt_80_120_14TeV_TuneCUETP8M1_cfi', UpgradeFragment(Kby(9,100),'QCD_Pt_80_120_14TeV')),
    ('H200ChargedTaus_Tauola_14TeV_cfi', UpgradeFragment(Kby(9,100),'Higgs200ChargedTaus_14TeV')),
    ('JpsiMM_14TeV_TuneCUETP8M1_cfi', UpgradeFragment(Kby(66,100),'JpsiMM_14TeV')),
    ('TTbar_14TeV_TuneCP5_cfi', UpgradeFragment(Kby(9,100),'TTbar_14TeV')),
    ('WE_14TeV_TuneCUETP8M1_cfi', UpgradeFragment(Kby(9,100),'WE_14TeV')),
    ('ZTT_Tauola_All_hadronic_14TeV_TuneCP5_cfi', UpgradeFragment(Kby(9,100),'ZTT_14TeV')),
    ('H130GGgluonfusion_14TeV_TuneCUETP8M1_cfi', UpgradeFragment(Kby(9,100),'H130GGgluonfusion_14TeV')),
    ('PhotonJet_Pt_10_14TeV_TuneCUETP8M1_cfi', UpgradeFragment(Kby(9,100),'PhotonJets_Pt_10_14TeV')),
    ('QQH1352T_Tauola_14TeV_TuneCUETP8M1_cfi', UpgradeFragment(Kby(9,100),'QQH1352T_Tauola_14TeV')),
    ('MinBias_14TeV_pythia8_TuneCP5_cfi', UpgradeFragment(Kby(90,100),'MinBias_14TeV')),
    ('WToMuNu_14TeV_TuneCP5_pythia8_cfi', UpgradeFragment(Kby(9,100),'WToMuNu_14TeV')),
    ('ZMM_13TeV_TuneCUETP8M1_cfi', UpgradeFragment(Kby(18,100),'ZMM_13')),
    ('QCDForPF_14TeV_TuneCP5_cfi', UpgradeFragment(Kby(50,100),'QCD_FlatPt_15_3000HS_14')),
    ('DYToLL_M-50_14TeV_pythia8_cff', UpgradeFragment(Kby(9,100),'DYToLL_M_50_14TeV')),
    ('DYToTauTau_M-50_14TeV_pythia8_tauola_cff', UpgradeFragment(Kby(9,100),'DYtoTauTau_M_50_14TeV')),
    ('ZEE_14TeV_TuneCP5_cfi', UpgradeFragment(Kby(9,100),'ZEE_14')),
    ('QCD_Pt_80_120_13TeV_TuneCUETP8M1_cfi', UpgradeFragment(Kby(9,100),'QCD_Pt_80_120_13')),
    ('H125GGgluonfusion_13TeV_TuneCP5_cfi', UpgradeFragment(Kby(9,50),'H125GGgluonfusion_13')),
    ('QCD_Pt20toInf_MuEnrichedPt15_14TeV_TuneCP5_cff', UpgradeFragment(Kby(19565, 217391),'QCD_Pt20toInfMuEnrichPt15_14')), # effi = 4.6e-4,  local=8.000e-04
    ('ZMM_14TeV_TuneCP5_cfi', UpgradeFragment(Kby(18,100),'ZMM_14')),
    ('QCD_Pt15To7000_Flat_14TeV_TuneCP5_cff', UpgradeFragment(Kby(9,50),'QCD_Pt15To7000_Flat_14')),
    ('H125GGgluonfusion_14TeV_TuneCP5_cfi', UpgradeFragment(Kby(9,50),'H125GGgluonfusion_14')),
    ('QCD_Pt_600_800_14TeV_TuneCUETP8M1_cfi', UpgradeFragment(Kby(9,50),'QCD_Pt_600_800_14')),
    ('UndergroundCosmicSPLooseMu_cfi', UpgradeFragment(Kby(9,50),'CosmicsSPLoose')),
    ('BeamHalo_13TeV_cfi', UpgradeFragment(Kby(9,50),'BeamHalo_13')),
    ('H200ChargedTaus_Tauola_13TeV_cfi', UpgradeFragment(Kby(9,50),'Higgs200ChargedTaus_13')),
    ('ADDMonoJet_13TeV_d3MD3_TuneCUETP8M1_cfi', UpgradeFragment(Kby(9,50),'ADDMonoJet_d3MD3_13')),
    ('ZpMM_13TeV_TuneCUETP8M1_cfi', UpgradeFragment(Kby(9,50),'ZpMM_13')),
    ('QCD_Pt_3000_3500_13TeV_TuneCUETP8M1_cfi', UpgradeFragment(Kby(9,50),'QCD_Pt_3000_3500_13')),
    ('WpM_13TeV_TuneCUETP8M1_cfi', UpgradeFragment(Kby(9,50),'WpM_13')),
    ('SingleNuE10_cfi', UpgradeFragment(Kby(9,50),'NuGun')),
    ('TTbarLepton_13TeV_TuneCUETP8M1_cfi', UpgradeFragment(Kby(9,50),'TTbarLepton_13')),
    ('WE_13TeV_TuneCUETP8M1_cfi', UpgradeFragment(Kby(9,50),'WE_13')),
    ('WM_13TeV_TuneCUETP8M1_cfi', UpgradeFragment(Kby(9,50),'WM_13')),
    ('ZTT_All_hadronic_13TeV_TuneCUETP8M1_cfi', UpgradeFragment(Kby(9,50),'ZTT_13')),
    ('PhotonJet_Pt_10_13TeV_TuneCUETP8M1_cfi', UpgradeFragment(Kby(9,50),'PhotonJets_Pt_10_13')),
    ('QQH1352T_13TeV_TuneCUETP8M1_cfi', UpgradeFragment(Kby(9,50),'QQH1352T_13')),
    ('Wjet_Pt_80_120_13TeV_TuneCUETP8M1_cfi', UpgradeFragment(Kby(9,50),'Wjet_Pt_80_120_13')),
    ('Wjet_Pt_3000_3500_13TeV_TuneCUETP8M1_cfi', UpgradeFragment(Kby(9,50),'Wjet_Pt_3000_3500_13')),
    ('SMS-T1tttt_mGl-1500_mLSP-100_13TeV-pythia8_cfi', UpgradeFragment(Kby(9,50),'SMS-T1tttt_mGl-1500_mLSP-100_13')),
    ('QCDForPF_13TeV_TuneCUETP8M1_cfi', UpgradeFragment(Kby(50,100),'QCD_FlatPt_15_3000HS_13')),
    ('PYTHIA8_PhiToMuMu_TuneCUETP8M1_13TeV_cff', UpgradeFragment(Kby(9,50),'PhiToMuMu_13')),
    ('RSKKGluon_m3000GeV_13TeV_TuneCUETP8M1_cff', UpgradeFragment(Kby(9,50),'RSKKGluon_m3000GeV_13')),
    ('ZpMM_2250_13TeV_TuneCUETP8M1_cfi', UpgradeFragment(Kby(9,50),'ZpMM_2250_13')),
    ('ZpEE_2250_13TeV_TuneCUETP8M1_cfi', UpgradeFragment(Kby(9,50),'ZpEE_2250_13')),
    ('ZpTT_1500_13TeV_TuneCUETP8M1_cfi', UpgradeFragment(Kby(9,50),'ZpTT_1500_13')),
    ('Upsilon1SToMuMu_forSTEAM_13TeV_TuneCUETP8M1_cfi', UpgradeFragment(Kby(9,50),'Upsilon1SToMuMu_13')),
    ('EtaBToJpsiJpsi_forSTEAM_TuneCUEP8M1_13TeV_cfi', UpgradeFragment(Kby(9,50),'EtaBToJpsiJpsi_13')),
    ('JpsiMuMu_Pt-8_forSTEAM_13TeV_TuneCUETP8M1_cfi', UpgradeFragment(Kby(3100,100000),'JpsiMuMu_Pt-8')),
    ('BuMixing_BMuonFilter_forSTEAM_13TeV_TuneCUETP8M1_cfi', UpgradeFragment(Kby(900,10000),'BuMixing_13')),
    ('HSCPstop_M_200_TuneCUETP8M1_13TeV_pythia8_cff', UpgradeFragment(Kby(9,50),'HSCPstop_M_200_13')),
    ('RSGravitonToGammaGamma_kMpl01_M_3000_TuneCUETP8M1_13TeV_pythia8_cfi', UpgradeFragment(Kby(9,50),'RSGravitonToGaGa_13')),
    ('WprimeToENu_M-2000_TuneCUETP8M1_13TeV-pythia8_cff', UpgradeFragment(Kby(9,50),'WpToENu_M-2000_13')),
    ('DisplacedSUSY_stopToBottom_M_800_500mm_TuneCP5_13TeV_pythia8_cff', UpgradeFragment(Kby(9,50),'DisplacedSUSY_stopToB_M_800_500mm_13')),
    ('TenE_E_0_200_pythia8_cfi', UpgradeFragment(Kby(9,100),'TenE_0_200')),
    ('FlatRandomPtAndDxyGunProducer_cfi', UpgradeFragment(Kby(9,100),'DisplacedMuonsDxy_0_500')),
    ('TenTau_E15to500_Eta3p1_pythia8_cfi', UpgradeFragment(Kby(9,100),'TenTau_E15to500_Eta3p1')),
    ('SinglePiPt25Eta1p7_2p7_cfi', UpgradeFragment(Kby(9,100),'SinglePiPt25Eta1p7_2p7')),
    ('SingleMuPt15Eta1p7_2p7_cfi', UpgradeFragment(Kby(9,100),'SingleMuPt15Eta1p7_2p7')),
    ('SingleGammaPt25Eta1p7_2p7_cfi', UpgradeFragment(Kby(9,100),'SingleGammaPt25Eta1p7_2p7')),
    ('SingleElectronPt15Eta1p7_2p7_cfi', UpgradeFragment(Kby(9,100),'SingleElectronPt15Eta1p7_2p7')),
    ('ZTT_All_hadronic_14TeV_TuneCP5_cfi', UpgradeFragment(Kby(9,50),'ZTT_14')),
    ('CloseByParticle_Photon_ERZRanges_cfi', UpgradeFragment(Kby(9,100),'CloseByParticleGun')),
    ('CE_E_Front_300um_cfi', UpgradeFragment(Kby(9,100),'CloseByPGun_CE_E_Front_300um')),
    ('CE_E_Front_200um_cfi', UpgradeFragment(Kby(9,100),'CloseByPGun_CE_E_Front_200um')),
    ('CE_E_Front_120um_cfi', UpgradeFragment(Kby(9,100),'CloseByPGun_CE_E_Front_120um')),
    ('CE_H_Fine_300um_cfi', UpgradeFragment(Kby(9,100),'CloseByPGun_CE_H_Fine_300um')),
    ('CE_H_Fine_200um_cfi', UpgradeFragment(Kby(9,100),'CloseByPGun_CE_H_Fine_200um')),
    ('CE_H_Fine_120um_cfi', UpgradeFragment(Kby(9,100),'CloseByPGun_CE_H_Fine_120um')),
    ('CE_H_Coarse_Scint_cfi', UpgradeFragment(Kby(9,100),'CloseByPGun_CE_H_Coarse_Scint')),
    ('CE_H_Coarse_300um_cfi', UpgradeFragment(Kby(9,100),'CloseByPGun_CE_H_Coarse_300um')),
    ('SingleElectronFlatPt2To100_cfi', UpgradeFragment(Kby(9,100),'SingleEFlatPt2To100')),
    ('SingleMuFlatPt0p7To10_cfi', UpgradeFragment(Kby(9,100),'SingleMuFlatPt0p7To10')),
    ('SingleMuFlatPt2To100_cfi', UpgradeFragment(Kby(9,100),'SingleMuFlatPt2To100')),
    ('SingleGammaFlatPt8To150_cfi', UpgradeFragment(Kby(9,100),'SingleGammaFlatPt8To150')),
    ('SinglePiFlatPt0p7To10_cfi', UpgradeFragment(Kby(9,100),'SinglePiFlatPt0p7To10')),
    ('SingleTauFlatPt2To150_cfi', UpgradeFragment(Kby(9,100),'SingleTauFlatPt2To150')),
    ('FlatRandomPtAndDxyGunProducer_MuPt2To10_cfi', UpgradeFragment(Kby(9,100),'DisplacedMuPt2To10')),
    ('FlatRandomPtAndDxyGunProducer_MuPt10To30_cfi', UpgradeFragment(Kby(9,100),'DisplacedMuPt10To30')),
    ('FlatRandomPtAndDxyGunProducer_MuPt30To100_cfi', UpgradeFragment(Kby(9,100),'DisplacedMuPt30To100')),
    ('B0ToKstarMuMu_14TeV_TuneCP5_cfi', UpgradeFragment(Kby(304,3030),'B0ToKstarMuMu_14TeV')), # 3.3%
    ('BsToEleEle_14TeV_TuneCP5_cfi', UpgradeFragment(Kby(223,2222),'BsToEleEle_14TeV')), # 4.5%
    ('BsToJpsiGamma_14TeV_TuneCP5_cfi', UpgradeFragment(Kby(2500,25000),'BsToJpsiGamma_14TeV')), # 0.4%
    ('BsToJpsiPhi_mumuKK_14TeV_TuneCP5_cfi', UpgradeFragment(Kby(910,9090),'BsToJpsiPhi_mumuKK_14TeV')), # 1.1%
    ('BsToMuMu_14TeV_TuneCP5_cfi', UpgradeFragment(Kby(313,3125),'BsToMuMu_14TeV')), # 3.2%
    ('BsToPhiPhi_KKKK_14TeV_TuneCP5_cfi', UpgradeFragment(Kby(556,5555),'BsToPhiPhi_KKKK_14TeV')), # 1.8%
    ('TauToMuMuMu_14TeV_TuneCP5_cfi', UpgradeFragment(Kby(18939,189393),'TauToMuMuMu_14TeV')), # effi = 5.280e-04
    ('BdToKstarEleEle_14TeV_TuneCP5_cfi', UpgradeFragment(Kby(206,2061),'BdToKstarEleEle_14TeV')), #effi = 4.850e-02
    ('ZpTT_1500_14TeV_TuneCP5_cfi', UpgradeFragment(Kby(9,50),'ZpTT_1500_14')),
    ('BuMixing_BMuonFilter_forSTEAM_14TeV_TuneCP5_cfi', UpgradeFragment(Kby(900,10000),'BuMixing_14')),
    ('Upsilon1SToMuMu_forSTEAM_14TeV_TuneCP5_cfi', UpgradeFragment(Kby(9,50),'Upsilon1SToMuMu_14')),
    ('TenTau_Pt10to500_Eta3p1_pythia8_cfi', UpgradeFragment(Kby(9,100),'TenTau_Pt10to500_Eta3p1')),
    ('QCD_Pt_1800_2400_14TeV_TuneCP5_cfi', UpgradeFragment(Kby(9,50), 'QCD_Pt_1800_2400_14')),
    ('DisplacedSUSY_stopToBottom_M_800_500mm_TuneCP5_14TeV_pythia8_cff', UpgradeFragment(Kby(9,50),'DisplacedSUSY_14TeV')),
    ('GluGluTo2Jets_M_300_2000_14TeV_Exhume_cff',UpgradeFragment(Kby(9,100),'GluGluTo2Jets_14TeV')),
    ('TTbarToDilepton_mt172p5_TuneCP5_14TeV_pythia8_cfi',UpgradeFragment(Kby(9,50),'TTbarToDilepton_14TeV')),
    ('QQToHToTauTau_mh125_TuneCP5_14TeV_pythia8_cfi',UpgradeFragment(Kby(9,50),'QQToHToTauTau_14TeV')),
    ('ZpToEE_m6000_TuneCP5_14TeV_pythia8_cfi',UpgradeFragment(Kby(9,50),'ZpToEE_m6000_14TeV')),
    ('ZpToMM_m6000_TuneCP5_14TeV_pythia8_cfi',UpgradeFragment(Kby(9,50),'ZpToMM_m6000_14TeV')),
    ('SMS-T1tttt_mGl-1500_mLSP-100_TuneCP5_14TeV_pythia8_cfi',UpgradeFragment(Kby(9,50),'SMS-T1tttt_14TeV')),
    ('VBFHZZ4Nu_TuneCP5_14TeV_pythia8_cfi',UpgradeFragment(Kby(9,50),'VBFHZZ4Nu_14TeV')),
    ('EtaBToJpsiJpsi_14TeV_TuneCP5_pythia8_cfi',UpgradeFragment(Kby(9,50),'EtaBToJpsiJpsi_14TeV')),
    ('WToLNu_14TeV_TuneCP5_pythia8_cfi',UpgradeFragment(Kby(21,50),'WToLNu_14TeV')),
    ('WprimeToLNu_M2000_14TeV_TuneCP5_pythia8_cfi',UpgradeFragment(Kby(21,50),'WprimeToLNu_M2000_14TeV')),
    ('DoubleMuFlatPt1p5To8_cfi', UpgradeFragment(Kby(9,100),'SingleMuFlatPt1p5To8')),
    ('DoubleElectronFlatPt1p5To8_cfi', UpgradeFragment(Kby(9,100),'SingleElectronFlatPt1p5To8')),
    ('DoubleMuFlatPt1p5To8Dxy100GunProducer_cfi', UpgradeFragment(Kby(9,100),'DisplacedMuPt1p5To8Dxy100')),
    ('DoubleMuFlatPt2To100Dxy100GunProducer_cfi', UpgradeFragment(Kby(9,100),'DisplacedMuPt2To100Dxy100')),
    ('BuToJPsiPrimeKToJPsiPiPiK_14TeV_TuneCP5_pythia8_cfi', UpgradeFragment(Kby(223,2222),'BuToJPsiPrimeKToJPsiPiPiK_14TeV')), # 5.7%
    ('Psi2SToJPsiPiPi_14TeV_TuneCP5_pythia8_cfi', UpgradeFragment(Kby(45,500),'Psi2SToJPsiPiPi_14TeV')), # 24.6%
    ('XiMinus_13p6TeV_SoftQCDInel_TuneCP5_cfi', UpgradeFragment(Kby(8000,90000),'XiMinus_13p6TeV')), #2.8%
    ('Chib1PToUpsilon1SGamma_MuFilter_TuneCP5_14TeV-pythia8_evtgen_cfi', UpgradeFragment(Kby(3600,36000),'Chib1PToUpsilon1SGamma_14TeV')), #2.8%
    ('ChicToJpsiGamma_MuFilter_TuneCP5_14TeV_pythia8_evtgen_cfi', UpgradeFragment(Kby(2000,20000),'ChicToJpsiGamma_14TeV')), #5%
    ('B0ToJpsiK0s_JMM_Filter_DGamma0_TuneCP5_13p6TeV-pythia8-evtgen_cfi',UpgradeFragment(Kby(18000,18000),'B0ToJpsiK0s_DGamma0_13p6TeV')), #2.7%
    ('DStarToD0Pi_D0ToKsPiPi_inclusive_SoftQCD_TuneCP5_13p6TeV-pythia8-evtgen',UpgradeFragment(Kby(38000,38000),'DStarToD0Pi_D0ToKsPiPi_13p6TeV')), #1.3%
    ('LbToJpsiLambda_JMM_Filter_DGamma0_TuneCP5_13p6TeV-pythia8-evtgen_cfi',UpgradeFragment(Mby(66,660000),'LbToJpsiLambda_DGamma0_13p6TeV')), #0.3%
    ('LbToJpsiXiK0sPi_JMM_Filter_DGamma0_TuneCP5_13p6TeV-pythia8-evtgen_cfi',UpgradeFragment(Mby(50,500000),'LbToJpsiXiK0sPr_DGamma0_13p6TeV')), #0.6%
    ('OmegaMinus_13p6TeV_SoftQCDInel_TuneCP5_cfi',UpgradeFragment(Mby(100,1000000),'OmegaMinus_13p6TeV')), #0.1%
    ('Hydjet_Quenched_MinBias_5020GeV_cfi', UpgradeFragment(U2000by1,'HydjetQMinBias_5020GeV')),
    ('Hydjet_Quenched_MinBias_5362GeV_cfi', UpgradeFragment(U2000by1,'HydjetQMinBias_5362GeV')),
    ('Hydjet_Quenched_MinBias_5519GeV_cfi', UpgradeFragment(U2000by1,'HydjetQMinBias_5519GeV')),
    ('SingleMuPt15Eta0_0p4_cfi', UpgradeFragment(Kby(9,100),'SingleMuPt15Eta0p_0p4')),
    ('CloseByPGun_Barrel_Front_cfi', UpgradeFragment(Kby(9,100),'CloseByPGun_Barrel_Front')),
    ('DisplacedParticleGun_cfi', UpgradeFragment(Kby(9,100),'DisplacedPGun')),
    ('TenTau_Pt10to500_Eta4p1_pythia8_cfi', UpgradeFragment(Kby(9,100),'TenTau_Pt10to500_Eta4p1')),
])
