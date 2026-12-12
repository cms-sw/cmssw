# Merge transition test inputs with fast cloning enabled or disabled.
import argparse

import FWCore.ParameterSet.Config as cms

parser = argparse.ArgumentParser()
parser.add_argument('--mode', required=True, choices=['merge', 'noclone'], help='Test mode to run')
args = parser.parse_args()

process = cms.Process('MERGE')

from IOPool.Input.modules import PoolSource
process.source = PoolSource(
    fileNames=['file:transitionInput%d.root' % i for i in range(1, 4)],
    duplicateCheckMode='noDuplicateCheck',
)
process.maxEvents.input = -1

from IOPool.Output.modules import PoolOutputModule
process.mOutput = PoolOutputModule(
    fileName='file:transitionOutput%s.root' %
        {'merge': '', 'noclone': 'NoClone'}[args.mode],
    outputCommands=['drop *', 'keep *_parent_*_INPUT', 'keep *_child__INPUT',
                    'keep *_specialParent_*_INPUT', 'keep *_special__INPUT'],
    fastCloning=args.mode != 'noclone',
    compactEventAuxiliary=False,
)
process.e = cms.EndPath(process.mOutput)
