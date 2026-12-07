# Verify transition product values in the fast-cloned Pool output.
import FWCore.ParameterSet.Config as cms

process = cms.Process('READ')

from IOPool.Input.modules import PoolSource
process.source = PoolSource(fileNames=['file:transitionOutput.root'])
process.maxEvents.input = -1

from IOPool.Output.modules import edmtest_pool_TransitionValueChecker
process.check = edmtest_pool_TransitionValueChecker(
    src=('child', '', 'INPUT'),
    parent=('parent', '', 'INPUT'),
    special=('special', '', 'INPUT'),
    specialParent=('specialParent', '', 'INPUT'),
)
process.e = cms.EndPath(process.check)
