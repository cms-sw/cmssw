# Produce one Pool input file with transition values for the cloning test.
# See testPoolFileBlockTransition.sh for the complete test sequence.
import argparse

import FWCore.ParameterSet.Config as cms

parser = argparse.ArgumentParser()
parser.add_argument('--part', type=int, default=1, help='Input file number to produce')
args = parser.parse_args()

process = cms.Process('INPUT')

from FWCore.Modules.modules import EmptySource
process.source = EmptySource(
    firstEvent=2 * args.part - 1,
    firstLuminosityBlock=args.part,
)
process.maxEvents.input = 2

from IOPool.Output.modules import edmtest_pool_TransitionValueProducer
from FWCore.Framework.modules import AddIntsProducer
process.parent = edmtest_pool_TransitionValueProducer()
process.child = AddIntsProducer(labels=['parent'])
process.specialParent = edmtest_pool_TransitionValueProducer()
process.special = AddIntsProducer(
    labels=['specialParent'],
    onlyGetOnEvent=3,
)
process.block = cms.EDProducer('IntProducerBeginProcessBlock', ivalue=cms.int32(17))
process.p = cms.Path(process.parent * process.child * process.specialParent * process.special * process.block)

from IOPool.Output.modules import PoolOutputModule
process.out = PoolOutputModule(
    fileName='file:transitionInput%d.root' % args.part,
)
process.e = cms.EndPath(process.out)
