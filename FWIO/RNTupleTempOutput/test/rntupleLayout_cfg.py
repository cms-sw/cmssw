# Generate and copy RNTuple files to test forwarding of the input file storage
# parameters (streamer vs native top-level fields, column types of subfields, and
# compression) by RNTupleTempOutputModule; see testRNTupleLayout.sh and
# testRNTupleLayoutCheck.py for what is tested.
#
# Without --input the configuration generates 6 events (2 lumis) with products
# thing (Thing, subfield a is int), intprod (int), and block (int, in the process block).
# With --input the configuration copies the files.
import argparse

import FWCore.ParameterSet.Config as cms

parser = argparse.ArgumentParser(description='Generate or copy RNTuple files to test output layout forwarding')
parser.add_argument('--output', required=True, help='Output file name')
parser.add_argument('--input', action='append', help='Input file to copy (can be given multiple times). If not given, generate events')
parser.add_argument('--compression-algorithm', default='ZSTD', help='Compression algorithm of the output')
parser.add_argument('--compression-level', type=int, default=5, help='Compression level of the output')
parser.add_argument('--merge-job', action='store_true', help='Set mergeJob of the output module')
parser.add_argument('--override-input-field-storage', action='store_true',
                    help='Set overrideInputFileFieldStorage of the output module')
parser.add_argument('--first-run', type=int, default=1, help='Run number of the generated events (only when generating)')
parser.add_argument('--intprod-native', action='store_true',
                    help='Store "intprod" as native field instead of streamer (only when generating)')
parser.add_argument('--thing-a-split', action='store_true',
                    help='Use the default column type (SplitInt32) for subfield "a" of "thing" instead of Int32 (only when generating)')
args = parser.parse_args()

generating = args.input is None
if not generating and (args.intprod_native or args.thing_a_split or args.first_run != 1):
    parser.error('--first-run, --intprod-native, and --thing-a-split can be used only when generating events')

process = cms.Process('LAYOUT' if generating else 'COPY')
process.options.numberOfStreams = 1
process.maxEvents.input = 6 if generating else -1

fieldLevelOptimizations = {}
if generating:
    from FWCore.Modules.modules import EmptySource
    process.source = EmptySource(
        firstRun=args.first_run,
        firstLuminosityBlock=1,
        numberEventsInLuminosityBlock=3,
    )

    from FWCore.Integration.modules import ThingProducer
    from FWCore.Framework.modules import IntProducer
    process.thing = ThingProducer(nThings=4)
    process.intprod = IntProducer(ivalue=42)
    process.block = cms.EDProducer('IntProducerBeginProcessBlock', ivalue=cms.int32(73))
    process.p = cms.Path(process.thing * process.intprod * process.block)

    streamerProducts = ['*_block_*']
    if not args.intprod_native:
        streamerProducts.append('*_intprod_*')
    fieldLevelOptimizations['overrideDataProductStreamer'] = [dict(product=p) for p in streamerProducts]
    if not args.thing_a_split:
        fieldLevelOptimizations['noSplitSubFields'] = ['edmtestThings_thing__LAYOUT.obj._0.a']
else:
    from FWIO.RNTupleTempInput.modules import RNTupleTempSource
    process.source = RNTupleTempSource(
        fileNames=[f'file:{f}' for f in args.input],
        duplicateCheckMode='noDuplicateCheck',
    )

from FWIO.RNTupleTempOutput.modules import RNTupleTempOutputModule
process.out = RNTupleTempOutputModule(
    fileName=args.output,
    compressionAlgorithm=args.compression_algorithm,
    compressionLevel=args.compression_level,
    fieldLevelOptimizations=fieldLevelOptimizations,
    mergeJob=args.merge_job,
    overrideInputFileFieldStorage=args.override_input_field_storage,
)
process.end = cms.EndPath(process.out)
