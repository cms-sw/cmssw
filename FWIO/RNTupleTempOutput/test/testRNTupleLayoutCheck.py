# Verify the layout of the files written by rntupleLayout_cfg.py with PyROOT:
# top-level field structure (streamer or native), the column types of the Thing
# subfield 'a', the compression settings, and the number of entries.
# See testRNTupleLayout.sh for the expectations of each mode.
import argparse
import sys

import ROOT

THING = 'edmtestThings_thing__LAYOUT'
THING_A = f'{THING}.obj._0.a'
INTPROD = 'edmtestIntProduct_intprod__LAYOUT'
BLOCK = 'edmtestIntProduct_block__LAYOUT'


def parseArguments():
    parser = argparse.ArgumentParser(description='Check the layout of an RNTuple file written by rntupleLayout_cfg.py')
    parser.add_argument('--input', required=True, help='File to check')
    parser.add_argument('--compression', type=int, required=True, help='Expected compression settings (algorithm * 100 + level)')
    parser.add_argument('--intprod', required=True, choices=['streamer', 'native'], help='Expected storage of intprod')
    parser.add_argument('--block', default='streamer', choices=['streamer', 'native'], help='Expected storage of block')
    parser.add_argument('--thing-column-type', required=True, help='Expected column type of subfield a of thing, e.g. SplitInt32')
    parser.add_argument('--entries', required=True, type=int, nargs=4, metavar=('EVENTS', 'LUMIS', 'RUNS', 'PROCESSBLOCKS'),
                        help='Expected entries of Events, LuminosityBlocks, Runs, and ProcessBlocksLAYOUT')
    return parser.parse_args()


def structure(desc, fieldName):
    fieldId = desc.FindFieldId(fieldName)
    if fieldId == ROOT.kInvalidDescriptorId:
        return 'missing'
    if desc.GetFieldDescriptor(fieldId).GetStructure() == ROOT.ENTupleStructure.kStreamer:
        return 'streamer'
    return 'native'


def columnTypes(desc, fieldId, qualifiedName):
    """Return the column types of the subfield with the qualified name, or None if it is not found"""
    if desc.GetQualifiedFieldName(fieldId) == qualifiedName:
        return [desc.GetColumnDescriptor(c).GetType() for c in desc.GetFieldDescriptor(fieldId).GetLogicalColumnIds()]
    for child in desc.GetFieldIterable(fieldId):
        found = columnTypes(desc, child.GetId(), qualifiedName)
        if found is not None:
            return found
    return None


def compression(desc):
    """Return the compression settings of the first column range of the first cluster, or None if not found"""
    for cluster in desc.GetActiveClusterIterable():
        for columnRange in cluster.GetColumnRangeIterable():
            settings = columnRange.GetCompressionSettings()
            if settings.has_value():
                return settings.value()
        break
    return None


def check(what, actual, expected):
    """Return a list with a message if actual differs from expected, otherwise an empty list"""
    if actual != expected:
        return [f'{what}: expected {expected}, got {actual}']
    return []


def checkFile(args):
    """Return the list of messages about the differences between the file and the expectations"""
    options = ROOT.RNTupleReadOptions()
    options.SetMetadataMode(ROOT.RNTupleReadOptions.EMetadataMode.kEager)
    readers = {name: ROOT.RNTupleReader.Open(name, args.input, options)
               for name in ('Events', 'LuminosityBlocks', 'Runs', 'ProcessBlocksLAYOUT')}
    eventsDesc = readers['Events'].GetDescriptor()

    errors = []
    errors += check('intprod structure', structure(eventsDesc, INTPROD), args.intprod)
    errors += check('thing structure', structure(eventsDesc, THING), 'native')

    expectedType = getattr(ROOT.ENTupleColumnType, f'k{args.thing_column_type}')
    errors += check(f'column types of {THING_A}',
                    columnTypes(eventsDesc, eventsDesc.GetFieldZeroId(), THING_A),
                    [expectedType])

    for name in ('Events', 'LuminosityBlocks', 'Runs'):
        errors += check(f'{name} compression', compression(readers[name].GetDescriptor()), args.compression)

    errors += check('block structure', structure(readers['ProcessBlocksLAYOUT'].GetDescriptor(), BLOCK), args.block)

    errors += check('entries',
                    [r.GetNEntries() for r in readers.values()],
                    args.entries)
    return errors


def main():
    args = parseArguments()
    errors = checkFile(args)
    for error in errors:
        print(f'{args.input}: {error}')
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())
