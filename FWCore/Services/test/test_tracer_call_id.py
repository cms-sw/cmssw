#!/usr/bin/env python3
"""Check ordinary module call IDs in the Tracer compact log."""

import argparse


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("log", help="Tracer compact log file")
parser.add_argument("mode", nargs="?", choices=["input"], help="Check input process block callbacks")
args = parser.parse_args()


# Tracer phase -> TransitionAction, whose values are defined in
# FWCore/Utilities/interface/TransitionAction.h. Stream and global phases share
# the same action. These test modules do not register transforms.
actions = {
    0: 0,    # Event
    2: 1, 3: 1,    # BeginLuminosityBlock
    -2: 2, -3: 2,  # EndLuminosityBlock
    5: 3, 6: 3,    # BeginRun
    -5: 4, -6: 4,  # EndRun
    9: 5,    # BeginProcessBlock
    -9: 6,   # EndProcessBlock
    8: 7,    # AccessInputProcessBlock
}

# Assert each relevant callback is present, not just correct when observed.
# Stream transitions use the no-ED-prefetch path; global and event transitions
# are checked at both ends of prefetching and module execution.
required = {
    "callIDRun": {0, 5, -5, 6, -6},
    "callIDLumi": {0, 2, -2, 3, -3},
    "callIDProcess": {0, 9, -9},
}
if args.mode == "input":
    required = {"readProcessBlocksGlobalProducer": {8}}
stream_phases = {2, -2, 5, -5}

with open(args.log, encoding="utf-8") as log:
    lines = list(log)

labels = {}
for line in lines:
    fields = line.split()
    if fields and fields[0] == "#M":
        labels[int(fields[1])] = fields[2]

seen = set()
for line in lines:
    fields = line.split()
    if not fields or fields[0] not in {"P", "p", "M", "m"}:
        continue
    step, phase, _, module_id, call_id = fields[:5]
    phase, module_id, call_id = int(phase), int(module_id), int(call_id)
    label = labels.get(module_id)
    if label not in required or phase not in required[label]:
        continue
    expected = actions[phase]
    if call_id != expected:
        raise AssertionError(f"{label} phase {phase} step {step}: call ID {call_id}, expected {expected}")
    seen.add((label, phase, step))

for label, phases in required.items():
    for phase in phases:
        steps = "Mm" if phase in stream_phases else "PpMm"
        for step in steps:
            if (label, phase, step) not in seen:
                raise AssertionError(f"Missing {label} phase {phase} step {step}")
