import os
import subprocess

config = os.path.join(os.environ["LOCALTOP"], "src/FWCore/Integration/test/transformTest_cfg.py")
subprocess.run(["cmsRun", config, "--testCallIDs"], check=True)

with open("transformCallIDs.log", encoding="utf-8") as log:
    lines = [line.split() for line in log]

module_ids = {int(fields[1]) for fields in lines if len(fields) >= 3 and fields[0] == "#M" and fields[2] == "t"}
assert len(module_ids) == 1, "Transformer module not found in tracer log"
module_id = module_ids.pop()

# TransitionAction::NumberOfTransitions is 8; each transform has its own ID.
expected = {0, 8, 9}
seen = set()
for fields in lines:
    if len(fields) < 5 or fields[0] not in {"P", "p", "M", "m"}:
        continue
    step, phase, _, mid, call_id = fields[:5]
    if int(phase) != 0 or int(mid) != module_id:
        continue
    call_id = int(call_id)
    assert call_id in expected, f"Unexpected transformer call ID {call_id}"
    seen.add((step, call_id))

for call_id in expected:
    for step in "PpMm":
        assert (step, call_id) in seen, f"Missing {step} callback for call ID {call_id}"
