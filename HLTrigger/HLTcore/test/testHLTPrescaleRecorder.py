import pathlib
import subprocess
import tempfile

config = pathlib.Path(__file__).with_name("testHLTPrescaleRecorder_cfg.py")
expected = (
    "PrescaleTable: # of labels = 2",
    "0/'low' 1/'high'",
    "PrescaleTable: # of paths = 1",
    "3 11 HLT_Test_v1",
)

with tempfile.TemporaryDirectory(prefix="testHLTPrescaleRecorder_") as workdir:
    for mode in range(4):
        result = subprocess.run(
            ["cmsRun", str(config), str(mode)],
            cwd=workdir,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if result.returncode or any(value not in result.stdout for value in expected):
            raise RuntimeError(f"HLTPrescaleRecorder mode {mode} failed:\n{result.stdout}")
