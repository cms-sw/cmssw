#!/usr/bin/env python3
"""Check the SQLite tags and real reconstruction output of workflow 77.3."""

import argparse
import json
from pathlib import Path
import sqlite3


def check_database(database):
    names = ("ADCPedestals", "Noise", "CommonModePedestals", "CommonModeSlope", "CalibrationValidity")
    report = []
    with sqlite3.connect(database.resolve(strict=True).as_uri() + "?mode=ro", uri=True) as connection:
        for name in names:
            tag = f"HGCalTestBeam_v1_{name}"
            header = connection.execute(
                "SELECT OBJECT_TYPE, TIME_TYPE FROM TAG WHERE NAME = ?", (tag,)
            ).fetchone()
            if header != (f"HGCal{name}Payload", "Run"):
                raise RuntimeError(f"Missing or incorrect tag header: {tag}: {header}")
            iovs = connection.execute(
                "SELECT I.SINCE, I.PAYLOAD_HASH, P.STREAMER_INFO "
                "FROM IOV AS I JOIN PAYLOAD AS P ON P.HASH = I.PAYLOAD_HASH "
                "WHERE I.TAG_NAME = ?", (tag,)
            ).fetchall()
            if len(iovs) != 1 or iovs[0][0] != 1:
                raise RuntimeError(f"Expected one IOV starting at run 1 for {tag}")
            since, payload_hash, streamer_info = iovs[0]
            report.append({"tag": tag, "since": since, "hash": payload_hash,
                           "streamer_info": json.loads(streamer_info)})
    return report


def check_reconstruction(filename):
    import ROOT

    source = ROOT.TFile.Open(str(filename))
    if not source or source.IsZombie():
        raise RuntimeError(f"Cannot open reconstruction output: {filename}")
    try:
        events = source.Get("Events")
        if not events or events.GetEntries() != 10:
            raise RuntimeError("Expected 10 reconstructed test-beam events")
        branches = [branch.GetName() for branch in events.GetListOfBranches()
                    if "_hgcalSoARecHits_" in branch.GetName()
                    and "HGCalSoARecHits" in branch.GetClassName()]
        if not branches:
            raise RuntimeError("The reconstruction output contains no HGCal SoA RecHit collection")
        return {"events": int(events.GetEntries()), "rechit_branches": branches}
    finally:
        source.Close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workflow_directory", type=Path)
    directory = parser.parse_args().workflow_directory
    report = {
        "tags": check_database(directory / "hgcal_testbeam_calibration.db"),
        "reconstruction": check_reconstruction(directory / "step2.root"),
    }
    text = json.dumps(report, indent=2)
    (directory / "hgcal_sqlite_workflow_report.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
