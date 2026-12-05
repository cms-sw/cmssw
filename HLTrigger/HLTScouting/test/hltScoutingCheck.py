#!/usr/bin/env python3
"""Checks of the EDM scouting file that the conversion to NANO does not cover, and its size.

  hltScoutingCheck.py --edm hltScouting.root --nano hltNano.root [--offBits 16 --floor 1e-3]

 - track-vertex links: indices in range, and the tracks flagged as in the fit of each
   primary vertex are as many as the nTracks column of HLT-NANO;
 - covariance of the selected tracks and of the muons: one index per matrix, in range and
   increasing; every matrix unpacks (same algorithm as hlt::unpackCovariance) to a
   positive-definite one;
 - size per event of each product, next to the HLT-NANO file.
Exit status 1 if a check fails.
"""
import argparse
import os
import sys

import awkward as ak
import numpy as np
import uproot

LOW = [(1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2), (4, 0), (4, 1), (4, 2), (4, 3)]


def unpack(c, off_bits, floor):
    """c: dict of flat arrays of the members of hlt::ScoutingTrackCovCholD -> (n, 5, 5) covariances."""
    n = len(c["s0"])
    L = np.zeros((n, 5, 5))
    scale = float((1 << (off_bits - 1)) - 1)
    for i, j in LOW:
        L[:, i, j] = c["l%d%d" % (i, j)] / scale
    L[:, 0, 0] = 1.0
    for i in range(1, 5):
        s = np.sum(L[:, i, :i] ** 2, axis=1)
        d = c["d%d" % i].astype(np.float64)
        d = np.where(d > 0, d, np.sqrt(np.maximum(1.0 - s, 0.0)))
        L[:, i, i] = np.maximum(d, floor)
        L[:, i, : i + 1] /= np.sqrt(s + L[:, i, i] ** 2)[:, None]
    sig = np.stack([c["s%d" % i].astype(np.float64) for i in range(5)], axis=1)
    R = L @ np.transpose(L, (0, 2, 1))
    return R * sig[:, :, None] * sig[:, None, :], R, sig


class Sorted:
    """A tree read in the order of (run, luminosityBlock, event): two output modules of a
    multi-threaded job do not write the events in the same order."""

    def __init__(self, tree, ids):
        self.tree = tree
        self.num_entries = tree.num_entries
        self.ids = np.stack([np.asarray(tree[k].array(library="np")).astype(np.int64) for k in ids], axis=1)
        self.order = np.lexsort(self.ids.T[::-1])
        self.ids = self.ids[self.order]

    def keys(self):
        return self.tree.keys()

    def typename(self, k):
        return self.tree[k].typename

    def array(self, k):
        return self.tree[k].array()[self.order]


def event_ids(fname):
    """(run, luminosityBlock, event) of each entry: EventAuxiliary is not split, so it is read with ROOT."""
    import ROOT

    ROOT.gROOT.SetBatch(True)
    ROOT.gSystem.Load("libFWCoreFWLite")
    ROOT.FWLiteEnabler.enable()
    f = ROOT.TFile.Open(fname)
    t = f.Get("Events")
    t.SetBranchStatus("*", 0)
    t.SetBranchStatus("EventAuxiliary", 1)
    out = np.zeros((t.GetEntries(), 3), dtype=np.int64)
    for i, e in enumerate(t):
        a = e.EventAuxiliary
        out[i] = (a.run(), a.luminosityBlock(), a.event())
    f.Close()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--edm", required=True)
    ap.add_argument("--nano", required=True)
    ap.add_argument("--offBits", type=int, default=16)
    ap.add_argument("--floor", type=float, default=1e-3)
    o = ap.parse_args()
    edm = uproot.open(o.edm)["Events"]
    nano = Sorted(uproot.open(o.nano)["Events"], ("run", "luminosityBlock", "event"))
    eid = event_ids(o.edm)
    order = np.lexsort(eid.T[::-1])
    tops = [b.name for b in edm.branches]
    problems = []

    def fail(msg):
        problems.append(msg)
        print("  PROBLEM:", msg)

    def top(cls, label):
        m = [t for t in tops if t.startswith("%s_%s_" % (cls, label))]
        assert len(m) == 1, (cls, label, m)
        return m[0]

    def member(t, name):
        return edm["%s/%sobj/%sobj.%s" % (t, t, t, name)].array()[order]

    nev = edm.num_entries
    print("events: %d (HLT-NANO %d)" % (nev, nano.num_entries))
    if nev != nano.num_entries or not np.array_equal(eid[order], nano.ids):
        fail("not the same events")
        return 1

    # --- links
    T, K = top("hltScoutingPackedTracks", "hltScoutingTracks"), top("hltScoutingTrackVertexLinks", "hltScoutingTrackVertexLinks")
    ntrk = ak.num(member(T, "pt"))
    vi, fit = member(K, "vertexIndex"), member(K, "inFit")
    npv = nano.array("nhltPrimaryVertex")
    if not ak.all(ak.num(vi) == ntrk):
        fail("links: not one per track")
    if ak.any(vi >= npv) or ak.any(vi < -1):
        fail("links: vertex index out of range")
    ref = nano.array("hltPrimaryVertex_nTracks")
    bad = nvtx = 0
    for ev in range(nev):
        v = ak.to_numpy(vi[ev])[ak.to_numpy(fit[ev]) > 0]
        counts = np.bincount(v[v >= 0], minlength=int(npv[ev]))
        r = ak.to_numpy(ref[ev])
        nvtx += len(r)
        bad += int(np.sum(counts[: len(r)] != r))
    ntot = int(ak.sum(ntrk))
    print("links: %d tracks, %.1f%% in a vertex, %.1f%% of those in its fit; %d vertices" % (
        ntot, 100.0 * ak.sum(vi >= 0) / ntot, 100.0 * ak.sum((vi >= 0) & (fit > 0)) / max(1, ak.sum(vi >= 0)), nvtx))
    if bad:
        fail("links: %d vertices with a number of tracks in the fit different from nTracks of HLT-NANO" % bad)

    # --- covariance
    nmu = nano.array("nhltMuon")
    for label, target, what in (("hltScoutingTrackCov", ntrk, "selected tracks"), ("hltScoutingMuonCov", nmu, "muons")):
        C, I = top("hltScoutingTrackCovCholDs", label), top("hltScoutingIndexs", label)
        idx = member(I, "index")
        c = {k: ak.to_numpy(ak.flatten(member(C, k))) for k in
             ["s%d" % i for i in range(5)] + ["d%d" % i for i in range(1, 5)] + ["l%d%d" % ij for ij in LOW]}
        n = len(c["s0"])
        if not ak.all(ak.num(idx) == ak.num(member(C, "s0"))):
            fail("%s: not one index per matrix" % label)
        if ak.any(idx < 0) or ak.any(idx >= target):
            fail("%s: index out of range" % label)
        if ak.any(idx[:, 1:] <= idx[:, :-1]):
            fail("%s: indices not increasing" % label)
        if n:
            cov, R, sig = unpack(c, o.offBits, o.floor)
            ev = np.linalg.eigvalsh(R)
            ok = np.all(sig > 0, axis=1) & np.all(np.isfinite(cov.reshape(n, -1)), axis=1) & (ev[:, 0] > 0)
            f32 = np.linalg.eigvalsh(cov.astype(np.float32).astype(np.float64) / (sig[:, :, None] * sig[:, None, :]))
            print("covariance of the %s: %d matrices (%.1f per event), not positive-definite %d, as 32-bit floats %d" % (
                what, n, n / nev, int((~ok).sum()), int((f32[:, 0] <= 0).sum())))
            if (~ok).any():
                fail("%s: %d matrices not positive-definite after unpacking" % (label, (~ok).sum()))
        else:
            print("covariance of the %s: none" % what)

    # --- sizes
    print("\nsize, bytes per event (compressed):")
    rows = []
    for b in edm.branches:
        rows.append((b.name.split("__")[0] if b.name.count("_") < 3 else "_".join(b.name.split("_")[:3]).rstrip("_"),
                     sum(x.compressed_bytes for x in [b] + list(b.itervalues(recursive=True)))))
    for name, size in sorted(rows, key=lambda r: -r[1]):
        print("  %-62s %9.1f" % (name, size / nev))
    fe, fn = os.path.getsize(o.edm), os.path.getsize(o.nano)
    print("  %-62s %9.1f" % ("file " + os.path.basename(o.edm), fe / nev))
    print("  %-62s %9.1f" % ("file " + os.path.basename(o.nano), fn / nev))
    print("  EDM / NANO = %.3f" % (fe / fn))

    print("\n%d problems" % len(problems))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
