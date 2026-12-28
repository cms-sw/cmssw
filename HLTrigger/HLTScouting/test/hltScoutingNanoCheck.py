#!/usr/bin/env python3
"""The NANO file converted from the EDM scouting format against the HLT-NANO file of the same job.

  hltScoutingNanoCheck.py --nano hltNano.root --converted hltScoutingNano.root

Checks, on all events:
 - every table and column of the converted file exists in HLT-NANO with the same type, and
   lists what HLT-NANO has in addition;
 - the tables that the format mirrors one to one are bit-identical (NaN equal to NaN);
 - hltGeneralTrack and hltPFCandidate, rebuilt from the packed layout, agree with HLT-NANO
   within the precision the layout keeps; what it drops (t0, the candidate mass, the order
   of the candidates) is reported, not counted as a failure.
Exit status 1 if a check fails.
"""
import argparse
import sys

import awkward as ak
import numpy as np
import uproot

REBUILT = ("hltGeneralTrack", "hltPFCandidate")
# columns allowed to differ by one unit in the last place (same accessor on both sides; the
# table goes through the string parser): see the README
ULP = ("hltGsfTrackUnseeded_etaModeError",)
# step and saturation of chi2 / ndof (ScoutingPacking.h)
NCHI2_STEP, NCHI2_MAX = 0.05, 12.75
# tables that HLT-NANO writes and the format does not hold
NOT_STORED = ("hltHpsPFTau", "TriggerObject")


def table(name):
    name = name[1:] if name.startswith("n") and name[1:2].isupper() or name.startswith("nhlt") else name
    return name.split("_")[0]


def bits(a):
    a = np.asarray(a)
    return a.view(np.uint32) if a.dtype == np.float32 else a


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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nano", required=True)
    ap.add_argument("--converted", required=True)
    o = ap.parse_args()
    ids = ("run", "luminosityBlock", "event")
    ref, new = Sorted(uproot.open(o.nano)["Events"], ids), Sorted(uproot.open(o.converted)["Events"], ids)
    problems = []

    def fail(msg):
        problems.append(msg)
        print("  PROBLEM:", msg)

    print("events: HLT-NANO %d, converted %d" % (ref.num_entries, new.num_entries))
    if ref.num_entries != new.num_entries:
        fail("different number of events")
        return 1
    if not np.array_equal(ref.ids, new.ids):
        fail("not the same events")
        return 1

    rk, nk = set(ref.keys()), set(new.keys())
    extra = sorted(nk - rk)
    if extra:
        fail("columns not in HLT-NANO: " + " ".join(extra))
    missing = sorted(rk - nk)
    unexpected = [k for k in missing if table(k) not in NOT_STORED]
    print("columns: HLT-NANO %d, converted %d; only in HLT-NANO %d, of which %d in the tables %s" % (
        len(rk), len(nk), len(missing), len(missing) - len(unexpected), ", ".join(NOT_STORED)))
    if unexpected:
        fail("columns of HLT-NANO missing in the converted file: " + " ".join(unexpected))
    common = sorted(rk & nk)
    for k in common:
        if ref.typename(k) != new.typename(k):
            fail("%s: type %s in HLT-NANO, %s converted" % (k, ref.typename(k), new.typename(k)))

    # --- tables mirrored one to one
    nval = ncol = 0
    for k in common:
        if table(k) in REBUILT:
            continue
        a, b = ref.array(k), new.array(k)
        if a.ndim > 1:
            if not ak.all(ak.num(a) == ak.num(b)):
                fail(k + ": different number of objects")
                continue
            a, b = ak.flatten(a), ak.flatten(b)
        a, b = ak.to_numpy(a), ak.to_numpy(b)
        ncol += 1
        nval += len(a)
        same = bits(a) == bits(b)
        if a.dtype.kind == "f":
            same |= np.isnan(a) & np.isnan(b)
        if not same.all():
            if k in ULP and np.all(np.abs(bits(a).astype(np.int64) - bits(b).astype(np.int64)) <= 1):
                print("  %s: %d of %d values differ by one unit in the last place (known)" % (k, (~same).sum(), len(a)))
            else:
                fail("%s: %d of %d values differ" % (k, (~same).sum(), len(a)))
    print("mirrored tables: %d columns, %d values compared bit by bit" % (ncol, nval))

    # --- tracks
    T = "hltGeneralTrack_"
    rt = {k[len(T):]: ref.array(k) for k in common if k.startswith(T)}
    nt = {k[len(T):]: new.array(k) for k in common if k.startswith(T)}
    if not ak.all(ak.num(rt["pt"]) == ak.num(nt["pt"])):
        fail("hltGeneralTrack: different number of tracks")
        return 1
    f = lambda d, k: ak.to_numpy(ak.flatten(d[k])).astype(np.float64)
    print("hltGeneralTrack: %d tracks" % len(f(rt, "pt")))
    # (column, kind, tolerance): relative to the value, absolute, or on chi2 / ndof (step of
    # DataFormats/HLTScouting/interface/ScoutingPacking.h), plus a margin for the float
    # arithmetic.
    spec = [("pt", "rel", 2.0**-13 * 1.001), ("charge", "abs", 0), ("ndof", "abs", 0), ("nPixelHits", "abs", 0),
            ("nTrkLays", "abs", 0), ("eta", "rel", 2.0**-16), ("phi", "rel", 2.0**-16),
            ("chi2", "nchi2", NCHI2_STEP / 2 * 1.001),
            ("dxyBS", "rel", 2.0**-7), ("dzBS", "rel", 2.0**-7),
            # recomputed from the impact parameters: the 12 bits of dxyBS limit the transverse ones
            ("vx", "ip", 2.0**-12), ("vy", "ip", 2.0**-12), ("dXY", "ip", 2.0**-12),
            ("vz", "abs", 1e-3), ("dZ", "abs", 1e-3)]
    ip = np.abs(f(nt, "dxyBS"))
    ndof = np.maximum(f(rt, "ndof"), 1)
    nsat = 0
    for k, kind, tol in spec:
        a, b = f(rt, k), f(nt, k)
        d = np.abs(a - b)
        if kind == "rel":
            d = np.where(a != 0, d / np.maximum(np.abs(a), 1e-300), d)
        elif kind == "nchi2":
            # chi2 / ndof is stored, saturated at NCHI2_MAX
            nsat = int(np.sum(a / ndof > NCHI2_MAX))
            d = np.abs(np.minimum(a / ndof, NCHI2_MAX) - b / ndof)
        bad = ~(d <= (tol * ip + 2e-5 if kind == "ip" else tol))
        print("  %-10s largest %s difference %.3g (allowed %s)" % (
            k, {"rel": "relative", "nchi2": "chi2/ndof"}.get(kind, "absolute"), np.nanmax(d),
            "%.3g of the impact parameter + 2e-5" % tol if kind == "ip" else "%.3g" % tol))
        if bad.any():
            fail("hltGeneralTrack_%s: %d tracks beyond the tolerance" % (k, bad.sum()))
    print("  chi2       %d tracks with chi2 / ndof above %g, stored saturated" % (nsat, NCHI2_MAX))
    t0 = f(rt, "t0")
    print("  t0         not stored: %d tracks of HLT-NANO have t0 != 0" % np.count_nonzero(t0))

    # --- PF candidates: those on a track are matched by trackIndex, the others in their order
    C = "hltPFCandidate_"
    rc = {k[len(C):]: ref.array(k) for k in common if k.startswith(C)}
    nc = {k[len(C):]: new.array(k) for k in common if k.startswith(C)}
    if not ak.all(ak.num(rc["pt"]) == ak.num(nc["pt"])):
        fail("hltPFCandidate: different number of candidates")
        return 1
    ntrk = ak.num(rt["pt"])
    # per event: converted candidate of each track (-1 if none)
    on_new = nc["trackIndex"] >= 0
    lost = n_on = n_off = 0
    cols = ("pt", "eta", "phi", "mass", "pdgId", "charge")
    pairs = {k: ([], []) for k in cols}
    for ev in range(len(ntrk)):
        ti_new = ak.to_numpy(nc["trackIndex"][ev])
        ti_ref = ak.to_numpy(rc["trackIndex"][ev])
        cand_of_track = np.full(int(ntrk[ev]), -1)
        idx_on = np.nonzero(ti_new >= 0)[0]
        cand_of_track[ti_new[idx_on]] = idx_on
        # HLT-NANO candidates stored on their track / the rest, in order
        has = ti_ref >= 0
        stored_on = np.zeros(len(ti_ref), dtype=bool)
        stored_on[has] = cand_of_track[ti_ref[has]] >= 0
        # at most one candidate per track is folded in: the first
        first = np.zeros(len(ti_ref), dtype=bool)
        _, firsts = np.unique(np.where(stored_on, ti_ref, -1 - np.arange(len(ti_ref))), return_index=True)
        first[firsts] = True
        stored_on &= first
        lost += int((has & ~stored_on).sum())
        i_ref_on, i_ref_off = np.nonzero(stored_on)[0], np.nonzero(~stored_on)[0]
        i_new_on, i_new_off = cand_of_track[ti_ref[i_ref_on]], np.nonzero(ti_new < 0)[0]
        if len(i_ref_off) != len(i_new_off) or len(i_ref_on) != len(idx_on):
            fail("hltPFCandidate: event %d, the candidates on a track and the others do not pair up" % ev)
            continue
        n_on += len(i_ref_on)
        n_off += len(i_ref_off)
        order_ref, order_new = np.concatenate([i_ref_on, i_ref_off]), np.concatenate([i_new_on, i_new_off])
        for k in cols:
            pairs[k][0].append(ak.to_numpy(rc[k][ev])[order_ref])
            pairs[k][1].append(ak.to_numpy(nc[k][ev])[order_new])
    P = {k: (np.concatenate(v[0]).astype(np.float64), np.concatenate(v[1]).astype(np.float64)) for k, v in pairs.items()}
    print("hltPFCandidate: %d candidates, %d on a track, %d others; %d with a track in HLT-NANO lose the link" % (
        n_on + n_off, n_on, n_off, lost))
    for k, kind, tol in (("pdgId", "abs", 0), ("charge", "abs", 0), ("pt", "rel", 2.0**-12), ("eta", "abs", 1.5e-3), ("phi", "abs", 1.5e-3)):
        a, b = P[k]
        d = np.abs(a - b)
        if k == "phi":
            d = np.minimum(d, 2 * np.pi - d)
        if kind == "rel":
            d = np.where(a != 0, d / np.maximum(np.abs(a), 1e-300), d)
        bad = ~(d <= tol)
        print("  %-10s largest %s difference %.3g (allowed %.3g); identical for %.2f%%" % (
            k, "relative" if kind == "rel" else "absolute", np.nanmax(d), tol, 100.0 * np.mean(a == b)))
        if bad.any():
            fail("hltPFCandidate_%s: %d candidates beyond the tolerance" % (k, bad.sum()))
    a, b = P["mass"]
    print("  mass       not stored, nominal of the particle type: differs by more than 1 MeV for %.2f%% of the candidates" % (
        100.0 * np.mean(np.abs(a - b) > 1e-3)))

    print("\n%d problems" % len(problems))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
