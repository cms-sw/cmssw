#!/usr/bin/env python3
# Study gen/reco PID confusion in MINIAOD with PID-blind closest-pair matching.
# Run from a sample directory containing step3_filelist.txt.

import argparse
import math
import os

import numpy as np
import ROOT
from DataFormats.FWLite import Events, Handle

from Validation.RecoParticleFlow import defaults_cfi as default

ROOT.gROOT.SetBatch(True)

# Same classes the analyzer bins in, in the order used for the plots.
PIDS = [211, 22, 130, 11, 13]
NAMES = {211: "ch.had", 22: "photon", 130: "n.had", 11: "electron", 13: "muon"}
# Reco can additionally emit the two HF labels; kept so rows sum correctly near the edge.
RECO_EXTRA = [1, 2]
RECO_NAMES = dict(NAMES)
RECO_NAMES.update({1: "HFhad", 2: "HFem"})

PTEDGES = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 100, 200, 500, 2000]


def remap(absid, charge):
    """Gen-side PID remap, identical to PFCandidateAnalyzerDQM::fillParticleLevelPlots."""
    if absid in (11, 13, 22):
        return absid
    return 211 if abs(charge) == 1 else 130


def central_eta_max():
    for cat in default.particleCategories:
        if cat["name"] == "AllCandidate":
            return cat["etaMax"]
    return 2.4


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="step3_filelist.txt",
                   help="filelist of MINIAOD files (one 'file:...' per line)")
    p.add_argument("--outdir", default=".")
    p.add_argument("--label", default="sample", help="used in output filenames and titles")
    p.add_argument("--nevents", type=int, default=3000)
    args = p.parse_args()

    ptmin = default.particlePtMin
    dr = default.particleDeltaR
    etamax = central_eta_max()

    fns = [l.strip().replace("file:", "") for l in open(args.input) if l.strip()]
    print("input files:", fns)
    print("ptMin=%g deltaR=%g |eta|<%g nevents=%d" % (ptmin, dr, etamax, args.nevents))

    events = Events(fns)
    hgen = Handle("std::vector<pat::PackedGenParticle>")
    hpf = Handle("std::vector<pat::PackedCandidate>")
    tgen = ("packedGenParticles", "", "RECO")
    tpf = ("packedPFCandidates", "", "RECO")

    recoOrder = PIDS + RECO_EXTRA
    # Add an unmatched row.
    h2 = ROOT.TH2D("confusion", "Gen to reco PID, %s;generated;reconstructed" % args.label,
                   len(PIDS), 0, len(PIDS), len(recoOrder) + 1, 0, len(recoOrder) + 1)
    for i, g in enumerate(PIDS):
        h2.GetXaxis().SetBinLabel(i + 1, NAMES[g])
    for j, r in enumerate(recoOrder):
        h2.GetYaxis().SetBinLabel(j + 1, RECO_NAMES[r])
    h2.GetYaxis().SetBinLabel(len(recoOrder) + 1, "unmatched")

    edges = np.array(PTEDGES, dtype="float64")
    hTot, hSame = {}, {}
    for g in PIDS:
        hTot[g] = ROOT.TH1D("gen_total_%d" % g, "", len(edges) - 1, edges)
        hSame[g] = ROOT.TH1D("gen_same_%d" % g, "", len(edges) - 1, edges)

    n = 0
    for ev in events:
        if n >= args.nevents:
            break
        n += 1
        ev.getByLabel(tgen, hgen)
        ev.getByLabel(tpf, hpf)

        g_eta, g_phi, g_pt, g_pid = [], [], [], []
        for g in hgen.product():
            absid = abs(g.pdgId())
            if absid in (12, 14, 16) or g.pt() < ptmin:
                continue
            g_eta.append(g.eta()); g_phi.append(g.phi()); g_pt.append(g.pt())
            g_pid.append(remap(absid, g.charge()))

        r_eta, r_phi, r_pid = [], [], []
        for c in hpf.product():
            if c.pt() < ptmin:
                continue
            r_eta.append(c.eta()); r_phi.append(c.phi()); r_pid.append(abs(c.pdgId()))

        if not g_eta or not r_eta:
            continue

        ge, gp = np.array(g_eta), np.array(g_phi)
        re, rp = np.array(r_eta), np.array(r_phi)
        dEta = ge[:, None] - re[None, :]
        dPhi = (gp[:, None] - rp[None, :] + math.pi) % (2 * math.pi) - math.pi
        d2 = dEta ** 2 + dPhi ** 2

        gi, ri = np.nonzero(d2 < dr * dr)
        if len(gi):
            order = np.argsort(d2[gi, ri])
            gi, ri = gi[order], ri[order]
        g2r = np.full(len(ge), -1, dtype=int)
        r2g = np.full(len(re), -1, dtype=int)
        for a, b in zip(gi, ri):
            if g2r[a] == -1 and r2g[b] == -1:
                g2r[a], r2g[b] = b, a

        for i in range(len(ge)):
            if abs(ge[i]) >= etamax:
                continue
            gpid = g_pid[i]
            if gpid not in NAMES:
                continue
            ix = PIDS.index(gpid)
            hTot[gpid].Fill(g_pt[i])
            if g2r[i] == -1:
                h2.Fill(ix + 0.5, len(recoOrder) + 0.5)
            else:
                rpid = r_pid[g2r[i]]
                jy = recoOrder.index(rpid) if rpid in recoOrder else None
                if jy is not None:
                    h2.Fill(ix + 0.5, jy + 0.5)
                if rpid == gpid:
                    hSame[gpid].Fill(g_pt[i])

    print("events processed:", n)

    os.makedirs(args.outdir, exist_ok=True)
    out = os.path.join(args.outdir, "confusion.root")
    f = ROOT.TFile(out, "RECREATE")
    h2.Write()
    for g in PIDS:
        hTot[g].Write()
        hSame[g].Write()
    f.Close()
    print("wrote", out)

    # Human-readable dump alongside, so the numbers are greppable without ROOT.
    txt = os.path.join(args.outdir, "confusion.txt")
    with open(txt, "w") as fh:
        fh.write("# %s : %d events, pT>=%g GeV, |eta|<%g, dR<%g\n"
                 % (args.label, n, ptmin, etamax, dr))
        fh.write("# rows normalised to the gen count (%)\n")
        header = "%-10s %9s " % ("gen\\reco", "N")
        header += " ".join("%9s" % RECO_NAMES[r] for r in recoOrder) + "%11s\n" % "unmatched"
        fh.write(header)
        for i, g in enumerate(PIDS):
            tot = sum(h2.GetBinContent(i + 1, j + 1) for j in range(len(recoOrder) + 1))
            if tot == 0:
                continue
            row = "%-10s %9d " % (NAMES[g], tot)
            row += " ".join("%8.1f%%" % (100 * h2.GetBinContent(i + 1, j + 1) / tot)
                            for j in range(len(recoOrder)))
            row += "%10.1f%%\n" % (100 * h2.GetBinContent(i + 1, len(recoOrder) + 1) / tot)
            fh.write(row)
    print("wrote", txt)
    print(open(txt).read())


if __name__ == "__main__":
    main()
