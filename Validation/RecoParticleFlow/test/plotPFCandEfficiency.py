#!/usr/bin/env python3
# Overlay derived particle-level histograms from harvested DQM files.
# Alternative to compare.py with a configurable linear pT range.

import argparse
import os

import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.gStyle.SetOptStat(0)

BASE = "DQMData/Run 1/ParticleFlow/Run summary/PackedCandidates"
PREFIXES = ("efficiency_", "misid_", "matched_fraction_")
STYLE = [(ROOT.kRed + 1, 20), (ROOT.kAzure + 2, 24), (ROOT.kGreen + 2, 21)]

YTITLE = {"efficiency": "Efficiency",
          "misid": "Unmatched candidate fraction",
          "matched_fraction": "Matched fraction"}


def ytitle_for(name):
    for k, v in YTITLE.items():
        if name.startswith(k):
            return v
    return ""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inputs", action="append", required=True,
                   help="label:path/to/DQM.root (repeatable, first is the target release)")
    p.add_argument("--outdir", default="plots_particle")
    p.add_argument("--sample", default="", help="text added to the plot title")
    p.add_argument("--xmax", type=float, default=100.0,
                   help="upper limit of the pT axis in GeV; 0 = full range")
    args = p.parse_args()

    inputs = []
    for s in args.inputs:
        label, path = s.split(":", 1)
        inputs.append((label, ROOT.TFile(path)))

    os.makedirs(args.outdir, exist_ok=True)

    d0 = inputs[0][1].Get(BASE)
    if not d0:
        raise RuntimeError("no %s in %s" % (BASE, inputs[0][1].GetName()))

    # Snapshot keys before reading objects from the directories.
    targets = []
    cats = [k.GetName() for k in d0.GetListOfKeys()]
    for cat in cats:
        sub = inputs[0][1].Get("%s/%s" % (BASE, cat))
        if not sub or not sub.InheritsFrom("TDirectory"):
            continue
        for hname in [k.GetName() for k in sub.GetListOfKeys()]:
            if hname.startswith(PREFIXES):
                targets.append((cat, hname))

    written = []
    for cat, hname in targets:
            c = ROOT.TCanvas("c_%s_%s" % (cat, hname), "", 800, 600)
            leg = ROOT.TLegend(0.62, 0.75, 0.88, 0.88)
            leg.SetBorderSize(0)
            leg.SetFillStyle(0)
            keep, first = [], True
            for i, (label, f) in enumerate(inputs):
                h = f.Get("%s/%s/%s" % (BASE, cat, hname))
                if not h:
                    continue
                h = h.Clone("%s_%s_%s" % (cat, hname, label))
                h.SetDirectory(0)
                col, mk = STYLE[i % len(STYLE)]
                h.SetLineColor(col)
                h.SetMarkerColor(col)
                h.SetMarkerStyle(mk)
                title = "%s -- %s" % (cat, hname)
                if args.sample:
                    title += " (%s)" % args.sample
                h.SetTitle(title)
                h.GetYaxis().SetTitle(ytitle_for(hname))
                if hname.endswith("_pt") and args.xmax > 0:
                    h.GetXaxis().SetRangeUser(h.GetXaxis().GetXmin(), args.xmax)
                h.SetMinimum(0.0)
                h.SetMaximum(1.15)
                h.Draw("E1" if first else "E1 SAME")
                leg.AddEntry(h, label, "lp")
                keep.append(h)
                first = False
            if first:
                continue
            leg.Draw()
            out = os.path.join(args.outdir, "%s_%s.png" % (cat, hname))
            c.SaveAs(out)
            written.append(os.path.basename(out))

    print("wrote %d plots to %s" % (len(written), args.outdir))


if __name__ == "__main__":
    main()
