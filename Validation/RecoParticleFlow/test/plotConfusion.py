#!/usr/bin/env python3
# Plot PID confusion matrices and same-PID fractions from particleConfusion.py.

import argparse
import os

import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.gStyle.SetOptStat(0)

PIDS = [211, 22, 130, 11, 13]
NAMES = {211: "ch.had", 22: "photon", 130: "n.had", 11: "electron", 13: "muon"}
COLORS = [ROOT.kRed + 1, ROOT.kAzure + 2, ROOT.kGreen + 2, ROOT.kMagenta + 1]
MARKERS = [20, 24, 21, 25]


def draw_heatmap(fname, label, outdir):
    f = ROOT.TFile(fname)
    h = f.Get("confusion")
    if not h:
        raise RuntimeError("no 'confusion' in %s" % fname)

    # Normalize each gen column including HF contributions, but hide reco HF rows.
    keepY = [iy for iy in range(1, h.GetNbinsY() + 1)
             if h.GetYaxis().GetBinLabel(iy) not in ("HFhad", "HFem")]
    hn = ROOT.TH2D("confusion_norm_" + label, "", h.GetNbinsX(), 0, h.GetNbinsX(),
                   len(keepY), 0, len(keepY))
    hn.SetDirectory(0)
    for ix in range(1, h.GetNbinsX() + 1):
        hn.GetXaxis().SetBinLabel(ix, h.GetXaxis().GetBinLabel(ix))
    for newy, iy in enumerate(keepY, start=1):
        hn.GetYaxis().SetBinLabel(newy, h.GetYaxis().GetBinLabel(iy))
    for ix in range(1, h.GetNbinsX() + 1):
        tot = sum(h.GetBinContent(ix, iy) for iy in range(1, h.GetNbinsY() + 1))
        if tot <= 0:
            continue
        for newy, iy in enumerate(keepY, start=1):
            # nudge exact zeros off the palette floor so ROOT paints the cell
            hn.SetBinContent(ix, newy, max(100.0 * h.GetBinContent(ix, iy) / tot, 1e-3))

    c = ROOT.TCanvas("c_" + label, "", 900, 700)
    c.SetLeftMargin(0.14)
    c.SetRightMargin(0.13)
    c.SetBottomMargin(0.12)
    ROOT.gStyle.SetPaintTextFormat(".1f")
    hn.SetTitle("Gen #rightarrow reco PID, %s "
                "(each generated column sums to 100%%);generated;reconstructed" % label)
    hn.SetMarkerSize(1.5)
    hn.GetXaxis().SetLabelSize(0.045)
    hn.GetYaxis().SetLabelSize(0.045)
    hn.SetMinimum(0)
    hn.SetMaximum(100)
    hn.Draw("COLZ TEXT")
    out = os.path.join(outdir, "confusion_matrix_%s.png" % label)
    c.SaveAs(out)
    print("wrote", out)
    f.Close()


def draw_vs_pt(inputs, outdir):
    """One panel per gen class: fraction reconstructed as the same PID, vs pT."""
    c = ROOT.TCanvas("c_vspt", "", 1500, 900)
    c.Divide(3, 2)
    keep = []
    for ipad, pid in enumerate(PIDS):
        pad = c.cd(ipad + 1)
        pad.SetLogx()
        pad.SetGridy()
        leg = ROOT.TLegend(0.55, 0.75, 0.88, 0.88)
        leg.SetBorderSize(0)
        leg.SetFillStyle(0)
        first = True
        for i, (label, fname) in enumerate(inputs):
            f = ROOT.TFile(fname)
            tot = f.Get("gen_total_%d" % pid)
            same = f.Get("gen_same_%d" % pid)
            if not tot or tot.GetEntries() == 0:
                f.Close()
                continue
            eff = same.Clone("eff_%d_%s" % (pid, label))
            eff.SetDirectory(0)
            eff.Divide(same, tot, 1, 1, "B")
            eff.SetTitle("%s: reconstructed as %s;gen p_{T} (GeV);fraction"
                         % (NAMES[pid], NAMES[pid]))
            eff.SetLineColor(COLORS[i % len(COLORS)])
            eff.SetMarkerColor(COLORS[i % len(COLORS)])
            eff.SetMarkerStyle(MARKERS[i % len(MARKERS)])
            eff.SetMinimum(0.0)
            eff.SetMaximum(1.15)
            eff.Draw("E1" if first else "E1 SAME")
            leg.AddEntry(eff, label, "lp")
            keep.append(eff)
            first = False
            f.Close()
        leg.Draw()
        keep.append(leg)
    out = os.path.join(outdir, "confusion_samepid_vs_pt.png")
    c.SaveAs(out)
    print("wrote", out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inputs", action="append", required=True,
                   help="label:path/to/confusion.root (repeatable)")
    p.add_argument("--outdir", default="plots")
    args = p.parse_args()

    inputs = []
    for s in args.inputs:
        label, path = s.split(":", 1)
        inputs.append((label, path))

    os.makedirs(args.outdir, exist_ok=True)
    for label, path in inputs:
        draw_heatmap(path, label, args.outdir)
    draw_vs_pt(inputs, args.outdir)


if __name__ == "__main__":
    main()
