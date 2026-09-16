#!/usr/bin/env python3
# Build an HTML index and one page per sample from the particle-level plots.

import argparse
import datetime
import os
import shutil

# Pair efficiency and unmatched-reco plots by category and axis.
PAIR_ORDER = ["efficiency_pt", "misid_pt", "efficiency_eta", "misid_eta"]
KINDS = ("efficiency_", "misid_", "matched_fraction_")

CSS = """
 body { font-family: Helvetica, Arial, sans-serif; margin: 2em auto; max-width: 1500px;
        color: #222; line-height: 1.5; padding: 0 1em; }
 h1 { margin-bottom: 0.2em; }
 h2 { margin-top: 2em; border-bottom: 2px solid #ccc; padding-bottom: 0.2em; }
 h3 { margin-top: 1.5em; margin-bottom: 0.3em; color: #114; }
 a { color: #06c; }
 .meta { color: #555; font-size: 0.95em; }
 .meta code { background: #f4f4f4; padding: 0 0.3em; }
 .desc { color: #444; font-size: 0.95em; max-width: 62em; }
 .row { display: flex; flex-wrap: wrap; gap: 0.8em; margin-bottom: 0.5em; }
 .row figure { margin: 0; width: 350px; }
 .row img { width: 100%; border: 1px solid #ddd; }
 .row figcaption { font-size: 0.78em; color: #666; word-break: break-all; }
 .pair { border-left: 4px solid #e8e8e8; padding-left: 0.8em; }
 ul.samples { font-size: 1.1em; }
"""


def split_name(fn):
    """'neutralHadron_efficiency_pt.png' -> ('neutralHadron', 'efficiency_pt')."""
    base = fn[:-4]
    for k in KINDS:
        i = base.find("_" + k)
        if i > 0:
            return base[:i], base[i + 1:]
    return None, base


def figure(fn):
    return ("<figure><a href='%s'><img src='%s'></a>"
            "<figcaption>%s</figcaption></figure>" % (fn, fn, fn))


def build_sample_page(label, plotdir, sample, outdir, cuts):
    os.makedirs(outdir, exist_ok=True)
    pngs = sorted(f for f in os.listdir(plotdir) if f.endswith(".png"))
    for f in pngs:
        shutil.copy2(os.path.join(plotdir, f), os.path.join(outdir, f))

    confusion = [f for f in pngs if f.startswith("confusion")]
    by_cat = {}
    forward = {}
    for f in pngs:
        if f in confusion:
            continue
        cat, kind = split_name(f)
        if cat is None:
            continue
        if kind.startswith("matched_fraction_"):
            forward.setdefault(cat, []).append((kind, f))
        else:
            by_cat.setdefault(cat, {})[kind] = f

    h = ["<!doctype html>\n<html>\n<head>\n<meta charset='utf-8'>",
         "<title>PF quicklook: %s</title>" % label,
         "<style>%s</style>\n</head>\n<body>" % CSS,
         "<p><a href='../index.html'>&larr; all samples</a></p>",
         "<h1>Particle-level quicklook: %s</h1>" % label,
         "<p class='meta'>Sample: <b>%s</b><br>%s<br>Generated: %s</p>"
         % (sample, cuts, datetime.date.today().isoformat())]

    if confusion:
        h.append("<h2>PID confusion</h2>")
        h.append("<p class='desc'>Which reco type each generated particle was actually "
                 "matched to. The efficiency plots below are PID-blind by construction "
                 "(CMS-PFT-25-001 Sec. 6.1 applies no PID requirement in the matching), so "
                 "they answer &quot;was it matched to anything&quot;, not &quot;was it "
                 "identified correctly&quot;. These answer the latter.</p>")
        h.append("<div class='row'>" + "".join(figure(f) for f in confusion) + "</div>")

    if by_cat:
        h.append("<h2>Efficiency and misID, by particle type</h2>")
        h.append("<p class='desc'>Each row pairs the efficiency with the corresponding "
                 "unmatched-candidate fraction on the same axis. Efficiency is the fraction "
                 "of generated particles matched to any candidate; misID is the fraction of "
                 "candidates matched to no generated particle (in pileup samples that "
                 "includes genuine pileup).</p>")
        for cat in sorted(by_cat):
            kinds = by_cat[cat]
            h.append("<h3>%s</h3>" % cat)
            for axis in ("pt", "eta"):
                pair = [kinds[k] for k in PAIR_ORDER
                        if k.endswith("_" + axis) and k in kinds]
                if pair:
                    h.append("<div class='row pair'>" + "".join(figure(f) for f in pair)
                             + "</div>")
            leftovers = [v for k, v in sorted(kinds.items())
                         if k not in PAIR_ORDER]
            if leftovers:
                h.append("<div class='row'>" + "".join(figure(f) for f in leftovers)
                         + "</div>")

    if forward:
        h.append("<h2>Forward matched-fraction decomposition</h2>")
        h.append("<p class='desc'>In the forward region the algorithm does not identify "
                 "particle types, so the matched numerator is split by the matched "
                 "candidate's HF label instead of booking a per-type efficiency.</p>")
        for cat in sorted(forward):
            h.append("<h3>%s</h3>" % cat)
            for axis in ("pt", "eta"):
                sel = [f for k, f in sorted(forward[cat]) if k.endswith("_" + axis)]
                if sel:
                    h.append("<div class='row'>" + "".join(figure(f) for f in sel) + "</div>")

    h.append("</body>\n</html>\n")
    with open(os.path.join(outdir, "index.html"), "w") as fh:
        fh.write("\n".join(h))
    return len(pngs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sample", action="append", required=True,
                   help="label:plotsdir:description (repeatable)")
    p.add_argument("--outdir", required=True)
    p.add_argument("--labels", default="CMSSW_17_0_0_pre2 (red) vs pre1 (blue)")
    args = p.parse_args()

    try:
        from Validation.RecoParticleFlow import defaults_cfi as default
        ptmin, ptmineta, dr = (default.particlePtMin, default.particlePtMinEtaPlots,
                               default.particleDeltaR)
    except Exception:
        ptmin, ptmineta, dr = 1.0, 5.0, 0.15

    cuts = ("Comparison: <b>%s</b><br>Selection: <code>p_T &ge; %g GeV</code> on gen and "
            "reco before matching; <code>p_T &ge; %g GeV</code> for the eta distributions; "
            "matching cone <code>&Delta;R &lt; %g</code>, exclusive closest-first "
            "(CMS-PFT-25-001 Sec. 6.1)." % (args.labels, ptmin, ptmineta, dr))

    os.makedirs(args.outdir, exist_ok=True)
    entries = []
    for s in args.sample:
        label, plotdir, desc = s.split(":", 2)
        n = build_sample_page(label, plotdir, desc, os.path.join(args.outdir, label), cuts)
        entries.append((label, desc, n))
        print("  %s: %d plots -> %s/%s/index.html" % (label, n, args.outdir, label))

    top = ["<!doctype html>\n<html>\n<head>\n<meta charset='utf-8'>",
           "<title>PF particle-level quicklook</title>",
           "<style>%s</style>\n</head>\n<body>" % CSS,
           "<h1>Particle-flow particle-level quicklook</h1>",
           "<p class='meta'>%s<br>Generated: %s</p>" % (cuts, datetime.date.today().isoformat()),
           "<h2>Samples</h2>", "<ul class='samples'>"]
    for label, desc, n in entries:
        top.append("<li><a href='%s/index.html'><b>%s</b></a> &mdash; %s (%d plots)</li>"
                   % (label, label, desc, n))
    top.append("</ul>\n</body>\n</html>\n")
    with open(os.path.join(args.outdir, "index.html"), "w") as fh:
        fh.write("\n".join(top))
    print("wrote %s/index.html" % args.outdir)


if __name__ == "__main__":
    main()
