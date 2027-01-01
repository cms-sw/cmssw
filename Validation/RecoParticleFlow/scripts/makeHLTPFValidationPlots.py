#!/usr/bin/env python3

import os
import json
import argparse
import numpy as np
import re
import utils
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory, ScaledTranslation
from matplotlib.colors import LogNorm
plt.style.use('tableau-colorblind10')
from dataclasses import dataclass
import array
import ROOT
import mplhep as hep
hep.style.use("CMS")

colorblind_palette = ('#1F77B4', '#AEC7E8', '#FF7F0E', '#FFBB78', '#2CA02C', '#98DF8A', '#D62728',
                      '#FF9896', '#9467BD', '#C5B0D5', '#8C564B', '#C49C94', '#E377C2', '#F7B6D2',
                      '#7F7F7F', '#C7C7C7', '#BCBD22', '#DBDB8D', '#17BECF', '#9EDAE5')
import warnings
warnings.filterwarnings("ignore", message="The value of the smallest subnormal")

RESPONSE_YLIM = None  # explicit y-range overrides of the fitted plots (default: automatic shared ranges)
RESOLUTION_YLIM = None
WIDTH_YLIM = None
SHARED_RANGES = {}    # folder -> kind -> (low, high), read from --ranges
RECORDS = {}          # folder -> kind -> [min, max] of the points plotted in this run (--collect_ranges)
REBIN2D = None        # (NX, NY) requested 2D rebin factors; None = automatic per axis
TARGET_BINS_2D = 15   # automatic target of visible bins per 2D axis
TARGET_BINS_1D = 25   # same for the multiplicity axis of 1D rate plots
NO_SAVE = False       # collect mode: do not write plots
FALLBACK = set()      # 'prefix/FromFitMean_name' curves computed from the slice mean instead of a fit
BADFIT = set()        # (curve key, bin) of fits whose mean lies outside the fit window or has no error
PTFALLBACK = set()    # (curve key, bin) of single slices computed with the mean fallback after a bad fit
MIN_MEAN_ENTRIES = 10 # minimum entries of a slice for the mean fallback
RANGE_MARGIN = 0.05
MAX_REL_ERR = 0.2     # max relative (full) error of a fitted point to enter the shared range

TESTERS = {  # per-tester names: DQM folder, response prefixes, object prefixes of the raw 2D maps, rate numerators
    'truthgraph': dict(path='TruthGraph/caloBoundary/{matching}/PFClusterValidation', obj='Truth', cls='truth objects',
                       resp=('Best', 'Sum'), den=('Truth', 'Reco'), axis=('TruthPt', 'TruthMult', 'RecoMult'),
                       rate_only=('TruthMatched', 'TruthMultiMatched', 'TruthSplit'),
                       specs=(('TruthMatchedReco', 'Eff2D_', 'Efficiency', False), ('TruthMultiMatchedReco', 'Split2D_', 'Split rate', False),
                              ('RecoMatchedTruth', 'Fake2D_', 'Fake rate', True), ('RecoMultiMatchedTruth', 'Merge2D_', 'Merge rate', False))),
    'legacy': dict(path='{matching}/PFClusterValidation', obj='SimCluster', cls='SimClusters',
                   resp=('',), den=('SimClusters', 'RecoClusters'), axis=('SimClustersPt', 'SimClustersMult', 'RecoClustersMult'),
                   rate_only=('SimClustersMatched', 'SimClustersMultiMatched'),
                   specs=(('SimClustersMatchedRecoClusters', 'Eff2D_', 'Efficiency', False), ('SimClustersMultiMatchedRecoClusters', 'Split2D_', 'Split rate', False),
                          ('RecoClustersMatchedSimClusters', 'Fake2D_', 'Fake rate', True), ('RecoClustersMultiMatchedSimClusters', 'Merge2D_', 'Merge rate', False))),
}
TESTER = TESTERS['truthgraph']  # selected by --tester

def fitKind(name):
    """'Mean', 'Resolution' or 'Width' for a FromFit*_Response* plot, else None."""
    base = os.path.basename(name)
    if 'Response' not in base:
        return None
    for kind in ('Mean', 'Resolution', 'Width'):
        if base.startswith(f'FromFit{kind}_'):
            return kind
    return None

def goodBins(histos, sub, name):
    """
    Slices of a fitted curve that enter the shared range: the mean, resolution and width must have a relative
    error (full, unhalved) in (0, MAX_REL_ERR], the resolution must not exceed 1 and the fit must be sane (not in
    BADFIT). Excluded points are still plotted.
    """
    base = os.path.basename(name)
    def get(kind):
        return histos[f"{sub}/FromFit{kind}_{base.split('_', 1)[1]}"]
    m, r, w = get('Mean'), get('Resolution'), get('Width')
    def ok(h, i):
        c = h.GetBinContent(i)
        return c > 0 and 0 < h.GetBinError(i) <= MAX_REL_ERR * c
    goodBins.nbins = m.GetNbinsX()
    return [ok(m, i) and ok(r, i) and ok(w, i) and r.GetBinContent(i) <= 1 and (f'{sub}/FromFitMean_{base.split("_", 1)[1]}', i) not in BADFIT
            for i in range(1, m.GetNbinsX() + 1)]

def isFallback(sub, name):
    """True if the Mean/Resolution/Width curve of this plot was computed with the mean fallback."""
    return f"{sub}/FromFitMean_{os.path.basename(name).split('_', 1)[1]}" in FALLBACK

def ptFallback(sub, name):
    """Per-bin flags of the slices of this curve computed with the per-slice mean fallback."""
    key = f"{sub}/FromFitMean_{os.path.basename(name).split('_', 1)[1]}"
    return [(key, i) in PTFALLBACK for i in range(1, goodBins.nbins + 1)]

def rangeKey(outdir):
    """Key of an output folder, identical in both passes."""
    return os.path.normpath(os.path.abspath(outdir))

def recordRange(outdir, kind, values, errors, good, fallback=False):
    r = RECORDS.setdefault(rangeKey(outdir), {}).setdefault(kind + ('_fallback' if fallback else ''), [np.inf, -np.inf])
    for v, e, g in zip(values, errors, good):
        if g and np.isfinite(v) and np.isfinite(e):
            r[0], r[1] = min(r[0], v - e), max(r[1], v + e)

def writeRanges(path):
    """Merges the ranges of this run into the shared JSON file."""
    import json, fcntl
    with open(path, 'a+') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        txt = f.read()
        data = json.loads(txt) if txt.strip() else {}
        for folder, kinds in RECORDS.items():
            for kind, (lo, hi) in kinds.items():
                if np.isfinite(lo):
                    old = data.setdefault(folder, {}).get(kind, [np.inf, -np.inf])
                    data[folder][kind] = [min(old[0], lo), max(old[1], hi)]
        f.seek(0)
        f.truncate()
        json.dump(data, f)

def fitYlim(name, outdir):
    """y-range of a FromFit{Mean,Resolution,Width}_Response* plot: explicit override, else range shared within outdir, else None."""
    kind = fitKind(name)
    if kind is None:
        return None
    over = {'Mean': RESPONSE_YLIM, 'Resolution': RESOLUTION_YLIM, 'Width': WIDTH_YLIM}[kind]
    if over:
        return over
    folder = SHARED_RANGES.get(rangeKey(outdir), {})
    key = kind if kind in folder else kind + '_fallback' # fallback curves only if the folder has no fitted points
    if key in folder:
        lo, hi = folder[key]
        pad = RANGE_MARGIN * (hi - lo)
        return (max(lo - pad, 0.) if kind != 'Mean' else lo - pad, hi + pad)
    return None

def thresholdLabel(folder):
    """Legend text of a threshold folder: Score0p4 -> 'score < 0.4', ShEnF0p4 -> 'ShEnF > 0.4'."""
    return re.sub(r"(Score|ShEnF)(\d+)p(\d+)",
                  lambda m: f"{'score <' if m.group(1) == 'Score' else 'ShEnF >'} {m.group(2)}.{m.group(3)}", folder)

class dotdict(dict):
    """dot.notation access to dictionary attributes"""
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__
    
def rate_errorbar_declutter(plotter, eff, err, yaxmin, frac=0.01):
    """
    Filter uncertainties if they lie below the minimum (vertical) axis value.
    Used to plot the filtered points differently, for instance by displaying only the upper uncertainty.
    Uncertainties are trimmed to 1. or 0. if these values are crossed
    (the retrieved Clopper-Pearson uncertainties have been symmetrized in the DQMGenericClient).
    """
    filt = eff-err/2 <= yaxmin
    eff_filt = np.where(filt, np.nan, eff)
    err_filt = np.where(filt, np.nan, err)
    
    up_error = eff_filt + err_filt/2
    transform = blended_transform_factory(plotter.ax.transData, plotter.ax.transAxes)
    up_error = np.where(np.isnan(up_error), frac, up_error) # place at 0.9% above the minimum vertical axis value
    up_error = np.where(up_error != frac, np.nan, up_error)

    filt_limit_one = eff_filt+err_filt/2 > 1.
    filt_limit_zero = eff_filt-err_filt/2 < 0.
    err_hi = np.where(filt_limit_one, 0., err_filt)
    err_lo = np.where(filt_limit_zero, 0., err_filt)
    return eff_filt, (err_lo,err_hi), up_error, transform

def define_bins(h):
    """
    Computes the number of bins, edges, centers and widths of a histogram.
    """
    N = h.GetNbinsX()
    edges = np.array([h.GetBinLowEdge(i+1) for i in range(N)])
    edges = np.append(edges, h.GetBinLowEdge(N+1))
    return N, edges, 0.5*(edges[:-1]+edges[1:]), np.diff(edges)

def define_bins_2D(h):
    Nx = h.GetNbinsX()
    Ny = h.GetNbinsY()
    
    x_edges = np.array([h.GetXaxis().GetBinLowEdge(i+1) for i in range(Nx)])
    x_edges = np.append(x_edges, h.GetXaxis().GetBinUpEdge(Nx))
    
    y_edges = np.array([h.GetYaxis().GetBinLowEdge(j+1) for j in range(Ny)])
    y_edges = np.append(y_edges, h.GetYaxis().GetBinUpEdge(Ny))

    return Nx, Ny, x_edges, y_edges

def histo_values_errors(h):
    N = h.GetNbinsX()
    values = np.array([h.GetBinContent(i+1) for i in range(N)])
    errors = np.array([h.GetBinError(i+1) for i in range(N)])
    return values, errors

def histo_values_2D(h, error=False):
    Nx = h.GetNbinsX()
    Ny = h.GetNbinsY()
    values = np.array([
        [h.GetBinContent(i+1, j+1) for i in range(Nx)]
        for j in range(Ny)
    ])
    return values

@dataclass
class InputArgs:
    xtitle: str    
    ytitle: str
    rebin: tuple = None
    var: str = ''
    unit: str = ''
    fit: bool = False
    fit_mean: float = 0.9
    fit_rms: float = 0.05
    exclusive: bool = False
    logy: bool = False
    trim_x: bool = False

class Plotter:
    def __init__(self, label, fontsize=18, era='Phase2', grid_color='grey'):
        self._fig, self._ax = plt.subplots(figsize=(10, 10))
        self.fontsize = fontsize
        
        if era == 'Phase2': era='Phase-2'; en='14'
        elif era == 'Run3': era='Run-3'; en='13.6'
        hep.cms.text(f' {era} Simulation Preliminary', ax=self._ax, fontsize=fontsize)
        utils.lumitext(label + f" | {en} TeV", ax=self._ax, fontsize=fontsize)
        if grid_color:
            self._ax.grid(which='major', color=grid_color)
        
        self.extensions = ('png', 'pdf')

    @property
    def fig(self):
        return self._fig

    @property
    def ax(self):
        return self._ax

    def labels(self, x, y, legend_title=None, legend_loc='best'):
        self._ax.set_xlabel(x)
        self._ax.set_ylabel(y)
        if legend_title is not None:
            self._ax.legend(title=legend_title,
                            title_fontsize=self.fontsize, fontsize=self.fontsize,
                            loc=legend_loc)

    def limits(self, x=None, y=None, logY=False, logX=False):
        if x:
            self._ax.set_xlim(x)
        if y:
            self._ax.set_ylim(y)
        if logX:
            self._ax.set_xscale('log')
        if logY:
            self._ax.set_yscale('log')

    def limits_with_margin(self, mdValues, mdErrors, logY=False, logX=False):
        amin, amax = float('inf'), float('-inf')

        if not isinstance(mdValues, (list,tuple)):
            mdValues = [mdValues]
            mdErrors = [mdErrors]
            
        for values, errors in zip(mdValues, mdErrors):
            values[np.isinf(values) | np.isnan(values)] = 0.
            errors[np.isinf(errors) | np.isnan(errors)] = 0.
            
            up = values + errors
            do = values - errors

            diff_step = 0.05 * abs(up.max()-do.min())
            if logY:
                amin = min(amin, (max(values.min(), 1e-5)))
                amax = max(amax, up.max() + 10*diff_step)
            else:
                amin = min(amin, do.min() - diff_step)
                amax = max(amax, up.max() + 2*diff_step)

        self.limits(y=(amin,amax), logY=logY)

    def save(self, name):
        for ext in self.extensions:
            if NO_SAVE:
                break
            utils.debug('Saving ' + name + '.' + ext)
            plt.savefig(name + '.' + ext)
        plt.close()

def projectSlice(h, low, high, name, exclusive=False):
    """
    Y projection of an x-slice; if exclusive, the bin at the upper edge is not included.
    """
    ax = h.GetXaxis()
    if exclusive:
        eps = 1e-6 * (high - low)
        return h.ProjectionY(name, ax.FindBin(low + eps), ax.FindBin(high - eps), "e")
    return h.ProjectionY(name, ax.FindBin(low), ax.FindBin(high), "e")

def snapEdges(h, edges):
    """Slice edges moved to the nearest x-bin edge of h (the booked binning is coarse), without duplicates."""
    ax = h.GetXaxis()
    snapped = []
    for e in edges:
        b = min(max(ax.FindFixBin(e), 1), ax.GetNbins())
        c = min((ax.GetBinLowEdge(b), ax.GetBinUpEdge(b)), key=lambda x: abs(x - e))
        if not snapped or c > snapped[-1] + 1e-9:
            snapped.append(round(c, 6))
    return tuple(snapped)

def fitResponseSlices(histos, prefixes, name, edges, mean0=0.97, rms0=0.05):
    """
    Gaussian core fit of each x-slice of a 2D response histogram, for every prefix.
    Adds FromFitMean_/FromFitWidth_/FromFitResolution_<name> 1D histograms to `histos`
    (width = sigma, resolution = sigma/mean); slices without a fit are left empty.
    If no slice of a curve has a valid fit, the curve is computed from the plain slice mean
    (mean +- error, width = RMS, resolution = RMS/mean) and flagged in FALLBACK.
    """
    base = os.path.basename(name)
    for prefix in prefixes:
        h = histos[f'{prefix}/{name}']
        edges = snapEdges(h, edges)
        edges_c = array.array('d', edges)
        out = {kind: ROOT.TH1F(f'{prefix}_FromFit{kind}_{base}'.replace('/', '_'), f'FromFit{kind}_{base}',
                               len(edges) - 1, edges_c) for kind in ('Mean', 'Width', 'Resolution')}
        for kind in out:
            out[kind].SetDirectory(0)
            histos[f'{prefix}/FromFit{kind}_{base}'] = out[kind]
        def fill(i, m, em, sig, esig):
            res = sig / m
            out['Mean'].SetBinContent(i, m)
            out['Mean'].SetBinError(i, em)
            out['Width'].SetBinContent(i, sig)
            out['Width'].SetBinError(i, esig)
            out['Resolution'].SetBinContent(i, res)
            out['Resolution'].SetBinError(i, res * np.hypot(esig / sig if sig else 0., em / m))

        projs, nfit, bad = [], 0, []
        for k in [k for k in PTFALLBACK if k[0] == f'{prefix}/FromFitMean_{base}']: PTFALLBACK.discard(k)
        for i, (low, high) in enumerate(zip(edges[:-1], edges[1:]), 1):
            hproj = projectSlice(h, low, high, f'{prefix}_{base}_fit{i}'.replace('/', '_'), True)
            projs.append(hproj)
            gaus = utils.findBestGaussianCoreFit(hproj, meanForRange=mean0, rmsForRange=rms0, quiet=True)
            if gaus is None:
                continue
            m = gaus.GetParameter(1)
            if m <= 0:
                continue
            fill(i, m, gaus.GetParError(1), abs(gaus.GetParameter(2)), gaus.GetParError(2))
            if gaus.GetParError(1) <= 0 or not gaus.GetXmin() <= m <= gaus.GetXmax():
                bad.append(i) # converged outside its window
            else:
                nfit += 1
        key = f'{prefix}/FromFitMean_{base}'
        FALLBACK.discard(key)
        for i in bad:
            hproj = projs[i - 1]
            if nfit and hproj.GetEntries() >= MIN_MEAN_ENTRIES and hproj.GetMean() > 0:
                fill(i, hproj.GetMean(), hproj.GetMeanError(), hproj.GetRMS(), hproj.GetRMSError())
                PTFALLBACK.add((key, i))
                print(f'PTFALLBACK {key} {i}')
            else:
                BADFIT.add((key, i))
        if nfit == 0:
            for i, hproj in enumerate(projs, 1):
                if hproj.GetEntries() >= MIN_MEAN_ENTRIES and hproj.GetMean() > 0:
                    fill(i, hproj.GetMean(), hproj.GetMeanError(), hproj.GetRMS(), hproj.GetRMSError())
                    FALLBACK.add(key)
                    BADFIT.discard((key, i))

PT_XLIM = None    # user override (low, high)
PT_MAX = None     # auto-trimmed pT upper edge
MULT_XLIM = None  # user override of the multiplicity range
MULT_MAX = {}     # auto-trimmed multiplicity upper edge: 'truth' (truth/sim objects) and 'reco' (clusters)
RESPONSE_XLIM = None

def lastFilledEdge(h):
    """Upper edge of the last non-empty bin of a 1D histogram."""
    for i in range(h.GetNbinsX(), 0, -1):
        if h.GetBinContent(i) != 0:
            return h.GetXaxis().GetBinUpEdge(i)
    return None

def firstFilledEdge(h):
    """Lower edge of the first non-empty bin of a 1D histogram."""
    for i in range(1, h.GetNbinsX() + 1):
        if h.GetBinContent(i) != 0:
            return h.GetXaxis().GetBinLowEdge(i)
    return None

def axisHists(af, dqm_dir):
    """Histograms of the file used to trim the pT and multiplicity axes."""
    return {n: h for n in TESTER['axis'] for h in [af.Get(f'{dqm_dir}/{n}')] if h}

def setAxisMax(histos):
    """Sets the pT (rounded up to 10 GeV) and multiplicity (to 10) upper limits to the last filled bin over the files."""
    global PT_MAX
    def top(names):
        edges = [lastFilledEdge(h) for c in histos for k, h in c.items() if k in names]
        return [e for e in edges if e]
    axis = dict(zip(('pt', 'truth', 'reco'), TESTER['axis']))
    e = top((axis['pt'],))
    PT_MAX = float(np.ceil(max(e) / 10.) * 10.) if e else None
    for cls in ('truth', 'reco'):
        e = top((axis[cls],))
        MULT_MAX[cls] = float(np.ceil(max(e) / 10.) * 10.) if e else None
    utils.debug(f'pT range: {PT_XLIM if PT_XLIM else (0., PT_MAX)}; multiplicity: {MULT_XLIM if MULT_XLIM else MULT_MAX}')

def ptHigh():
    return PT_XLIM[1] if PT_XLIM else PT_MAX

def multHigh(cls):
    return MULT_XLIM[1] if MULT_XLIM else MULT_MAX.get(cls)

def isPt(name):
    return os.path.basename(name).endswith('Pt')

def multClass(name):
    """'reco' for cluster multiplicities (Fake, Merge, Reco*), 'truth' for truth/sim ones, None if not a multiplicity."""
    base = os.path.basename(name)
    if not base.endswith('Mult'):
        return None
    return 'reco' if base.startswith(('Fake', 'Merge', 'Reco')) else 'truth'

def xLimits(name, bin_edges):
    """x-range of a plot: trimmed for pT and multiplicity variables, full otherwise."""
    if isPt(name):
        if PT_XLIM:
            return tuple(PT_XLIM)
        if PT_MAX:
            return (bin_edges[0], min(bin_edges[-1], PT_MAX))
    cls = multClass(name)
    if cls:
        if MULT_XLIM:
            return tuple(MULT_XLIM)
        if MULT_MAX.get(cls):
            return (bin_edges[0], min(bin_edges[-1], MULT_MAX[cls]))
    return (bin_edges[0], bin_edges[-1])

def trimEdges(edges, hi):
    """Drops the edges above hi and ends the list at hi."""
    return tuple(edges) if hi is None else tuple(e for e in edges if e < hi) + (hi,)

def responseSlices(table):
    """Response slice table with the pT and multiplicity slices following the trimmed ranges."""
    return {k: (trimEdges(v, ptHigh()) if k == 'Pt' else trimEdges(v, multHigh('truth')) if k == 'Mult' else v)
            for k, v in table.items()}

def plotProject(h, sample_label, era, props, rebin_edges, outname):
    """
    Project and plot slices of a 2D histogram.
    """
    colors_iter = iter(colorblind_palette)
    rebin_edges = snapEdges(h, rebin_edges)

    valuesList, errorsList, los, his = [], [], [], []
    fit_params = {} if props.fit else None
    plotter = Plotter(sample_label, grid_color=None, era=era)
    
    for ibin, (low, high) in enumerate(zip(rebin_edges[:-1],rebin_edges[1:])):
        hproj = projectSlice(h, low, high, h.GetName() + "_proj" + str(ibin), props.exclusive)
    
        nbins, bin_edges, bin_centers, bin_widths = define_bins(hproj)
        values, errors = histo_values_errors(hproj)
        errors /= 2
        if firstFilledEdge(hproj) is not None:
            los.append(firstFilledEdge(hproj))
            his.append(lastFilledEdge(hproj))
        valuesList.append(values)
        errorsList.append(errors)
        
        line = plotter.ax.stairs(values, bin_edges, linewidth=2,
                                 baseline=None, color=next(colors_iter))

        label = f"{low} < {props.var} < {high} {props.unit}"
        plotter.ax.errorbar(bin_centers, values, xerr=None, yerr=errors,
                            color=line.get_edgecolor(),
                            fmt='s', label=label, **errorbar_kwargs)

        if props.fit:
            gausTF1 = utils.findBestGaussianCoreFit(hproj, meanForRange=props.fit_mean, rmsForRange=props.fit_rms, quiet=True)
            if gausTF1 is None:
                fit_params[(low,high)] = (None, None, None, None)
            else:
                nsigmas = 3
                xfunc = np.linspace(gausTF1.GetParameter(1) - nsigmas*abs(gausTF1.GetParameter(2)),
                                    gausTF1.GetParameter(1) + nsigmas*abs(gausTF1.GetParameter(2)))
                yfunc = np.array([gausTF1.Eval(xi) for xi in xfunc])
                if not (gausTF1.GetParameter(1) < hproj.GetBinLowEdge(1)
                        or gausTF1.GetParameter(1) > hproj.GetBinLowEdge(hproj.GetNbinsX())):
                    plotter.ax.plot(xfunc, yfunc, color=line.get_edgecolor(),
                                    linewidth=1., linestyle='-')
                fit_params[(low,high)] = (gausTF1.GetParameter(1), gausTF1.GetParameter(2),
                                          gausTF1.GetParError(1), gausTF1.GetParError(2))
            
    plotter.limits_with_margin(valuesList, errorsList, logY=props.logy)
    if props.trim_x:
        xlo, xhi = (min(los), max(his)) if los else (None, None)
        if RESPONSE_XLIM:
            plotter.limits(x=tuple(RESPONSE_XLIM))
        elif xlo is not None:
            plotter.limits(x=(np.floor(xlo * 10) / 10., np.ceil(xhi * 10) / 10.))
    
    plotter.labels(x=props.xtitle, y=props.ytitle, legend_title='')    
    plotter.ax.grid(color='grey', axis='x')    
    plt.tight_layout()
    plotter.save(outname)
    return fit_params

def drawCurve(ax, x, v, err, color, openmask, label, ylim, shift=0., tag=None):
    """Draws a curve; points outside ylim are pinned to the nearest edge with an outward arrow and their value."""
    x, v, openmask = np.asarray(x), np.asarray(v, float), np.asarray(openmask, bool)
    err = np.asarray(err, float)
    if err.ndim == 1: err = np.array([err, err])
    fin = np.isfinite(v)
    lo, hi = ylim if ylim else (-np.inf, np.inf)
    inside = fin & (v >= lo) & (v <= hi)
    above, below = fin & (v > hi), fin & (v < lo)
    kw = dict(color=color, fmt='s', **errorbar_kwargs)
    ax.errorbar(x, np.where(inside & ~openmask, v, np.nan), xerr=None, yerr=err, label=label, **kw)
    if (inside & openmask).any():
        ax.errorbar(x[inside & openmask], v[inside & openmask], xerr=None, yerr=err[:, inside & openmask], mfc='white', **kw)
    nx = 0
    trans = blended_transform_factory(ax.transData, ax.transAxes) + ScaledTranslation(shift / 72., 0, ax.figure.dpi_scale_trans)
    for mask, top in ((above, True), (below, False)):
        for xi, vi, op in zip(x[mask], v[mask], openmask[mask]):
            ya, sg = (0.97, 1) if top else (0.03, -1)
            ax.plot([xi], [ya], marker='s', color=color, mfc='white' if op else color, ms=7, ls='', transform=trans, clip_on=False)
            ax.annotate('', xy=(xi, ya + 0.03 * sg), xytext=(xi, ya), xycoords=trans, textcoords=trans,
                        arrowprops=dict(arrowstyle='->', color=color, lw=1.5), annotation_clip=False)
            ax.annotate(f'{vi:.3g}', xy=(xi, ya), xycoords=trans, xytext=(0, -9 * sg), textcoords='offset points',
                        rotation=90, ha='center', va='top' if top else 'bottom', fontsize=9, color=color, annotation_clip=False)
            nx += 1
    if os.environ.get('PF_POINTCHECK') and tag:
        print('POINTCHECK ' + json.dumps(dict(tag=tag, ylim=list(ylim) if ylim else None, v=[None if not np.isfinite(a) else float(a) for a in v],
                                              drawn=int(inside.sum()), pinned=nx)))
    return fin.any() and openmask[fin].any()

def plotOverlay(subdirs, cached_histos, name, match_by_score, sample_label, era, props, outdir, legend_title='', comparison=False):
    """
    Plots 1D distributions, overlaying plots with identical names in different 'subdirs'.
    """
    colors_iter = iter(colorblind_palette)
    
    
    plotter = Plotter(sample_label, grid_color=None, era=era)
    kind = fitKind(name)
    nofit = [f"{sub}/{name}" in FALLBACK for sub in subdirs] if kind else []
    anyopen = False
    isRate = any(x in name for x in ('Eff', 'Fake', 'Split', 'Merge'))
    ylim = (0, 1.1) if isRate else fitYlim(name, outdir)
    if ylim: plotter.limits(y=ylim)
    for isub, sub in enumerate(subdirs):
        root_hist = cached_histos[f"{sub}/{name}"]
        rebin = props.rebin
        if multClass(name) and '_vs_' in name:  # rate plots: from the displayed range, not below 1 unit per bin
            lim = xLimits(name, define_bins(root_hist)[1])
            rebin = autoFactor(root_hist.GetNbinsX(), (lim[1] - lim[0]) / root_hist.GetBinWidth(1), TARGET_BINS_1D)
        if rebin is not None:
            root_hist = root_hist.Clone(f"{name}" + "_clone")
            root_hist.SetDirectory(0) # detach from file
            if isinstance(rebin, (int, float)):
                root_hist = root_hist.Rebin(int(rebin), f"{name}" + "_rebin")
            elif hasattr(rebin, '__iter__'):
                bin_edges_c = array.array('d', rebin)
                root_hist = root_hist.Rebin(len(bin_edges_c) - 1, f"{name}" + "_rebin", bin_edges_c)
            else:
                raise ValueError(f"Unknown type for rebin: {type(rebin)}")

        nbins, bin_edges, bin_centers, bin_widths = define_bins(root_hist)
        values, errors = histo_values_errors(root_hist)
        if 'Fake' in name: values = np.array([1-i if i != 0 else np.nan for i in values])
        if 'FromFit' in name: values = np.where(values == 0, np.nan, values)
        if 'FromFit' not in name: errors /= 2 # fit errors are full parameter errors
        if kind: # mean-fallback curves are recorded apart and used only if the folder has no fitted points
            good, pf = np.array(goodBins(cached_histos, sub, name)), np.array(ptFallback(sub, name))
            if isFallback(sub, name):
                recordRange(outdir, kind, values, errors, good, True)
            else:
                recordRange(outdir, kind, values, errors, good & ~pf)
                recordRange(outdir, kind, values, errors, good & pf, True)
    
        openpts = pf if kind and not isFallback(sub, name) else np.zeros(len(values), bool)
        line = plotter.ax.stairs(values, bin_edges, linewidth=2,
                                 baseline=None, color=next(colors_iter))

        sublabel = thresholdLabel(sub)
        if kind and f"{sub}/{name}" in FALLBACK and (comparison or not all(nofit)):
            sublabel += ', mean (no fit)'
        
        if isRate:
            eff_filt, (err_filt_lo, err_filt_hi), up_error, transform = rate_errorbar_declutter(plotter, values, errors, 0)
            yerr = [err_filt_lo, err_filt_hi]
        else:
            yerr = errors
        anyopen = drawCurve(plotter.ax, bin_centers, values, yerr, line.get_edgecolor(), openpts, sublabel, ylim,
                            shift=(isub - (len(subdirs) - 1) / 2.) * 6, tag=f'{outdir}/{name}/{sub}') or anyopen
        plotter.limits(x=xLimits(name, bin_edges))

    if anyopen:
        plotter.ax.errorbar([], [], yerr=[], color='black', fmt='s', mfc='white', label='open: mean (no fit)', **errorbar_kwargs)
    ytitle = props.ytitle
    if nofit and all(nofit) and not comparison:
        plotter.ax.text(0.97, 0.03, 'mean (no fit)', transform=plotter.ax.transAxes, ha='right', va='bottom',
                        fontsize=plotter.fontsize)
        ytitle = ytitle.replace(', fit', '')
    plotter.labels(x=props.xtitle, y=ytitle, legend_title=legend_title)
    plotter.ax.grid(color='grey')
    plt.tight_layout()
    plotter.save( os.path.join(outdir, name) )

def plot2D(h, sample_label, era, props, outname):
    """
    Plot with mplhep's hist2d (preserves ROOT bin edges, color bar included)
    empty bins will be invisible (background color).
    Optional props: logz, xlim, ylim, zlim (low, high), keepzero (draw bins with value 0).
    """
    plotter = Plotter(sample_label, fontsize=15, era=era)

    nbins_x, nbins_y, x_edges, y_edges = define_bins_2D(h)
    values = histo_values_2D(h)

    if not props.get('keepzero'):
        values = np.where(values == 0., np.nan, values)
    kw = dict(cmap='viridis', shading='auto')
    if props.get('zlim'):
        kw.update(vmin=props['zlim'][0], vmax=props['zlim'][1])
    valid = values[np.isfinite(values)]
    if props.get('logz') and valid.size and valid.min() > 0 and valid.min() < valid.max():
        kw = dict(cmap='viridis', shading='auto', norm=LogNorm(vmin=valid.min(), vmax=valid.max()))
    pcm = plotter.ax.pcolormesh(x_edges, y_edges, values, **kw)

    plotter.limits(x=props.get('xlim'), y=props.get('ylim'))
    plotter.labels(x=props['xtitle'], y=props['ytitle'])
    plotter.fig.colorbar(pcm, ax=plotter.ax, label=props['var'])
    plt.tight_layout()
    plotter.save(outname)

AXIS_TITLES = {'En': 'Energy [GeV]', 'Pt': r'$p_{T}$ [GeV]', 'PtLow': r'$p_{T}$ [GeV]', 'Eta': r'$\eta$',
               'Phi': r'$\phi$', 'Mult': 'Multiplicity', 'Time': 'Time [ns]'}
PAIR_RE = re.compile(r'^(.*?)(En|PtLow|Pt|Eta|Phi|Mult|Time)_(En|PtLow|Pt|Eta|Phi|Mult|Time)$')

def filledRange2D(h, axis):
    """(low, high) edges of the filled range of one axis of a 2D histogram, None if empty."""
    p = h.ProjectionX('_px') if axis == 'x' else h.ProjectionY('_py')
    return firstFilledEdge(p), lastFilledEdge(p)

def axisLimit2D(var, cls, h, axis):
    """Plot range of one 2D axis: trimmed for pT and multiplicity, to the filled range for eta and time, else None."""
    ax = h.GetXaxis() if axis == 'x' else h.GetYaxis()
    lo, hi = ax.GetXmin(), ax.GetXmax()
    if var in ('Pt', 'PtLow'):
        top = ptHigh() if var == 'Pt' else None
        return (PT_XLIM[0], PT_XLIM[1]) if PT_XLIM and var == 'Pt' else (lo, min(hi, top)) if top else None
    if var == 'Mult':
        top = multHigh(cls)
        return (MULT_XLIM[0], MULT_XLIM[1]) if MULT_XLIM else (lo, min(hi, top)) if top else None
    if var in ('Eta', 'Time'):
        flo, fhi = filledRange2D(h, axis)
        return (flo, fhi) if flo is not None and fhi > flo else None
    return None

def is2D(h):
    return h.InheritsFrom('TH2')

def nonEmpty(h):
    return h.GetEntries() > 0 and h.Integral() > 0

def props2D(name, h, titles, var='# entries', rate=False):
    """plot2D props of a raw map of the truth-graph tester from its name (<prefix><X>_<Y>), None if not recognised."""
    base = os.path.basename(name)
    if base.startswith('Response'):
        x = base.rsplit('_', 1)[1]
        if x not in AXIS_TITLES:
            return None
        p = dict(xtitle=TESTER['obj'] + ' ' + AXIS_TITLES[x], ytitle=titles['response'], var=var, logz=True)
        p['xlim'] = axisLimit2D(x, 'truth', h, 'x')
        return p
    m = PAIR_RE.match(base)
    if not m:
        return None
    pre, x, y = m.groups()
    cls = 'reco' if pre.startswith('Reco') else 'truth'
    side = 'Cluster ' if cls == 'reco' else TESTER['obj'] + ' '
    return dict(xtitle=(side if x != 'Time' else 'Cluster ') + AXIS_TITLES[x], ytitle=(side if y != 'Time' else 'Cluster ') + AXIS_TITLES[y],
                var=var, logz=not rate, xlim=axisLimit2D(x, cls, h, 'x'), ylim=axisLimit2D(y, cls, h, 'y'))

def divisorFactor(n, want):
    """Divisor of n nearest to want (ties go to the smaller one)."""
    return min((d for d in range(1, n + 1) if n % d == 0), key=lambda d: (abs(d - want), d))

def autoFactor(n, visible, target):
    """Divisor of n whose merged bins are nearest (in log) to visible/target visible bins per axis, at least 1."""
    want = max(visible / target, 1.)
    return min((d for d in range(1, n + 1) if n % d == 0), key=lambda d: (abs(np.log(d / want)), d))

def visibleBins(h, axis, lim):
    """Number of bins of a 2D axis shown: within lim if given, else within the filled range."""
    ax = h.GetXaxis() if axis == 'x' else h.GetYaxis()
    if lim is None:
        lim = filledRange2D(h, axis)
    lo, hi = (ax.GetXmin(), ax.GetXmax()) if lim[0] is None else (max(lim[0], ax.GetXmin()), min(lim[1], ax.GetXmax()))
    return max((hi - lo) / ax.GetBinWidth(1), 1.)

def rebinFactors(h, xlim=None, ylim=None):
    """Rebin2D factors of a 2D histogram: --rebin2d if given, else aiming at TARGET_BINS_2D visible bins per axis."""
    nx, ny = h.GetNbinsX(), h.GetNbinsY()
    if REBIN2D:
        return divisorFactor(nx, REBIN2D[0]), divisorFactor(ny, REBIN2D[1])
    return autoFactor(nx, visibleBins(h, 'x', xlim), TARGET_BINS_2D), autoFactor(ny, visibleBins(h, 'y', ylim), TARGET_BINS_2D)

def rebin2D(h, factors):
    """Coarser copy of a 2D histogram."""
    fx, fy = factors
    if fx == 1 and fy == 1:
        return h
    out = h.Rebin2D(fx, fy, h.GetName() + '_rb')
    out.SetDirectory(0)
    return out

def rateMap(num, den, fake=False):
    """num/den as a new TH2 (efficiency, or 1 - num/den for the fake rate); empty denominator bins are NaN."""
    out = den.Clone(den.GetName() + ('_fake' if fake else '_eff'))
    out.SetDirectory(0)
    for i in range(1, den.GetNbinsX() + 1):
        for j in range(1, den.GetNbinsY() + 1):
            d = den.GetBinContent(i, j)
            r = num.GetBinContent(i, j) / d if d > 0 else float('nan')
            out.SetBinContent(i, j, 1. - r if fake else r)
    return out

def makeMaps2D(cached, subdirs, args, titles):
    """
    2D plots: raw maps (top-level ones in odir, per-threshold ones in odir/<subdir>) and
    efficiency / fake-rate maps (num/den of the raw maps) in odir/<subdir>.
    """
    if NO_SAVE:
        return
    utils.debug('Start 2D plots...')
    def draw(h, name, props, outdir, ref=None):
        if h and is2D(h) and nonEmpty(ref or h) and props:
            plot2D(h if ref is not None else rebin2D(h, rebinFactors(h, props.get('xlim'), props.get('ylim'))), args.sample_label, args.era, props, os.path.join(outdir, name))
    for key, h in cached.items():
        if '/' in key or not is2D(h) or key.startswith(('Eff_vs', 'Fake_vs')):
            continue
        if key == 'truthToRecoShEnF_Score':
            continue
        if key.startswith('truthToReco'):
            axes = {'Score': 'Truth to Reco score', 'ShEnF': 'Truth to Reco shared energy fraction'}
            kind, other = key[len('truthToReco'):].split('_')
            ytitle = axes[other] if other in axes else {'En': 'Energy [GeV]', 'Mult': 'Truth multiplicity'}[other]
            props = dict(xtitle=axes[kind], ytitle=ytitle, var='# truth objects', logz=True,
                         ylim=axisLimit2D(other, 'truth', h, 'y') if other == 'Mult' else None)
        else:
            props = props2D(key, h, titles)
        draw(h, key, props, args.odir)
    for sub in subdirs:
        outdir = os.path.join(args.odir, sub)
        for key, h in cached.items():
            if key.startswith(sub + '/') and is2D(h) and not key.split('/', 1)[1].startswith(('Eff_vs', 'Fake_vs')):
                name = key.split('/', 1)[1]
                if name.startswith(TESTER['rate_only']): # only used as numerators/denominators of the rate maps
                    continue
                draw(h, name, props2D(name, h, titles, var='# clusters' if name.startswith('Reco') else '# ' + TESTER['cls']), outdir)
        for key in [k for k in cached if '/' not in k and is2D(cached[k])]:
            m = PAIR_RE.match(key)
            if not m or m.group(1) not in TESTER['den']:
                continue
            truth = m.group(1) == TESTER['den'][0]
            suffix = key[len(m.group(1)):]
            den = cached[key]
            # (numerator, plot prefix, label, fake): efficiency/fake from the matched, split/merge from the multi-matched
            specs = TESTER['specs'][:2] if truth else TESTER['specs'][2:]
            for num, prefix, label, fake in specs:
                nname = f"{sub}/{num}{suffix}"
                if nname not in cached:
                    continue
                props = props2D(key, den, titles, var=label, rate=True)
                fac = rebinFactors(den, props.get('xlim'), props.get('ylim'))
                rate = rateMap(rebin2D(cached[nname], fac), rebin2D(den, fac), fake=fake)
                props.update(zlim=(0., 1.), keepzero=True)
                draw(rate, prefix + suffix, props, outdir, ref=den)
    utils.debug('2D plots done.')

def plot1D(h, sample_label, era, props, outname, xticks=None):

    plotter = Plotter(sample_label, fontsize=15, era=era)
    nbins, bin_edges, bin_centers, bin_widths = define_bins(h)
    values, errors = histo_values_errors(h)
    errors /= 2

    plotter.ax.errorbar(bin_centers, values, xerr=None, yerr=errors,
                        fmt='s', color='black', label=props['var'], **errorbar_kwargs)
    plotter.ax.stairs(values, bin_edges, color='black', linewidth=2, baseline=None)

    plotter.limits_with_margin(values, errors, logY=props['logy'])
    plotter.labels(x=props['xtitle'], y=props['ytitle'])
    if xticks is not None:  # tick labels at bin centres only
        plotter.ax.set_xticks(list(xticks.keys()), list(xticks.values()))
        plotter.ax.set_xticks([], minor=True)

    plt.tight_layout()
    plotter.save( os.path.join(outname) )


def cacheDir(afile, dqm_dir):
    """
    Returns the sub-directory names and all histograms (keyed by 'subdir/name') of a DQM folder.
    """
    subdirs, cached = [], {}
    directory = afile.GetDirectory(dqm_dir)
    for key in directory.GetListOfKeys():
        obj = key.ReadObj()
        if isinstance(obj, ROOT.TDirectory):
            subdirs.append(obj.GetName())
            for subkey in afile.GetDirectory(f"{dqm_dir}/{obj.GetName()}").GetListOfKeys():
                cached[f"{obj.GetName()}/{subkey.GetName()}"] = subkey.ReadObj()
    return subdirs, cached

RESPONSE_SLICES = {'En': (0., 10., 20., 40., 60., 100., 150., 250.), 'Pt': (0., 5., 10., 20., 40., 60., 100., 200.),
                   'Eta': (-1.56, -1.04, -0.52, 0., 0.52, 1.04, 1.56), 'Phi': (-3.5, -2.1, -0.7, 0.7, 2.1, 3.5),
                   'Mult': (0., 60., 120., 180., 250., 300., 350., 400., 500., 800.)}

def fitProps(titles, resp, var, xtitle):
    """
    InputArgs of the fitted response mean and resolution overlays: {FromFit name: InputArgs}.
    """
    suffix = f' ({resp.lower()}), fit' if resp else ', fit'
    return {f'FromFitMean_Response{resp}E_{var}': InputArgs(ytitle=titles['response'] + suffix, xtitle=xtitle),
            f'FromFitResolution_Response{resp}E_{var}': InputArgs(ytitle=titles['resolution'] + suffix, xtitle=xtitle),
            f'FromFitWidth_Response{resp}E_{var}': InputArgs(ytitle=r'$\sigma(E^{Reco}/E^{Sim})$' + suffix, xtitle=xtitle)}

def comparisonNames(titles):
    """
    Quantities overlaid in comparison mode: {name: InputArgs}.
    """
    axes = {'En': ('Energy [GeV]', None), 'Pt': (r'$p_{T}$ [GeV]', None), 'Eta': (r'$\eta$', None),
            'Phi': (r'$\phi$', None), 'Mult': ('Multiplicity', None)}
    rates = {'Eff': 'eff', 'Split': 'split', 'SplitBrem': 'split', 'SplitAlgo': 'split', 'Fake': 'fake', 'Merge': 'merge'}
    ytitles = {'SplitBrem': 'Brem/conversion split rate', 'SplitAlgo': 'Algorithmic split rate'}
    pref = {r: TESTER['obj'] + ' ' for r in ('Eff', 'Split', 'SplitBrem', 'SplitAlgo')}
    names = {}
    for var, (xtitle, rebin) in axes.items():
        for rate, key in rates.items():
            names[f'{rate}_vs_{var}'] = InputArgs(ytitle=ytitles.get(rate, titles[key + '_cut' if key in ('fake', 'merge') else key]), rebin=rebin,
                                                  xtitle=pref.get(rate, 'Cluster ') + xtitle)
    return names

def makeComparisonPlots(files, labels, dqm_dir, args, titles):
    """
    Overlays the same quantities of several DQM files, one set of plots per score threshold.
    """
    caches, thresholds, afiles = [], None, []  # keep files open: histograms belong to them
    for fname in files:
        afile = ROOT.TFile.Open(fname)
        afiles.append(afile)
        utils.checkRootDir(afile, dqm_dir)
        utils.debug(f'Caching {fname}')
        subdirs, cached = cacheDir(afile, dqm_dir)
        thresholds = subdirs if thresholds is None else [t for t in thresholds if t in subdirs]
        caches.append(cached)

    setAxisMax([axisHists(af, dqm_dir) for af in afiles])
    names = comparisonNames(titles)
    axes_titles = {'En': 'Energy [GeV]', 'Pt': r'$p_{T}$ [GeV]', 'Eta': r'$\eta$', 'Phi': r'$\phi$', 'Mult': 'Multiplicity'}
    for thr in thresholds:
        outdir = utils.createDir(os.path.join(args.odir, thr))
        # re-key histograms by file label, so that plotOverlay overlays the files
        merged = {f'{lab}/{key[len(thr)+1:]}': h for lab, c in zip(labels, caches)
                  for key, h in c.items() if key.startswith(thr + '/')}
        thr_text = thresholdLabel(thr)
        sample = args.sample_label
        for name, props in names.items():
            if f'{labels[0]}/{name}' not in merged:
                utils.debug(f'Histogram {name} not found, skipping.')
                continue
            plotOverlay(labels, merged, name, args.match_by_score, sample, args.era, props, outdir=outdir, legend_title=thr_text, comparison=True)
        for resp in TESTER['resp']:
            for var, edges in responseSlices(RESPONSE_SLICES).items():
                rname = f'Response{resp}E_{var}'
                if f'{labels[0]}/{rname}' not in merged:
                    continue
                fitResponseSlices(merged, labels, rname, edges)
                for fname, props in fitProps(titles, resp, var, TESTER['obj'] + ' ' + axes_titles[var]).items():
                    plotOverlay(labels, merged, fname, args.match_by_score, sample, args.era, props, outdir=outdir, legend_title=thr_text, comparison=True)
    utils.debug('Comparison plots done.')

def makeTruthGraphPlots(afile, dqm_dir, args, titles):
    """
    Plots for the PFClusterTruthGraphTester folders (caloBoundary truth objects).
    """
    utils.debug('Start caching truth-graph PFCluster histograms...')
    subdirs, cached_histos = [], {}
    directory = afile.GetDirectory(dqm_dir)
    for key in directory.GetListOfKeys():
        obj = key.ReadObj()
        if isinstance(obj, ROOT.TDirectory):
            subdirs.append(obj.GetName())
            for subkey in afile.GetDirectory(f"{dqm_dir}/{obj.GetName()}").GetListOfKeys():
                cached_histos[f"{obj.GetName()}/{subkey.GetName()}"] = subkey.ReadObj()
        else:
            cached_histos[key.GetName()] = key.ReadObj()
    for subdir in subdirs:
        utils.createDir(f'{args.odir}/{subdir}')
    setAxisMax([cached_histos])

    axes = {'En': ('Energy [GeV]', None), 'Pt': (r'$p_{T}$ [GeV]', None), 'Eta': (r'$\eta$', None),
            'Phi': (r'$\phi$', None), 'Mult': ('Multiplicity', None)}
    rates = {'Eff': 'eff', 'Split': 'split', 'SplitBrem': 'split', 'SplitAlgo': 'split'}
    names = {}
    for var, (xtitle, rebin) in axes.items():
        for rate, key in rates.items():
            ytitle = {'SplitBrem': 'Brem/conversion split rate', 'SplitAlgo': 'Algorithmic split rate'}.get(rate, titles[key])
            names[f'{rate}_vs_{var}'] = InputArgs(ytitle=ytitle, rebin=rebin, xtitle=TESTER['obj'] + ' ' + xtitle)
        for rate, key in (('Fake', 'fake_cut'), ('Merge', 'merge_cut')):
            names[f'{rate}_vs_{var}'] = InputArgs(ytitle=titles[key], rebin=rebin, xtitle='Cluster ' + xtitle)
    for name, props in names.items():
        if f"{subdirs[0]}/{name}" not in cached_histos:
            utils.debug(f'Histogram {name} not found, skipping.')
            continue
        plotOverlay(subdirs, cached_histos, name, args.match_by_score, args.sample_label, args.era, props, outdir=args.odir)

    # Gaussian core fit of the response in x-slices (mean and sigma/mean)
    for resp in TESTER['resp']:
        for var, edges in responseSlices(RESPONSE_SLICES).items():
            rname = f'Response{resp}E_{var}'
            if f'{subdirs[0]}/{rname}' not in cached_histos:
                continue
            fitResponseSlices(cached_histos, subdirs, rname, edges)
            for fname, props in fitProps(titles, resp, var, TESTER['obj'] + ' ' + axes[var][0]).items():
                plotOverlay(subdirs, cached_histos, fname, args.match_by_score, args.sample_label, args.era, props, outdir=args.odir)
            pprops = InputArgs(fit=True, exclusive=True, fit_mean=0.97, fit_rms=0.05, trim_x=True, xtitle=titles['response'],
                               ytitle='# ' + TESTER['cls'], var=axes[var][0].split(' [')[0], unit='[GeV]' if var in ('En', 'Pt') else '')
            for subdir in subdirs:
                plotProject(cached_histos[f'{subdir}/{rname}'], args.sample_label, args.era, pprops, rebin_edges=edges,
                            outname=os.path.join(args.odir, subdir, rname + '_Projected'))

    for subdir in subdirs:
        for hname in ('TruthSplitClass',):
            if f'{subdir}/{hname}' in cached_histos:
                props = dict(xtitle='0 = algorithmic, 1 = brem/conversion', ytitle='# extra clusters',
                             var='Split classification', logy=False)
                plot1D(cached_histos[f'{subdir}/{hname}'], args.sample_label, args.era, props,
                       outname=os.path.join(args.odir, subdir, hname), xticks={0.5: '0', 1.5: '1'})
    for hname, props in {'truthToRecoShEnF': dict(xtitle='Truth to Reco shared energy fraction', ytitle='# truth objects',
                                                  var='Truth', logy=False),
                         'truthToRecoScore': dict(xtitle='Truth to Reco score', ytitle='# truth objects',
                                                  var='Truth', logy=False),
                         'recoToTruthScore': dict(xtitle='Reco to Truth score', ytitle='# clusters',
                                                  var='Truth', logy=False)}.items():
        if hname in cached_histos:
            plot1D(cached_histos[hname], args.sample_label, args.era, props, outname=os.path.join(args.odir, hname))
    makeMaps2D(cached_histos, subdirs, args, titles)
    utils.debug('Truth-graph plots done.')


if __name__ == '__main__':

    class DependencyAction(argparse.Action):
        def __call__(self, parser, namespace, values, option_string=None):
            if option_string == "--compare_files_labels" and not namespace.compare_files:
                parser.error("`--compare_files_labels` requires `--compare_files` to be set")
            if len(values) != len(namespace.compare_files):
                parser.error("`--compare_files_labels` must have the same size as `--compare_files`")
            setattr(namespace, self.dest, values)
        
    class HelpFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
        pass

    description = """\
Make the ECAL PF cluster validation plots (PNG and PDF) from harvested DQM files.

Input: DQMIO harvested ROOT file(s), i.e. the output of the HARVESTING step, for instance
  cmsDriver.py step3 -s HARVESTING:@hltValidation --filetype DQM --scenario pp --mc <conditions/geometry/era> \\
      --filein file:step2_inDQM.root --fileout file:step3.root -n -1 --python_filename step3_cfg.py
  followed by `cmsRun step3_cfg.py`; the plots are read from the DQM folder
  HLT/ParticleFlow/TruthGraph/caloBoundary/{MatchByScore,MatchByShEnF}/PFClusterValidation/<Score*|ShEnF*>
  (PFClusterTruthGraphTester: truth objects at the calorimeter boundary). With --tester legacy the legacy
  PFClusterTester output is read instead, from HLT/ParticleFlow/{MatchByScore,MatchByShEnF}/PFClusterValidation
  (SimCluster-based truth; no split-class or brem/algorithmic split plots, EnFrac/EnSimTrack variants not plotted).

Modes:
  single       -f FILE: one sample, one set of plots per association threshold, plus the 2D histograms
               (raw maps and efficiency/fake-rate maps).
  comparison   -x FILE1 FILE2 ... -y LABEL1 LABEL2 ...: the same 1D quantities of several files overlaid
               (no 2D plots).

Output layout (--odir): one sub-directory per association threshold, named after the matching and the
threshold (Score0p1, Score0p4, Score0p7 for --match_by_score 1; ShEnF0p1, ... for --match_by_score 0, only present if the ShEnF testers were enabled with addShEnFPFClusterTesters), each with
efficiency / split / fake / merge rates, fitted response and resolution, projected response slices and,
in single mode, the 2D efficiency and fake-rate maps. The raw 2D histograms are written in --odir.
Comparison mode writes the same 1D plots with one curve per file."""

    epilog = r"""examples (paths are placeholders; harvested files are DQM_<sample>_harvested.root):

  # single sample
  python3 makeHLTPFValidationPlots.py -f DQM_SingleElectron_harvested.root -o OUT/SingleElectron \
      -l 'Single e$^{-}$'

  # comparison of several files, one label per file (LaTeX allowed)
  python3 makeHLTPFValidationPlots.py -x DQM_d0.root DQM_d10.root DQM_d20.root \
      -y '$\Delta$=0 cm' '$\Delta$=10 cm' '$\Delta$=20 cm' -o OUT/comparison -l 'CloseBy e$^{-}$'

  # matching by shared energy fraction instead of score (folders ShEnF*)
  python3 makeHLTPFValidationPlots.py -x DQM_d0.root DQM_d10.root -y A B -o OUT/comparison_ShEnF \
      -l 'CloseBy e$^{-}$' --match_by_score 0

  # legacy PFClusterTester output, written to its own folder (also works with -x, --match_by_score and --ranges)
  python3 makeHLTPFValidationPlots.py -f DQM_SingleElectron_harvested.root -o OUT/SingleElectron/Legacy \
      -l 'Single e$^{-}$' --tester legacy

  # shared y-ranges of the fitted plots, per output folder (Mean, Resolution and Width each share one range
  # among the plots saved in the same folder): pass 1 collects (writes no plots), pass 2 plots with the ranges;
  # repeat the same commands with --ranges
  python3 makeHLTPFValidationPlots.py -f DQM_a.root -o OUT/a -l S --collect_ranges ranges.json
  python3 makeHLTPFValidationPlots.py -f DQM_b.root -o OUT/b -l S --collect_ranges ranges.json
  python3 makeHLTPFValidationPlots.py -f DQM_a.root -o OUT/a -l S --ranges ranges.json
  python3 makeHLTPFValidationPlots.py -f DQM_b.root -o OUT/b -l S --ranges ranges.json

  # manual axis ranges
  python3 makeHLTPFValidationPlots.py -f DQM_a.root -o OUT/a -l S \
      --pt_xlim 0 100 --mult_xlim 0 200 --response_xlim 0.5 1.5 \
      --response_ylim 0.8 1.2 --resolution_ylim 0 0.2 --width_ylim 0 0.2
"""
    parser = argparse.ArgumentParser(description=description, epilog=epilog, formatter_class=HelpFormatter)

    g_in = parser.add_argument_group('inputs (one of -f / -x is required)')
    mutual_excl2 = g_in.add_mutually_exclusive_group(required=True)
    mutual_excl2.add_argument('-f', '--file', help='Path to one harvested DQM ROOT file (single-sample mode).')
    mutual_excl2.add_argument('-x', '--compare_files', nargs='+', metavar='FILE',
                              help='Two or more harvested DQM ROOT files to overlay (comparison mode); needs -y.')
    g_in.add_argument('-y', '--compare_files_labels', nargs='+', action=DependencyAction, metavar='LABEL',
                      help='Legend labels of the -x files, one per file, in the same order (LaTeX allowed).')

    g_mode = parser.add_argument_group('mode and matching')
    g_mode.add_argument('--match_by_score', default=1, type=int,
                        help='1: associate clusters by score (Score* folders); 0: by shared energy fraction (ShEnF* folders).')
    g_mode.add_argument('--tester', default='truthgraph', choices=sorted(TESTERS),
                        help='Which tester wrote the plots: truthgraph = PFClusterTruthGraphTester (TruthGraph/caloBoundary folders), '
                        'legacy = PFClusterTester (SimCluster/CaloParticle-based, folders directly under ParticleFlow); '
                        'plots whose histograms the tester does not book are skipped. Use a different --odir (e.g. <sample>/Legacy).')
    g_mode.add_argument('--ticl', default=False, action='store_true',
                        help='Read the TiclBarrel DQM folder instead of ParticleFlow.')

    g_lab = parser.add_argument_group('output and labels')
    g_lab.add_argument('-o', '--odir', default="HLTPFValidationPlots", help='Output directory (created if missing).')
    g_lab.add_argument('-l', '--sample_label', default="", help='Sample label written at the top right of the plots (LaTeX allowed).')
    g_lab.add_argument('-e', '--era', default="Phase2", choices=['Phase2', 'Run3'], help='Era, sets the plot header.')
    g_lab.add_argument('--reco_energy_cut', default=1.0, type=float,
                       help='Reco cluster energy cut [GeV] of the truth-graph tester; only used in the fake/merge y-axis label (ignored with --tester legacy).')

    g_ax = parser.add_argument_group('axis ranges (default: automatic)')
    g_ax.add_argument('--pt_xlim', nargs=2, type=float, metavar=('LOW', 'HIGH'), default=None,
                      help='x-range of the pT plots [GeV]; default: up to the last filled bin.')
    g_ax.add_argument('--mult_xlim', nargs=2, type=float, metavar=('LOW', 'HIGH'), default=None,
                      help='x-range of the multiplicity plots; default: up to the last filled bin.')
    g_ax.add_argument('--response_xlim', nargs=2, type=float, metavar=('LOW', 'HIGH'), default=None,
                      help='x-range of the projected E_reco/E_truth response plots; default: the filled range.')
    g_ax.add_argument('--response_ylim', nargs=2, type=float, metavar=('LOW', 'HIGH'), default=None,
                      help='y-range of the fitted response-mean plots; overrides the per-folder shared range of --ranges.')
    g_ax.add_argument('--resolution_ylim', nargs=2, type=float, metavar=('LOW', 'HIGH'), default=None,
                      help='y-range of the fitted resolution plots; overrides the per-folder shared range of --ranges.')
    g_ax.add_argument('--width_ylim', nargs=2, type=float, metavar=('LOW', 'HIGH'), default=None,
                      help='y-range of the fitted width plots; overrides the per-folder shared range of --ranges.')

    g_2d = parser.add_argument_group('2D maps')
    g_2d.add_argument('--rebin2d', nargs=2, type=int, metavar=('NX', 'NY'), default=None,
                      help='Rebin factors of the x and y axes of all 2D plots (num and den are rebinned before the rate maps are divided). '
                      'A factor that does not divide the number of bins is replaced by the nearest divisor. '
                      f'Default: per axis, the divisor giving the number of bins closest to {TARGET_BINS_2D}.')

    g_rng = parser.add_argument_group('per-folder shared y-ranges of the fitted plots (two-pass flow)')
    g_rng.add_argument('--collect_ranges', default=None, metavar='JSON',
                       help='Pass 1: write no plots; merge the y-range of the well-fitted points of this run into JSON, per output folder and quantity '
                       '(curves computed with the mean fallback are ignored).')
    g_rng.add_argument('--ranges', default=None, metavar='JSON',
                       help='Pass 2: read the y-ranges written by --collect_ranges runs and apply them to the fitted plots of the same output folder '
                       '(folders are matched by absolute path; Mean, Resolution and Width have one range each per folder).')

    args = parser.parse_args()
    if args.response_ylim:
        RESPONSE_YLIM = tuple(args.response_ylim)
    if args.pt_xlim:
        PT_XLIM = tuple(args.pt_xlim)
    if args.mult_xlim:
        MULT_XLIM = tuple(args.mult_xlim)
    if args.response_xlim:
        RESPONSE_XLIM = tuple(args.response_xlim)
    if args.resolution_ylim:
        RESOLUTION_YLIM = tuple(args.resolution_ylim)
    if args.width_ylim:
        WIDTH_YLIM = tuple(args.width_ylim)
    if args.rebin2d:
        if min(args.rebin2d) < 1:
            parser.error('`--rebin2d` factors must be >= 1')
        REBIN2D = tuple(args.rebin2d)
    if args.ranges:
        SHARED_RANGES = {f: {k: tuple(v) for k, v in kinds.items()} for f, kinds in json.load(open(args.ranges)).items()}
    if args.collect_ranges:
        import atexit
        NO_SAVE = True
        atexit.register(lambda: writeRanges(args.collect_ranges))
    if args.compare_files:
        if len(args.compare_files) < 2:
            parser.error('`--compare_files` needs at least two files')
        if not args.compare_files_labels:
            parser.error('`--compare_files` requires `--compare_files_labels`')
        if len(args.compare_files_labels) != len(args.compare_files):
            parser.error('`--compare_files_labels` must have the same size as `--compare_files`')

    utils.createDir(args.odir)
    parentDir = os.path.dirname(args.odir)
    if args.odir[-1] == '/':
        parentDir = os.path.dirname(parentDir)
    utils.createIndexPHP(src=parentDir, dest=args.odir)
    
    fontsize = 16    
    errorbar_kwargs = dict(capsize=3, elinewidth=0.8, capthick=2, linewidth=2, linestyle='')

    titles = {'response': r"$E^{Reco}/E^{Sim}$", 
              'resolution': r"$\sigma(E^{Reco}/E^{Sim}) / <E^{Reco}/E^{Sim}>$", 
              'eff': 'Efficiency',
              'fake': 'Fake Rate',
              'split': 'Split Rate',
              'merge': 'Merge Rate',
              'fake_cut': f'Fake Rate ($E_{{cluster}} \\geq$ {args.reco_energy_cut:g} GeV)',
              'merge_cut': f'Merge Rate ($E_{{cluster}} \\geq$ {args.reco_energy_cut:g} GeV)'}

    if args.tester == 'legacy':  # the legacy tester has no reco-energy cut
        titles.update(fake_cut=titles['fake'], merge_cut=titles['merge'])

    if args.match_by_score == 1:
        matching = 'MatchByScore'
    else:
        matching = 'MatchByShEnF'
        print("### INFO: Using association by shared energy fraction.")
    if args.ticl:   sub_folder = 'TiclBarrel'
    else:           sub_folder = 'ParticleFlow'
    TESTER = TESTERS[args.tester]
    dqm_dir = f"DQMData/Run 1/HLT/Run summary/{sub_folder}/" + TESTER['path'].format(matching=matching)
    if args.compare_files:
        first = ROOT.TFile.Open(args.compare_files[0])
        utils.checkRootDir(first, dqm_dir)
        makeComparisonPlots(args.compare_files, args.compare_files_labels, dqm_dir, args, titles)
    else:
        afile = ROOT.TFile.Open(args.file)
        utils.checkRootDir(afile, dqm_dir)
        makeTruthGraphPlots(afile, dqm_dir, args, titles)
