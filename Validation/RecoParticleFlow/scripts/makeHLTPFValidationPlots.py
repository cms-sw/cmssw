#!/usr/bin/env python3

import os
import argparse
import numpy as np
import hist
import re
import utils
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory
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
SHARED_RANGES = {}    # kind -> (low, high), read from --ranges
RECORDS = {}          # kind -> [min, max] of the points plotted in this run (--collect_ranges)
NO_SAVE = False       # collect mode: do not write plots
FALLBACK = set()      # 'prefix/FromFitMean_name' curves computed from the slice mean instead of a fit
MIN_MEAN_ENTRIES = 10 # minimum entries of a slice for the mean fallback
RANGE_MARGIN = 0.05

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
    Slices of a fitted curve that enter the shared range: the mean and the resolution must have a relative error
    below 50% and the resolution must not exceed 1 (sigma > mean is a failed fit). Excluded points are still plotted.
    """
    base = os.path.basename(name)
    def get(kind):
        return histos[f"{sub}/FromFit{kind}_{base.split('_', 1)[1]}"]
    m, r = get('Mean'), get('Resolution')
    return [m.GetBinContent(i) > 0 and m.GetBinError(i) / 2 <= 0.5 * m.GetBinContent(i)
            and 0 < r.GetBinContent(i) <= 1 and r.GetBinError(i) / 2 <= 0.5 * r.GetBinContent(i)
            for i in range(1, m.GetNbinsX() + 1)]

def isFallback(sub, name):
    """True if the Mean/Resolution/Width curve of this plot was computed with the mean fallback."""
    return f"{sub}/FromFitMean_{os.path.basename(name).split('_', 1)[1]}" in FALLBACK

def recordRange(kind, values, errors, good):
    r = RECORDS.setdefault(kind, [np.inf, -np.inf])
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
        for kind, (lo, hi) in RECORDS.items():
            if np.isfinite(lo):
                old = data.get(kind, [np.inf, -np.inf])
                data[kind] = [min(old[0], lo), max(old[1], hi)]
        f.seek(0)
        f.truncate()
        json.dump(data, f)

def fitYlim(name):
    """y-range of a FromFit{Mean,Resolution,Width}_Response* plot: explicit override, else shared automatic range, else None."""
    kind = fitKind(name)
    if kind is None:
        return None
    over = {'Mean': RESPONSE_YLIM, 'Resolution': RESOLUTION_YLIM, 'Width': WIDTH_YLIM}[kind]
    if over:
        return over
    if kind in SHARED_RANGES:
        lo, hi = SHARED_RANGES[kind]
        pad = RANGE_MARGIN * (hi - lo)
        return (max(lo - pad, 0.) if kind != 'Mean' else lo - pad, hi + pad)
    return None

def thresholdLabel(folder):
    """Legend text of a threshold folder: Score0p9 -> 'score < 0.9', ShEnF0p9 -> 'ShEnF > 0.9'."""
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
    ratio: str = ''
    den: str = ''
    num: str = ''
    legden: str = ''
    legnum: str = ''
    var: str = ''
    name: str = ''
    unit: str = ''
    fit: bool = False
    fit_mean: float = 0.9
    fit_rms: float = 0.05
    exclusive: bool = False
    logy: bool = False
    normalize: bool = False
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

def fitResponseSlices(histos, prefixes, name, edges, mean0=0.97, rms0=0.05):
    """
    Gaussian core fit of each x-slice of a 2D response histogram, for every prefix.
    Adds FromFitMean_/FromFitWidth_/FromFitResolution_<name> 1D histograms to `histos`
    (width = sigma, resolution = sigma/mean); slices without a fit are left empty.
    If no slice of a curve has a valid fit, the curve is computed from the plain slice mean
    (mean +- error, width = RMS, resolution = RMS/mean) and flagged in FALLBACK.
    """
    edges_c = array.array('d', edges)
    base = os.path.basename(name)
    for prefix in prefixes:
        h = histos[f'{prefix}/{name}']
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

        projs, nfit = [], 0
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
            nfit += 1
        key = f'{prefix}/FromFitMean_{base}'
        FALLBACK.discard(key)
        if nfit == 0:
            for i, hproj in enumerate(projs, 1):
                if hproj.GetEntries() >= MIN_MEAN_ENTRIES and hproj.GetMean() > 0:
                    fill(i, hproj.GetMean(), hproj.GetMeanError(), hproj.GetRMS(), hproj.GetRMSError())
                    FALLBACK.add(key)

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

AXIS_HISTS = {'pt': ('TruthPt', 'SimClustersPt'), 'truth': ('TruthMult', 'SimClustersMult'), 'reco': ('RecoMult', 'RecoClustersMult')}

def axisHists(af, dqm_dir):
    """Histograms of the file used to trim the pT and multiplicity axes."""
    return {n: h for names in AXIS_HISTS.values() for n in names for h in [af.Get(f'{dqm_dir}/{n}')] if h}

def setAxisMax(histos):
    """Sets the pT (rounded up to 10 GeV) and multiplicity (to 10) upper limits to the last filled bin over the files."""
    global PT_MAX
    def top(names):
        edges = [lastFilledEdge(h) for c in histos for k, h in c.items() if k in names]
        return [e for e in edges if e]
    e = top(AXIS_HISTS['pt'])
    PT_MAX = float(np.ceil(max(e) / 10.) * 10.) if e else None
    for cls in ('truth', 'reco'):
        e = top(AXIS_HISTS[cls])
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

def legacyResponse():
    return {k: (x, trimEdges(e, ptHigh()) if k == 'Pt' else trimEdges(e, multHigh('truth')) if k == 'Mult' else e)
            for k, (x, e) in LEGACY_RESPONSE.items()}

def plotProject(h, sample_label, era, props, rebin_edges, outname):
    """
    Project and plot slices of a 2D histogram.
    """
    colors_iter = iter(colorblind_palette)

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

def plotOverlay(subdirs, cached_histos, name, match_by_score, sample_label, era, props, outdir, legend_title='', comparison=False):
    """
    Plots 1D distributions, overlaying plots with identical names in different 'subdirs'.
    """
    colors_iter = iter(colorblind_palette)
    
    
    plotter = Plotter(sample_label, grid_color=None, era=era)
    kind = fitKind(name)
    nofit = [f"{sub}/{name}" in FALLBACK for sub in subdirs] if kind else []
    for sub in subdirs:
        root_hist = cached_histos[f"{sub}/{name}"]
        if props.rebin is not None:
            root_hist = root_hist.Clone(f"{name}" + "_clone")
            root_hist.SetDirectory(0) # detach from file
            if isinstance(props.rebin, (int, float)):
                root_hist = root_hist.Rebin(int(props.rebin), f"{name}" + "_rebin")
            elif hasattr(props.rebin, '__iter__'):
                bin_edges_c = array.array('d', props.rebin)
                root_hist = root_hist.Rebin(len(bin_edges_c) - 1, f"{name}" + "_rebin", bin_edges_c)
            else:
                raise ValueError(f"Unknown type for rebin: {type(props.rebin)}")

        nbins, bin_edges, bin_centers, bin_widths = define_bins(root_hist)
        values, errors = histo_values_errors(root_hist)
        if 'Fake' in name: values = np.array([1-i if i != 0 else np.nan for i in values])
        if 'FromFit' in name: values = np.where(values == 0, np.nan, values)
        errors /= 2
        if kind and not isFallback(sub, name): # mean-fallback curves do not set the shared range
            recordRange(kind, values, errors, goodBins(cached_histos, sub, name))
    
        line = plotter.ax.stairs(values, bin_edges, linewidth=2,
                                 baseline=None, color=next(colors_iter))

        sublabel = thresholdLabel(sub)
        if kind and f"{sub}/{name}" in FALLBACK and (comparison or not all(nofit)):
            sublabel += ', mean (no fit)'
        
        if any(x in name for x in ('Eff', 'Fake', 'Split', 'Merge')):
            eff_filt, (err_filt_lo, err_filt_hi), up_error, transform = rate_errorbar_declutter(plotter, values, errors, 0)
            plotter.ax.errorbar(bin_centers, values, xerr=None, yerr=[err_filt_lo,err_filt_hi],
                            color=line.get_edgecolor(),
                            fmt='s', label=sublabel, **errorbar_kwargs)
            plotter.limits(y=(0,1.1), x=xLimits(name, bin_edges))
        else:
            plotter.ax.errorbar(bin_centers, values, xerr=None, yerr=errors,
                            color=line.get_edgecolor(),
                            fmt='s', label=sublabel, **errorbar_kwargs)
            plotter.limits(x=xLimits(name, bin_edges))
    if fitYlim(name):
        plotter.limits(y=fitYlim(name))

    ytitle = props.ytitle
    if nofit and all(nofit) and not comparison:
        plotter.ax.text(0.97, 0.03, 'mean (no fit)', transform=plotter.ax.transAxes, ha='right', va='bottom',
                        fontsize=plotter.fontsize)
        ytitle = ytitle.replace(', fit', '')
    plotter.labels(x=props.xtitle, y=ytitle, legend_title=legend_title)
    plotter.ax.grid(color='grey')
    plt.tight_layout()
    plotter.save( os.path.join(outdir, name) )

def plotOverlayRatio(subdirs, cached_histos, num, den, match_by_score, sample_label, era, props, outdir, legend_title=''):
    """
    Plots 1D distributions of numerator / denominator.
    """
    colors_iter = iter(colorblind_palette)
    
    plotter = Plotter(sample_label, grid_color=None, era=era)
    for sub in subdirs:
        hist_num = cached_histos[f"{sub}/{num}"]
        hist_den = cached_histos[f"{sub}/{den}"]

        if props.rebin is not None:
            hist_num = hist_num.Clone(f"{sub}/{num}" + "_clone")
            hist_den = hist_den.Clone(f"{sub}/{den}" + "_clone")
            hist_num.SetDirectory(0) # detach from file
            hist_den.SetDirectory(0) # detach from file

            if isinstance(props.rebin, (int, float)):
                hist_num = hist_num.Rebin(int(props.rebin), f"{sub}/{num}" + "_rebin")
                hist_den = hist_den.Rebin(int(props.rebin), f"{sub}/{den}" + "_rebin")
            elif hasattr(props.rebin, '__iter__'):
                bin_edges_c = array.array('d', props.rebin)
                hist_num = hist_num.Rebin(len(bin_edges_c) - 1, f"{sub}/{num}" + "_rebin", bin_edges_c)
                hist_den = hist_den.Rebin(len(bin_edges_c) - 1, f"{sub}/{den}" + "_rebin", bin_edges_c)
            else:
                raise ValueError(f"Unknown type for rebin: {type(props.rebin)}")
        
        nbins, bin_edges, bin_centers, bin_widths = define_bins(hist_num)
        num_vals, num_errors = histo_values_errors(hist_num)
        den_vals, den_errors = histo_values_errors(hist_den)

        ratio_vals = [s / m if m != 0 else np.nan for s, m in zip(num_vals, den_vals)]
        ratio_errors = [np.sqrt((ds / m)**2 + ((s / m) * (dm / m))**2) / 2 if m != 0 else np.nan
                        for s, ds, m, dm in zip(num_vals, num_errors, den_vals, den_errors)]

        line = plotter.ax.stairs(ratio_vals, bin_edges, linewidth=2,
                                 baseline=None, color=next(colors_iter))

        sublabel = thresholdLabel(sub)
        plotter.ax.errorbar(bin_centers, ratio_vals, xerr=None, yerr=ratio_errors,
                            color=line.get_edgecolor(),
                            fmt='s', label=sublabel, **errorbar_kwargs)

    # plotter.limits_with_margin(valuesList, errorsList, logY=props['logy'])
    plotter.limits(x=xLimits(vars1d.ratio, bin_edges))
    if "Resolution" in props.name:
        plotter.limits(y=(0, 0.7))
    plotter.labels(x=props.xtitle, y=props.ytitle, legend_title=legend_title)    
    plotter.ax.grid(color='grey')    
    plt.tight_layout()
    plotter.save( os.path.join(outdir, props.name) )

def plotEffComp1D(cached_histos, title, vars1d, outdir, text, sample_label, era, top_text=False, suffix=''):
    """
    Plots 1D distributions.
    """
    plotter = Plotter(sample_label, grid_color=None, era=era)
    ax2 = plotter.ax.twinx()
    eff_color = '#bd1f01'
    
    valuesList, errorsList = [], []
    colors_iter = iter(('black', 'blue'))

    histo_names = [vars1d.den, vars1d.num, vars1d.ratio]
    leg_names = [vars1d.legden, vars1d.legnum, '']
    rebin = vars1d.rebin
    doNormalize = vars1d.normalize
    logy = vars1d.logy
    xlabel = vars1d.xtitle
    ylabel = vars1d.ytitle

    for name, leglabel in zip(histo_names, leg_names):

        root_hist = cached_histos[name]

        if rebin is not None:
            root_hist = root_hist.Clone(f"{root_hist.GetName()}_clone")
            root_hist.SetDirectory(0) # detach from file

            if isinstance(rebin, (int, float)):
                root_hist = root_hist.Rebin(int(rebin), f"{root_hist.GetName()}_rebin")
            elif hasattr(rebin, '__iter__'):
                bin_edges_c = array.array('d', rebin)
                root_hist = root_hist.Rebin(len(bin_edges_c) - 1, f"{root_hist.GetName()}_rebin", bin_edges_c)
            else:
                raise ValueError(f"Unknown type for rebin: {type(rebin)}")

        nbins, bin_edges, bin_centers, bin_widths = define_bins(root_hist)
        values, errors = histo_values_errors(root_hist)
        errors /= 2

        # normalization
        if doNormalize:
            ylabel = '[a.u.]'
        if 'Eff' not in name and doNormalize and sum(values) > 0:
            errors /= sum(values)
            values /= sum(values)
        if 'Fake' in name:
            values = np.array([1-i if i != 0 else np.nan for i in values])
            
        if any(x in name for x in ('Eff', 'Fake', 'Split', 'Merge')):
            if 'Eff' in name:
                axis_name = 'Efficiency'
            elif 'Fake' in name:
                axis_name = 'Fake Rate'
            elif 'Split' in name:
                axis_name = 'Split Rate'
            elif 'Merge' in name:
                axis_name = 'Merge Rate'
            ax2.set_ylabel(axis_name, color=eff_color)
            ax2.set_ylim(-0.05, 1.15)

            eff_filt, (err_filt_lo, err_filt_hi), up_error, transform = rate_errorbar_declutter(plotter, values, errors, 0)
            ax2.stairs(eff_filt, bin_edges, linewidth=2, baseline=None, color=eff_color)
            ax2.errorbar(bin_centers, eff_filt, xerr=None, yerr=[err_filt_lo,err_filt_hi],
                         color=eff_color, fmt='s', label=leglabel, **errorbar_kwargs)

        else:
            line = plotter.ax.stairs(values, bin_edges, linewidth=2,
                                     baseline=None, color=next(colors_iter))
            plotter.ax.errorbar(bin_centers, values, xerr=None, yerr=errors,
                                color=line.get_edgecolor(),
                                fmt='s', label=leglabel, **errorbar_kwargs)

        valuesList.append(values)
        errorsList.append(errors)

    plotter.limits_with_margin(valuesList, errorsList, logY=logy)
    #plotter.limits(x=(-9,109), y=(10E-5, 10E4), logY=logy)
    plotter.labels(x=xlabel, y=ylabel, legend_title='')

    plotter.ax.text(0.03, 0.97, text, transform=plotter.ax.transAxes, fontsize=fontsize,
                    verticalalignment='top', horizontalalignment='left')

    if top_text:
        plotter.ax.text(0.97, 0.97, root_hist.GetTitle().replace('ET', r'$E_T$'),
                        transform=plotter.ax.transAxes, fontsize=fontsize,
                        verticalalignment='top', horizontalalignment='right')
    
    ax2.grid(color=eff_color, axis='y')
    ax2.tick_params(axis='y', labelcolor=eff_color)
    plotter.ax.grid(color=eff_color, axis='x')
    
    plt.tight_layout()
    plotter.save( os.path.join(outdir, title) )

def plot2D(h, sample_label, era, props, outname):
    """
    Plot with mplhep's hist2d (preserves ROOT bin edges, color bar included)
    empty bins will be invisible (background color).
    """
    plotter = Plotter(sample_label, fontsize=15, era=era)

    nbins_x, nbins_y, x_edges, y_edges = define_bins_2D(h)
    values = histo_values_2D(h)

    values = np.where(values == 0., np.nan, values)
    if 'logz' in props and props['logz']:
        values_log = values[~np.isnan(values)] # avoid log(0) errors
        pcm = plotter.ax.pcolormesh(
            x_edges, y_edges, values,
            cmap='viridis',
            shading='auto',
            norm=LogNorm(vmin=values_log.min(), vmax=values_log.max())
        )
    else:
        pcm = plotter.ax.pcolormesh(
            x_edges, y_edges, values,
            cmap='viridis',
            shading='auto'
        )

    plotter.labels(x=props['xtitle'], y=props['ytitle'])
    plotter.fig.colorbar(pcm, ax=plotter.ax, label=props['var'])
    plt.tight_layout()
    plotter.save(outname)
        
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

_EBINS = (0., 5., 10., 20., 40., 60., 100.)
LEGACY_RESPONSE = {'En': ('SimCluster Energy [GeV]', _EBINS), 'EnSimTrack': ('SimTrack Energy [GeV]', _EBINS),
                   'Pt': (r'$p_{T}$ [GeV]', _EBINS),
                   'EnFrac': ('Energy Fraction', (0., 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.)),
                   'Eta': (r'$\eta$', (-1.56, -1.04, -0.52, 0., 0.52, 1.04, 1.56)),
                   'Phi': (r'$\phi$', tuple(round(-3.5 + 0.7 * i, 1) for i in range(11))),
                   'Mult': ('Multiplicity', (0., 20., 40., 60., 80., 100., 150., 200.))}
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

def comparisonNames(titles, truth_graph):
    """
    Quantities overlaid in comparison mode: ({name: InputArgs}, [(sigma, mean, InputArgs)]).
    """
    ebins = (0., 5., 10., 20., 40., 60., 100.)
    ptbins = trimEdges((0., 5., 10., 20., 40., 60., 100., 150., 200.), ptHigh())
    axes = {'En': ('Energy [GeV]', 5 if truth_graph else 4, ebins), 'Pt': (r'$p_{T}$ [GeV]', 4, ptbins), 'Eta': (r'$\eta$', None, None),
            'Phi': (r'$\phi$', None, None), 'Mult': ('Multiplicity', 4, 4)}
    names, resolutions = {}, []
    if truth_graph:
        rates = {'Eff': 'eff', 'Split': 'split', 'SplitBrem': 'split', 'SplitAlgo': 'split', 'Fake': 'fake', 'Merge': 'merge'}
        ytitles = {'SplitBrem': 'Brem/conversion split rate', 'SplitAlgo': 'Algorithmic split rate'}
        resp = [(f'ResponseBestE_{{}}', ' (best)', 'ResolutionBest{}'), (f'ResponseSumE_{{}}', ' (sum)', 'ResolutionSum{}')]
        pref = {'Eff': 'Truth ', 'Split': 'Truth ', 'SplitBrem': 'Truth ', 'SplitAlgo': 'Truth '}
        default_pref = 'Cluster '
        rtitle = 'Truth '
    else:
        rates = {'Eff': 'eff', 'Split': 'split', 'Fake': 'fake', 'Merge': 'merge'}
        ytitles = {}
        resp = [('ResponseE_{}', '', 'Resolution{}')]
        pref, default_pref, rtitle = {}, '', ''
    for var, (xtitle, rebin, rrebin) in axes.items():
        for rate, key in rates.items():
            names[f'{rate}_vs_{var}'] = InputArgs(ytitle=ytitles.get(rate, titles[key + '_cut' if truth_graph and key in ('fake', 'merge') else key]), rebin=rebin,
                                                  xtitle=pref.get(rate, default_pref) + xtitle)
        # fitted response/resolution replace the (rebinned) mean and sigma
    if not truth_graph:
        names['Fake_vs_Time'] = InputArgs(ytitle=titles['fake'], rebin=4, xtitle='Time [ns]')
        names['Merge_vs_Time'] = InputArgs(ytitle=titles['merge'], rebin=4, xtitle='Time [ns]')
    return names, resolutions

def makeComparisonPlots(files, labels, dqm_dir, args, titles, truth_graph):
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
    names, resolutions = comparisonNames(titles, truth_graph)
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
        if truth_graph:
            for resp in ('Best', 'Sum'):
                for var, edges in responseSlices(RESPONSE_SLICES).items():
                    rname = f'Response{resp}E_{var}'
                    if f'{labels[0]}/{rname}' not in merged:
                        continue
                    fitResponseSlices(merged, labels, rname, edges)
                    for fname, props in fitProps(titles, resp, var, 'Truth ' + axes_titles[var]).items():
                        plotOverlay(labels, merged, fname, args.match_by_score, sample, args.era, props, outdir=outdir, legend_title=thr_text, comparison=True)
        else:
            for var, (xtitle, edges) in legacyResponse().items():
                rname = f'ResponseE_{var}'
                if f'{labels[0]}/{rname}' not in merged:
                    continue
                fitResponseSlices(merged, labels, rname, edges)
                for fname, props in fitProps(titles, '', var, xtitle).items():
                    plotOverlay(labels, merged, fname, args.match_by_score, sample, args.era, props, outdir=outdir, legend_title=thr_text, comparison=True)
        for num, den, props in resolutions:
            if f'{labels[0]}/{num}' in merged:
                plotOverlayRatio(labels, merged, num, den, args.match_by_score, sample, args.era, props, outdir=outdir, legend_title=thr_text)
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

    energy_bins = (0., 5., 10., 20., 40., 60., 100.)
    axes = {'En': ('Energy [GeV]', 5), 'Pt': (r'$p_{T}$ [GeV]', 4), 'Eta': (r'$\eta$', None),
            'Phi': (r'$\phi$', None), 'Mult': ('Multiplicity', 4)}
    rates = {'Eff': 'eff', 'Split': 'split', 'SplitBrem': 'split', 'SplitAlgo': 'split'}
    names = {}
    for var, (xtitle, rebin) in axes.items():
        for rate, key in rates.items():
            ytitle = {'SplitBrem': 'Brem/conversion split rate', 'SplitAlgo': 'Algorithmic split rate'}.get(rate, titles[key])
            names[f'{rate}_vs_{var}'] = InputArgs(ytitle=ytitle, rebin=rebin, xtitle='Truth ' + xtitle)
        for rate, key in (('Fake', 'fake_cut'), ('Merge', 'merge_cut')):
            names[f'{rate}_vs_{var}'] = InputArgs(ytitle=titles[key], rebin=rebin, xtitle='Cluster ' + xtitle)
    for name, props in names.items():
        if f"{subdirs[0]}/{name}" not in cached_histos:
            utils.debug(f'Histogram {name} not found, skipping.')
            continue
        plotOverlay(subdirs, cached_histos, name, args.match_by_score, args.sample_label, args.era, props, outdir=args.odir)

    # Gaussian core fit of the response in x-slices (mean and sigma/mean)
    for resp in ('Best', 'Sum'):
        for var, edges in responseSlices(RESPONSE_SLICES).items():
            rname = f'Response{resp}E_{var}'
            if f'{subdirs[0]}/{rname}' not in cached_histos:
                continue
            fitResponseSlices(cached_histos, subdirs, rname, edges)
            for fname, props in fitProps(titles, resp, var, 'Truth ' + axes[var][0]).items():
                plotOverlay(subdirs, cached_histos, fname, args.match_by_score, args.sample_label, args.era, props, outdir=args.odir)
            pprops = InputArgs(fit=True, exclusive=True, fit_mean=0.97, fit_rms=0.05, trim_x=True, xtitle=titles['response'],
                               ytitle='# truth objects', var=axes[var][0].split(' [')[0], unit='[GeV]' if var in ('En', 'Pt') else '')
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
    utils.debug('Truth-graph plots done.')


if __name__ == '__main__':

    def check_list_length(value):
        if len(value) <= 1:
            raise argparse.ArgumentTypeError("List must have more than one item")
        return value

    class DependencyAction(argparse.Action):
        def __call__(self, parser, namespace, values, option_string=None):
            if option_string == "--compare_files_labels" and not namespace.compare_files:
                parser.error("`--compare_files_labels` requires `--compare_files` to be set")
            if len(values) != len(namespace.compare_files):
                parser.error("`--compare_files_labels` must have the same size as `--compare_files`")
            setattr(namespace, self.dest, values)
        
    full_command = 'python3 Validation/RecoParticleFlow/scripts/makeHLTPFValidationPlots.py --odir <your_dir> -l TTbar -f <your_ROOT_file>'
    parser = argparse.ArgumentParser(description='Make HLT PF validation plots. \nExample command:\n' + full_command)
    parser.add_argument('-o', '--odir', default="HLTPFValidationPlots", help='Path to the output directory.')
    parser.add_argument('-l', '--sample_label', default="", help='Sample label for plotting.')
    parser.add_argument('-e', '--era', default="Phase2", help="Chose between ['Phase2', 'Run3'].")
    parser.add_argument('--EnFracCut', default=0.01, help='Cut on the sim cluster energy fraction.')
    parser.add_argument('--PtCut', default=0.1, help='Cut on the sim cluster energy fraction.')
    parser.add_argument('--match_by_score', default=1, type=int, help='Use association based on score (if false, use shared energy fraction).')
    parser.add_argument('--reco_energy_cut', default=1.0, type=float,
                        help='Reco cluster energy cut [GeV] used in the truth-graph tester (label only).')
    parser.add_argument('--ticl', default=False, action='store_true', help='Use TiclBarrel folder.')
    parser.add_argument('--truth-graph', default=False, action='store_true',
                        help='Plot the truth-graph tester folders. Chosen automatically if the legacy folders are absent.')

    mutual_excl2 = parser.add_mutually_exclusive_group(required=True)
    mutual_excl2.add_argument('-f', '--file', help='Paths to the DQM ROOT file.')
    mutual_excl2.add_argument('-x', '--compare_files', nargs='+', type=check_list_length,
                              help='Compare the same collection in different DQM files.', )
    parser.add_argument('-y', '--compare_files_labels', nargs='+',
                        action=DependencyAction, help='Compare the same collection in different DQM files.',)
    
    parser.add_argument('--response_ylim', nargs=2, type=float, metavar=('LOW', 'HIGH'), default=None,
                        help='Override of the shared y-range of the response-mean plots (default: automatic, from --ranges).')
    parser.add_argument('--resolution_ylim', nargs=2, type=float, metavar=('LOW', 'HIGH'), default=None,
                        help='Override of the shared y-range of the fitted resolution plots.')
    parser.add_argument('--width_ylim', nargs=2, type=float, metavar=('LOW', 'HIGH'), default=None,
                        help='Override of the shared y-range of the fitted width plots.')
    parser.add_argument('--ranges', default=None, metavar='JSON',
                        help='JSON file with the shared y-ranges of the fitted plots, written by --collect_ranges runs.')
    parser.add_argument('--collect_ranges', default=None, metavar='JSON',
                        help='Collect mode: write no plots; merge the y-ranges of the fitted points of this run into JSON.')
    parser.add_argument('--pt_xlim', nargs=2, type=float, metavar=('LOW', 'HIGH'), default=None,
                        help='x-range of the pT plots (default: up to the last filled bin).')
    parser.add_argument('--mult_xlim', nargs=2, type=float, metavar=('LOW', 'HIGH'), default=None,
                        help='x-range of the multiplicity plots (default: up to the last filled bin).')
    parser.add_argument('--response_xlim', nargs=2, type=float, metavar=('LOW', 'HIGH'), default=None,
                        help='x-range of the projected response plots (default: the filled range).')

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
    if args.ranges:
        import json
        SHARED_RANGES = {k: tuple(v) for k, v in json.load(open(args.ranges)).items()}
    if args.collect_ranges:
        import atexit
        NO_SAVE = True
        atexit.register(lambda: writeRanges(args.collect_ranges))
    if args.compare_files and not args.compare_files_labels:
        parser.error('`--compare_files` requires `--compare_files_labels`')

    utils.createDir(args.odir)
    parentDir = os.path.dirname(args.odir)
    if args.odir[-1] == '/':
        parentDir = os.path.dirname(parentDir)
    utils.createIndexPHP(src=parentDir, dest=args.odir)
    
    fontsize = 16    
    colors = hep.style.CMS['axes.prop_cycle'].by_key()['color']
    markers = ('o', 's', 'd')
    errorbar_kwargs = dict(capsize=3, elinewidth=0.8, capthick=2, linewidth=2, linestyle='')

    nSimClustersLabel = '# SimClusters'
    nPFClustersLabel = '# PFClusters'

    titles = {'responsePt': r"$p_{T}^{Reco}/p_{T}^{Sim}$", 
              'response': r"$E^{Reco}/E^{Sim}$", 
              'av_responsePt': r"$<p_{T}^{Reco}/p_{T}^{Sim}>$", 
              'av_response': r"$<E^{Reco}/E^{Sim}>$", 
              'resolutionPt': r"$\sigma(p_{T}^{Reco}/p_{T}^{Sim}) / <p_{T}^{Reco}/p_{T}^{Sim}>$", 
              'resolution': r"$\sigma(E^{Reco}/E^{Sim}) / <E^{Reco}/E^{Sim}>$", 
              'eff': 'Efficiency',
              'fake': 'Fake Rate',
              'split': 'Split Rate',
              'merge': 'Merge Rate',
              'fake_cut': f'Fake Rate ($E_{{cluster}} \\geq$ {args.reco_energy_cut:g} GeV)',
              'merge_cut': f'Merge Rate ($E_{{cluster}} \\geq$ {args.reco_energy_cut:g} GeV)'}

    if args.match_by_score == 1:
        matching = 'MatchByScore'
    else:
        matching = 'MatchByShEnF'
        print("### INFO: Using association by shared energy fraction.")
    if args.ticl:   sub_folder = 'TiclBarrel'
    else:           sub_folder = 'ParticleFlow'
    dqm_dir = f"DQMData/Run 1/HLT/Run summary/{sub_folder}/{matching}/PFClusterValidation"
    truth_dir = f"DQMData/Run 1/HLT/Run summary/{sub_folder}/TruthGraph/caloBoundary/{matching}/PFClusterValidation"
    if args.compare_files:
        first = ROOT.TFile.Open(args.compare_files[0])
        use_truth = args.truth_graph or (not first.Get(dqm_dir) and first.Get(truth_dir))
        makeComparisonPlots(args.compare_files, args.compare_files_labels, truth_dir if use_truth else dqm_dir,
                            args, titles, bool(use_truth))
        raise SystemExit(0)
    afile = ROOT.TFile.Open(args.file)
    truth_dir = f"DQMData/Run 1/HLT/Run summary/{sub_folder}/TruthGraph/caloBoundary/{matching}/PFClusterValidation"
    if args.truth_graph or (not afile.Get(dqm_dir) and afile.Get(truth_dir)):
        makeTruthGraphPlots(afile, truth_dir, args, titles)
        raise SystemExit(0)
    utils.checkRootDir(afile, dqm_dir)

    utils.debug('Start caching PFCluster histograms...')
    subdirs = []
    cached_histos = {}
    directory = afile.GetDirectory(dqm_dir)
    for key in directory.GetListOfKeys():
        obj = key.ReadObj()
        if isinstance(obj, ROOT.TDirectory):
            subdirs.append(obj.GetName())
            subdir = afile.GetDirectory(f"{dqm_dir}/{obj.GetName()}")
            for subkey in subdir.GetListOfKeys():
                name = subkey.GetName()
                cached_histos[f"{obj.GetName()}/{name}"] = subkey.ReadObj()
        else:
            name = key.GetName()
            cached_histos[name] = key.ReadObj()
    utils.debug(' ...done.')
    setAxisMax([cached_histos])

    # create and setup folders
    for subdir in subdirs:
        utils.checkRootDir(afile, f"{dqm_dir}/{subdir}")
        utils.createDir(f'{args.odir}/{subdir}')
        utils.createIndexPHP(src=args.odir, dest=f'{args.odir}/{subdir}')

    for subdir in subdirs:       
        varsDict = {
            # Cluster efficiency
            f'{subdir}/Eff_vs_En': InputArgs(
                ratio=f'{subdir}/Eff_vs_En', 
                den=f'SimClustersEn', legden='SimClusters',
                num=f'{subdir}/SimClustersMatchedRecoClustersEn', legnum='Matched SimClusters',
                xtitle='SimCluster Energy [GeV]', ytitle=nSimClustersLabel, rebin=4, logy=False, normalize=False
            ),
            f'{subdir}/Eff_vs_EnFrac': InputArgs(
                ratio=f'{subdir}/Eff_vs_EnFrac', 
                den=f'SimClustersEnFrac', legden='SimClusters',
                num=f'{subdir}/SimClustersMatchedRecoClustersEnFrac', legnum='Matched SimClusters', 
                xtitle='Energy Fraction', ytitle=nSimClustersLabel, rebin=4, logy=False, normalize=False
            ),
            f'{subdir}/Eff_vs_EnSimTrack': InputArgs(
                ratio=f'{subdir}/Eff_vs_EnSimTrack', 
                den=f'SimClustersEnSimTrack', legden='SimClusters',
                num=f'{subdir}/SimClustersMatchedRecoClustersEnSimTrack', legnum='Matched SimClusters', 
                xtitle='SimTrack Energy [GeV]', ytitle=nSimClustersLabel, rebin=4, logy=False, normalize=False
            ),
            f'{subdir}/Eff_vs_Pt': InputArgs(
                ratio=f'{subdir}/Eff_vs_Pt', 
                den=f'SimClustersPt', legden='SimClusters',
                num=f'{subdir}/SimClustersMatchedRecoClustersPt', legnum='Matched SimClusters', 
                xtitle=r'$p_{T}$ [GeV]', ytitle=nSimClustersLabel, rebin=4, logy=False, normalize=False
            ),
            f'{subdir}/Eff_vs_Eta': InputArgs(
                ratio=f'{subdir}/Eff_vs_Eta', 
                den=f'SimClustersEta', legden='SimClusters',
                num=f'{subdir}/SimClustersMatchedRecoClustersEta', legnum='Matched SimClusters', 
                xtitle=r'$\eta$', ytitle=nSimClustersLabel, rebin=None, logy=False, normalize=False
            ),
            f'{subdir}/Eff_vs_Phi': InputArgs(
                ratio=f'{subdir}/Eff_vs_Phi', 
                den=f'SimClustersPhi', legden='SimClusters',
                num=f'{subdir}/SimClustersMatchedRecoClustersPhi', legnum='Matched SimClusters', 
                xtitle=r'$\phi$', ytitle=nSimClustersLabel, rebin=None, logy=False, normalize=False
            ),
            f'{subdir}/Eff_vs_Mult': InputArgs(
                ratio=f'{subdir}/Eff_vs_Mult', 
                den=f'SimClustersMult', legden='SimClusters',
                num=f'{subdir}/SimClustersMatchedRecoClustersMult', legnum='Matched SimClusters', 
                xtitle='Multiplicity', ytitle=nSimClustersLabel, rebin=4, logy=False, normalize=False
            ),
            # Cluster split rate
            f'{subdir}/Split_vs_En': InputArgs(
                ratio=f'{subdir}/Split_vs_En', 
                den=f'SimClustersEn', legden='SimClusters',
                num=f'{subdir}/SimClustersMultiMatchedRecoClustersEn', legnum='Multi Matched SimClusters', 
                xtitle='SimCluster Energy [GeV]', ytitle=nSimClustersLabel, rebin=4, logy=False, normalize=False
            ),
            f'{subdir}/Split_vs_EnFrac': InputArgs(
                ratio=f'{subdir}/Split_vs_EnFrac', 
                den=f'SimClustersEnFrac', legden='SimClusters',
                num=f'{subdir}/SimClustersMultiMatchedRecoClustersEnFrac', legnum='Multi Matched SimClusters', 
                xtitle='Energy Fraction', ytitle=nSimClustersLabel, rebin=4, logy=False, normalize=False
            ),
            f'{subdir}/Split_vs_EnSimTrack': InputArgs(
                ratio=f'{subdir}/Split_vs_EnSimTrack', 
                den=f'SimClustersEnSimTrack', legden='SimClusters',
                num=f'{subdir}/SimClustersMultiMatchedRecoClustersEnSimTrack', legnum='Multi Matched SimClusters', 
                xtitle='SimTrack Energy [GeV]', ytitle=nSimClustersLabel, rebin=4, logy=False, normalize=False
            ),
            f'{subdir}/Split_vs_Pt': InputArgs(
                ratio=f'{subdir}/Split_vs_Pt', 
                den=f'SimClustersPt', legden='SimClusters',
                num=f'{subdir}/SimClustersMultiMatchedRecoClustersPt', legnum='Multi Matched SimClusters', 
                xtitle=r'$p_{T}$ [GeV]', ytitle=nSimClustersLabel, rebin=4, logy=False, normalize=False
            ),
            f'{subdir}/Split_vs_Eta': InputArgs(
                ratio=f'{subdir}/Split_vs_Eta', 
                den=f'SimClustersEta', legden='SimClusters',
                num=f'{subdir}/SimClustersMultiMatchedRecoClustersEta', legnum='Multi Matched SimClusters', 
                xtitle=r'$\eta$', ytitle=nSimClustersLabel, rebin=None, logy=False, normalize=False
            ),
            f'{subdir}/Split_vs_Phi': InputArgs(
                ratio=f'{subdir}/Split_vs_Phi', 
                den=f'SimClustersPhi', legden='SimClusters',
                num=f'{subdir}/SimClustersMultiMatchedRecoClustersPhi', legnum='Multi Matched SimClusters', 
                xtitle=r'$\phi$', ytitle=nSimClustersLabel, rebin=None, logy=False, normalize=False
            ),
            f'{subdir}/Split_vs_Mult': InputArgs(
                ratio=f'{subdir}/Split_vs_Mult', 
                den=f'SimClustersMult', legden='SimClusters',
                num=f'{subdir}/SimClustersMultiMatchedRecoClustersMult', legnum='Multi Matched SimClusters', 
                xtitle='Multiplicity', ytitle=nSimClustersLabel, rebin=4, logy=False, normalize=False
            ),
        }

        # Compare pairs of variables
        for title, props in varsDict.items():
            plotEffComp1D(cached_histos, title, vars1d=props, outdir=args.odir, text='',
                          sample_label=args.sample_label, era=args.era, suffix=f'')

        varsDict = {
            # Cluster fake rate
            f'{subdir}/Fake_vs_En': InputArgs(
                ratio=f'{subdir}/Fake_vs_En', 
                den=f'RecoClustersEn', legden='RecoClusters',
                num=f'{subdir}/RecoClustersMatchedSimClustersEn', legnum='Matched RecoClusters', 
                xtitle='RecoCluster Energy [GeV]', ytitle=nPFClustersLabel, rebin=4, logy=True,
            ),
            f'{subdir}/Fake_vs_Eta': InputArgs(
                ratio=f'{subdir}/Fake_vs_Eta', 
                den=f'RecoClustersEta', legden='RecoClusters',
                num=f'{subdir}/RecoClustersMatchedSimClustersEta', legnum='Matched RecoClusters', 
                xtitle=r'$\eta$', ytitle=nPFClustersLabel,
            ),
            f'{subdir}/Fake_vs_Phi': InputArgs(
                ratio=f'{subdir}/Fake_vs_Phi', 
                den=f'RecoClustersPhi', legden='RecoClusters',
                num=f'{subdir}/RecoClustersMatchedSimClustersPhi', legnum='Matched RecoClusters', 
                xtitle=r'$\phi$', ytitle=nPFClustersLabel,
            ),
            f'{subdir}/Fake_vs_Mult': InputArgs(
                ratio=f'{subdir}/Fake_vs_Mult',
                den=f'RecoClustersMult', legden='RecoClusters',
                num=f'{subdir}/RecoClustersMatchedSimClustersMult', legnum='Matched RecoClusters', 
                xtitle='Multiplicity', ytitle=nPFClustersLabel, rebin=4,
            ),
            f'{subdir}/Fake_vs_Time': InputArgs(
                ratio=f'{subdir}/Fake_vs_Time', 
                den=f'RecoClustersTime', legden='RecoClusters',
                num=f'{subdir}/RecoClustersMatchedSimClustersTime', legnum='Matched RecoClusters', 
                xtitle='Time [ns]', ytitle=nPFClustersLabel, rebin=4, logy=True,
            ),
            # Cluster merge rate
            f'{subdir}/Merge_vs_En': InputArgs(
                ratio=f'{subdir}/Merge_vs_En', 
                den=f'RecoClustersEn', legden='RecoClusters',
                num=f'{subdir}/RecoClustersMultiMatchedSimClustersEn', legnum='Multi Matched RecoClusters', 
                xtitle='Energy [GeV]', ytitle=nPFClustersLabel, rebin=4),
            f'{subdir}/Merge_vs_Pt': InputArgs(
                ratio=f'{subdir}/Merge_vs_Pt', 
                den=f'RecoClustersPt', legden='RecoClusters',
                num=f'{subdir}/RecoClustersMultiMatchedSimClustersPt', legnum='Multi Matched RecoClusters', 
                xtitle=r'$p_{T}$ [GeV]', ytitle=nPFClustersLabel, rebin=4
            ),
            f'{subdir}/Merge_vs_Eta': InputArgs(
                ratio=f'{subdir}/Merge_vs_Eta', 
                den=f'RecoClustersEta', legden='RecoClusters',
                num=f'{subdir}/RecoClustersMultiMatchedSimClustersEta', legnum='Multi Matched RecoClusters', 
                xtitle=r'$\eta$', ytitle=nPFClustersLabel
            ),
            f'{subdir}/Merge_vs_Phi': InputArgs(
                ratio=f'{subdir}/Merge_vs_Phi', 
                den=f'RecoClustersPhi', legden='RecoClusters',
                num=f'{subdir}/RecoClustersMultiMatchedSimClustersPhi', legnum='Multi Matched RecoClusters', 
                xtitle=r'$\phi$', ytitle=nPFClustersLabel
            ),
            f'{subdir}/Merge_vs_Mult': InputArgs(
                ratio=f'{subdir}/Merge_vs_Mult', 
                den=f'RecoClustersMult', legden='RecoClusters',
                num=f'{subdir}/RecoClustersMultiMatchedSimClustersMult', legnum='Multi Matched RecoClusters', 
                xtitle='Multiplicity', ytitle=nPFClustersLabel, rebin=4
            ),
            f'{subdir}/Merge_vs_Time': InputArgs(
                ratio=f'{subdir}/Merge_vs_Time', 
                den=f'RecoClustersTime', legden='RecoClusters',
                num=f'{subdir}/RecoClustersMultiMatchedSimClustersTime', legnum='Multi Matched RecoClusters', 
                xtitle='Multiplicity', ytitle=nPFClustersLabel, rebin=4
            ),
        }

        # Compare pairs of variables
        for title, props in varsDict.items():
            plotEffComp1D(cached_histos, title, vars1d=props, outdir=args.odir, text='',
                          sample_label=args.sample_label, era=args.era, suffix=f'')

    varsOverlay = {
        "Eff_vs_En"                     : InputArgs(ytitle=titles['eff'], rebin=4, xtitle='SimCluster Energy [GeV]'),
        "Eff_vs_EnFrac"                 : InputArgs(ytitle=titles['eff'], rebin=4, xtitle='Energy Fraction'),
        "Eff_vs_EnSimTrack"             : InputArgs(ytitle=titles['eff'], rebin=5, xtitle='SimTrack Energy'),
        "Eff_vs_Pt"                     : InputArgs(ytitle=titles['eff'], rebin=4, xtitle='$p_{T} [GeV]$'),
        "Eff_vs_Eta"                    : InputArgs(ytitle=titles['eff'], xtitle=r'$\eta$'),
        "Eff_vs_Phi"                    : InputArgs(ytitle=titles['eff'], xtitle=r'$\phi$'),
        "Eff_vs_Mult"                   : InputArgs(ytitle=titles['eff'], rebin=4, xtitle='Multiplicity'),
        "Split_vs_En"                   : InputArgs(ytitle=titles['split'], rebin=4, xtitle='SimCluster Energy [GeV]'),
        "Split_vs_EnFrac"               : InputArgs(ytitle=titles['split'], rebin=5, xtitle='Energy Fraction'),
        "Split_vs_EnSimTrack"           : InputArgs(ytitle=titles['split'], rebin=4, xtitle='SimTrack Energy [GeV]'),
        "Split_vs_Pt"                   : InputArgs(ytitle=titles['split'], rebin=4, xtitle='$p_{T} [GeV]$'),
        "Split_vs_Eta"                  : InputArgs(ytitle=titles['split'], xtitle=r'$\eta$'),
        "Split_vs_Phi"                  : InputArgs(ytitle=titles['split'], xtitle=r'$\phi$'),
        "Split_vs_Mult"                 : InputArgs(ytitle=titles['split'], rebin=4, xtitle='Multiplicity'),
        "Fake_vs_En"                    : InputArgs(ytitle=titles['fake'], rebin=4, xtitle='Energy [GeV]'),
        "Fake_vs_Pt"                    : InputArgs(ytitle=titles['fake'], rebin=4, xtitle='$p_{T} [GeV]$'),
        "Fake_vs_Eta"                   : InputArgs(ytitle=titles['fake'], xtitle=r'$\eta$'),
        "Fake_vs_Phi"                   : InputArgs(ytitle=titles['fake'], xtitle=r'$\phi$'),
        "Fake_vs_Mult"                  : InputArgs(ytitle=titles['fake'], rebin=4, xtitle='Multiplicity'),
        "Fake_vs_Time"                  : InputArgs(ytitle=titles['fake'], rebin=4, xtitle='Time [ns]'),
        "Merge_vs_En"                   : InputArgs(ytitle=titles['merge'], rebin=4, xtitle='Energy [GeV]'),
        "Merge_vs_Pt"                   : InputArgs(ytitle=titles['merge'], rebin=4, xtitle='$p_{T} [GeV]$'),
        "Merge_vs_Eta"                  : InputArgs(ytitle=titles['merge'], xtitle=r'$\eta$'),
        "Merge_vs_Phi"                  : InputArgs(ytitle=titles['merge'], xtitle=r'$\phi$'),
        "Merge_vs_Mult"                 : InputArgs(ytitle=titles['merge'], rebin=4, xtitle='Multiplicity'),
        }
    for name, props in varsOverlay.items():
        plotOverlay(subdirs, cached_histos, name, args.match_by_score, args.sample_label, args.era, props, outdir=args.odir)

    vars2DProjection = {
        **{f'{subdir}/ResponseE_En':
           InputArgs(
               fit=True, trim_x=True, xtitle=titles['response'], ytitle='# Clusters', var=r'E', unit='[GeV]',
               rebin=(0., 20., 40., 60, 80., 100.)
           ) for subdir in subdirs},
        **{f'{subdir}/ResponseE_EnFrac':
           InputArgs(
               trim_x=True, xtitle=titles['response'], ytitle='# Clusters', var=r'Energy Fraction',
               rebin=(0., 0.1, 0.5, 0.9, 1.)
           ) for subdir in subdirs},
        **{f'{subdir}/ResponseE_EnSimTrack':
           InputArgs(
               trim_x=True, xtitle=titles['response'], ytitle='# Clusters', var=r'$E_{SimTrack}$', unit='[GeV]',
               rebin=(0., 20., 40., 60, 80., 100.)
           ) for subdir in subdirs},
        **{f'{subdir}/ResponseE_Pt':
           InputArgs(
               trim_x=True, xtitle=titles['response'], ytitle='# Clusters', var=r'$p_{T}$', unit='[GeV]',
               rebin=trimEdges((0., 20., 40., 60, 80., 100.), ptHigh())
           ) for subdir in subdirs},
        **{f'{subdir}/ResponseE_Eta':
           InputArgs(
               trim_x=True, xtitle=titles['response'], ytitle='# Clusters', var=r'$\eta$',
               rebin=(-1.5, -0.75, 0., 0.75, 1.5)
           ) for subdir in subdirs},
        **{f'{subdir}/ResponseE_Phi':
           InputArgs(
               trim_x=True, xtitle=titles['response'], ytitle='# Clusters', var=r'$\phi$',
               rebin=(-3.15, -1.5, 0., 1.5, 3.15)
           ) for subdir in subdirs},
        **{f'{subdir}/ResponseE_Mult':
           InputArgs(
               trim_x=True, xtitle=titles['response'], ytitle='# Clusters', var='Multiplicity',
               rebin=trimEdges((0, 50, 100, 150, 200), multHigh('truth'))
           ) for subdir in subdirs},
        'SimClustersEnFrac_Mult':
        InputArgs(
            xtitle='Multiplicity', ytitle='# Clusters', var='Energy Fraction',
            logy=True, rebin=(0., 0.005, 0.01, 0.02, 0.03, 1.)
        ),
    }

    fitpars = {}
    for name, props in vars2DProjection.items():
        root_hist = cached_histos[f"{name}"]
        fp = plotProject(root_hist, args.sample_label, args.era, props, rebin_edges=props.rebin,
                         outname=os.path.join(args.odir, name + '_Projected'))
        fitpars[name] = fp

    # Gaussian core fit of the response in x-slices (mean, sigma, sigma/mean)
    for var, (xtitle, edges) in legacyResponse().items():
        rname = f'ResponseE_{var}'
        if f'{subdirs[0]}/{rname}' not in cached_histos:
            continue
        fitResponseSlices(cached_histos, subdirs, rname, edges)
        for fname, fprops in fitProps(titles, '', var, xtitle).items():
            plotOverlay(subdirs, cached_histos, fname, args.match_by_score, args.sample_label, args.era, fprops, outdir=args.odir)

    vars2D = {
        # Clusters
        'SimClustersEnFrac_Mult': dict(ytitle='Multiplicity', var='# Sim Clusters', xtitle='Energy Fraction'),
        'SimClustersEn_Mult': dict(ytitle='Multiplicity', var='# Sim Clusters', xtitle='Energy [GeV]'),
        'SimClustersEn_Eta': dict(ytitle=r'$\eta$', var='# Sim Clusters', xtitle='Energy [GeV]'),
        'SimClustersEn_Phi': dict(ytitle=r'$\phi$', var='# Sim Clusters', xtitle='Energy [GeV]'),
        'SimClustersMult_Eta': dict(xtitle='Multiplicity', var='# Sim Clusters', ytitle=r'$\eta$'),
        'RecoClustersEn_Mult': dict(ytitle='Multiplicity', var='# Reco Clusters', xtitle='Energy [GeV]'),
        'RecoClustersEn_Eta': dict(ytitle=r'$\eta$', var='# Reco Clusters', xtitle='Energy [GeV]', logz=True),
        'RecoClustersEn_Phi': dict(ytitle=r'$\phi$', var='# Reco Clusters', xtitle='Energy [GeV]', logz=True),
        'RecoClustersMult_Eta': dict(xtitle='Multiplicity', var='# Reco Clusters', ytitle=r'$\eta$'),
        'RecoClustersEn_Time': dict(xtitle='Energy [GeV]', var='# Reco Clusters', ytitle='Time [ns]', logz=True),
        'RecoClustersEta_Time': dict(xtitle=r'$\eta$', var='# Reco Clusters', ytitle='Time [ns]', logz=True),
        'RecoClustersPhi_Time': dict(xtitle=r'$\phi$', var='# Reco Clusters', ytitle='Time [ns]', logz=True),
        'RecoClustersMult_Time': dict(xtitle=r'Multiplicity', var='# Reco Clusters', ytitle='Time [ns]', logz=True),
        # Hits in Clusters
        'RecoHitsInClustersEn_Eta': dict(xtitle='Energy [GeV]', ytitle=r'$\eta$', var='# Reco Hits in Clusters'),
        'RecoHitsInClustersEn_Phi': dict(xtitle='Energy [GeV]', ytitle=r'$\phi$', var='# Reco Hits in Clusters'),
        'RecoHitsInClustersEta_Phi': dict(xtitle=r'$\eta$', ytitle=r'$\phi$', var='# Reco Hits in Clusters'),
        'RecoHitsInClustersEn_Time': dict(xtitle='Energy [GeV]', ytitle=r'Time [ns]', var='# Reco Hits in Clusters'),
        'RecoHitsInClustersEta_Time': dict(xtitle=r'$\eta$', ytitle=r'Time [ns]', var='# Reco Hits in Clusters'),
        'RecoHitsInClustersPhi_Time': dict(xtitle=r'$\phi$', ytitle=r'Time [ns]', var='# Reco Hits in Clusters'),
        # Matched
        **{f'{subdir}/RecoClustersMatchedSimClustersEn_Eta': dict(
            xtitle='Energy [GeV]', var='# Matched Reco Clusters', ytitle=r'$\eta$', logz=True
        ) for subdir in subdirs},
        **{f'{subdir}/RecoClustersMatchedSimClustersEn_Phi': dict(
            xtitle='Energy [GeV]', var='# Matched Reco Clusters', ytitle=r'$\phi$', logz=True
        ) for subdir in subdirs},
        **{f'{subdir}/RecoClustersMatchedSimClustersEn_Time': dict(
            xtitle='Energy [GeV]', var='# Matched Reco Clusters', ytitle='Time [ns]', logz=True
        ) for subdir in subdirs},
        **{f'{subdir}/RecoClustersMatchedSimClustersEta_Time':  dict(
            xtitle=r'$\eta$', var='# Matched Reco Clusters', ytitle='Time [ns]', logz=True
        ) for subdir in subdirs},
        **{f'{subdir}/RecoClustersMatchedSimClustersPhi_Time':  dict(
            xtitle=r'$\phi$', var='# Matched Reco Clusters', ytitle='Time [ns]', logz=True
        ) for subdir in subdirs},
        **{f'{subdir}/RecoClustersMatchedSimClustersMult_Time': dict(
            xtitle='Multiplicity', var='# Matched Reco Clusters', ytitle='Time [ns]', logz=True
        ) for subdir in subdirs},
        # Score
        'simToRecoScore_En': dict(ytitle='SimCluster Energy [GeV]', var='# Clusters', xtitle='SimToReco Score'),
        'simToRecoScore_EnFrac': dict(ytitle='Energy Fraction', var='# Clusters', xtitle='SimToReco Score'),
        'simToRecoScore_EnSimTrack': dict(ytitle='SimTrack Energy [GeV]', var='# Clusters', xtitle='SimToReco Score'),
        'simToRecoScore_Mult': dict(ytitle='Multiplicity', var='# Clusters', xtitle='SimToReco Score'),
        'simToRecoShEnF_En': dict(ytitle='SimCluster Energy [GeV]', var='# Clusters', xtitle='SimToReco Shared Energy Fraction'),
        'simToRecoShEnF_EnFrac': dict(ytitle='Energy Fraction', var='# Clusters', xtitle='SimToReco Shared Energy Fraction'),
        'simToRecoShEnF_EnSimTrack': dict(ytitle='SimTrack Energy [GeV]', var='# Clusters', xtitle='SimToReco Shared Energy Fraction'),
        'simToRecoShEnF_Mult': dict(ytitle='Multiplicity', var='# Clusters', xtitle='SimToReco Shared Energy Fraction'),
        'simToRecoShEnF_Score': dict(ytitle='SimToReco Score', var='# Clusters', xtitle='SimToReco Shared Energy Fraction', logz=True),
    }

    vars2D.update({
        **{f'{subdir}/ResponseE_Eta': dict(ytitle=titles['response'], var='# Clusters', xtitle=r'$\eta$') for subdir in subdirs},
        **{f'{subdir}/ResponseE_Phi': dict(ytitle=titles['response'], var='# Clusters', xtitle=r'$\phi$') for subdir in subdirs},
    })

    # for name, props in vars2D.items():
    #     root_hist = cached_histos[f"{name}"]
    #     plot2D(root_hist, args.sample_label, args.era, props, outname=os.path.join(args.odir, name))

    vars1D = {
        'simToRecoShEnF': dict(xtitle='SimToReco Shared Energy Fraction', ytitle='# SimClusters', var='SimClusters', logy=False),
        'simToRecoScore': dict(xtitle='SimToReco Score', ytitle='# SimClusters', var='SimClusters', logy=False),
        'recoToSimScore': dict(xtitle='RecoToSim Score', ytitle='# SimClusters', var='SimClusters', logy=False),
    }

    # for name, props in vars1D.items():
    #     root_hist = cached_histos[f"{name}"]
    #     plot1D(root_hist, args.sample_label, args.era, props, outname=os.path.join(args.odir, name))

    ##################################################################################
    # Temporary hack to access CaloParticle histrograms
    ##################################################################################

    if args.ticl:   sub_folder = 'TiclBarrel'
    else:           sub_folder = 'ParticleFlow'
    dqm_dir = f"DQMData/Run 1/HLT/Run summary/{sub_folder}/{matching}/CaloParticles"
    afile = ROOT.TFile.Open(args.file)
    utils.checkRootDir(afile, dqm_dir)

    utils.debug('Start caching PFCluster histograms...')
    subdirs = []
    cached_histos = {}
    directory = afile.GetDirectory(dqm_dir)
    for key in directory.GetListOfKeys():
        obj = key.ReadObj()
        if isinstance(obj, ROOT.TDirectory):
            subdirs.append(obj.GetName())
            subdir = afile.GetDirectory(f"{dqm_dir}/{obj.GetName()}")
            for subkey in subdir.GetListOfKeys():
                name = subkey.GetName()
                cached_histos[f"{obj.GetName()}/{name}"] = subkey.ReadObj()
        else:
            name = key.GetName()
            cached_histos[name] = key.ReadObj()
    utils.debug(' ...done.')

    vars1D = {
        'CP_simToRecoShEnF': dict(xtitle='SimToReco Shared Energy Fraction', ytitle='# CaloParticles', var='CaloParticles', logy=False),
        'CP_simToRecoScore': dict(xtitle='SimToReco Score', ytitle='# CaloParticles', var='CaloParticles', logy=False),
        'CP_recoToSimScore': dict(xtitle='RecoToSim Score', ytitle='# CaloParticles', var='CaloParticles', logy=False),
    }

    # for name, props in vars1D.items():
    #     root_hist = cached_histos[f"{name}"]
    #     plot1D(root_hist, args.sample_label, args.era, props, outname=os.path.join(args.odir, name))
    
    vars2D = {
        'CP_simToRecoShEnF_Score': dict(ytitle='SimToReco Score', var='# CaloParticles', xtitle='SimToReco Shared Energy Fraction', logz=True),
    }

    # for name, props in vars2D.items():
    #     root_hist = cached_histos[f"{name}"]
    #     plot2D(root_hist, args.sample_label, args.era, props, outname=os.path.join(args.odir, name))
