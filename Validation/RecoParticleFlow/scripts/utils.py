import os
import shutil
import numpy as np
import ROOT
import mplhep as hep


def lumitext(text, ax=None, fontsize=None, **kw):
    """hep.cms.lumitext, or its equivalent in newer mplhep."""
    if hasattr(hep.cms, 'lumitext'):
        return hep.cms.lumitext(text, ax=ax, fontsize=fontsize, **kw)
    return hep.label.exp_text(exp='', text='', lumi=text, ax=ax, fontsize=fontsize, **kw)

def angleDiff(x1, x2):
    return np.arctan2(np.sin(x1 - x2), np.cos(x1 - x2))

def checkRootDir(afile, adir):
    if not afile.Get(adir):
        raise RuntimeError(f"Directory '{adir}' not found in {afile}")

def createIndexPHP(src, dest):
    """
    Copy the index php file of `src` into `dest`, unless already there.
    """
    php_file = os.path.join(src, 'index.php')
    if os.path.exists(php_file) and os.path.isdir(dest) and not os.path.exists(os.path.join(dest, 'index.php')):
        shutil.copy(php_file, dest)

def createDir(adir):
    """
    Create a directory; it and every missing level above it gets the index.php of its parent.
    """
    adir = os.path.abspath(adir)
    chain = []
    d = adir
    while d != os.path.dirname(d) and not os.path.exists(os.path.join(d, 'index.php')):
        chain.append(d)
        d = os.path.dirname(d)
    os.makedirs(adir, exist_ok=True)
    for d in reversed(chain):
        createIndexPHP(os.path.dirname(d), d)
    return adir

def debug(mes):
    print('### INFO: ' + mes)

def findBestGaussianCoreFit(histo, quiet=True, meanForRange=1., rmsForRange=0.1):
    """
    Implementation of a gaussian core fit.
    The meanForRange and rmsForRange are initial estimates for the position and width of the gaussian.
    The peak must lie within the initial estimates, otherwise the fit will fail.
    """
    nDataMin = 60
    if histo.Integral(1, histo.GetNbinsX()) < nDataMin:
        debug(f'[findBestGaussianCoreFit] The fit needs at least {nDataMin} data elements. Skipping.')
        return None
    
    Xmax = histo.GetXaxis().GetBinCenter(histo.GetMaximumBin())

    gausTF1 = ROOT.TF1()
    Pvalue = 0.
    RangeLow = histo.GetBinLowEdge(2)
    RangeUp = histo.GetBinLowEdge(histo.GetNbinsX())

    PvalueBest = 0.    
    rms_step_minus = 2.2
    RangeLowBest = meanForRange - rms_step_minus*rmsForRange
    RangeUpBest = meanForRange + rms_step_minus*rmsForRange
    
    range_max_dist = 0.7
    sigma_step = 0.1
    StepMinusBest, StepPlusBest, ChiSquareBest, ndfBest = (None for _ in range(4))

    stop = False
    while rms_step_minus>range_max_dist and not stop:
        RangeLow = meanForRange - rms_step_minus*rmsForRange
        rms_step_plus = rms_step_minus

        while rms_step_plus>range_max_dist and not stop:
            RangeUp = meanForRange + rms_step_plus*rmsForRange

            # if there is not enough data in the initial region (first iteration), the fit will never converge
            if PvalueBest==0 and histo.Integral(histo.FindBin(RangeLow), histo.FindBin(RangeUp)) < nDataMin / 2:
                debug(f'[findBestGaussianCoreFit] The fit needs at least {nDataMin / 2} data elements in the fit region. Skipping.')
                debug(f'You likely provided wrong initial estimates (the histogram has {histo.Integral(1, histo.GetNbinsX())} data elements). Skipping.')
                return None
            if histo.FindBin(RangeUp) - histo.FindBin(RangeLow) < 2:
                debug(f'[findBestGaussianCoreFit] The gaussian fit needs at least two bins to run.')
                if PvalueBest==0: # first iteration
                    return None
                else:
                    stop = True
                    continue

            histo.Fit("gaus", "0Q" if quiet else "0", "0", RangeLow, RangeUp)
            gausTF1 = histo.GetListOfFunctions().FindObject("gaus")
            ChiSquare = gausTF1.GetChisquare()
            ndf       = gausTF1.GetNDF()
            Pvalue = ROOT.TMath.Prob(ChiSquare, ndf)

            if Pvalue > PvalueBest:
                PvalueBest = Pvalue
                RangeLowBest = RangeLow
                RangeUpBest = RangeUp
                ndfBest = ndf
                ChiSquareBest = ChiSquare
                StepMinusBest = rms_step_minus
                StepPlusBest = rms_step_plus
                meanForRange = gausTF1.GetParameter(1)

            if not quiet:
                debug(f"[findBestGaussianCoreFit] \nFitting range used: [{meanForRange} - {rms_step_minus} sigma, {meanForRange} + {rms_step_plus} sigma ] ")
                debug(f"ChiSquare = {ChiSquare}, NDF = {ndf}, Prob = {Pvalue},  Best Prob so far = {PvalueBest}")
                debug(f"Sigma limit = {range_max_dist}")

            rms_step_plus -= sigma_step
            
        rms_step_minus -= sigma_step

    if quiet:
        histo.Fit("gaus", "0Q", "0", RangeLowBest, RangeUpBest)
    else:
        histo.Fit("gaus","0","0", RangeLowBest, RangeUpBest)
        debug("[findBestGaussianCoreFit] Fit found!")
        debug(f"Final fitting range used: [{meanForRange} - {StepMinusBest} rms(WHF), {meanForRange} + {StepPlusBest} rms(WHF) ]")
        debug(f"ChiSquare = {ChiSquareBest}, NDF = {ndfBest}, Prob = {PvalueBest}\n\n")
        
    return histo.GetListOfFunctions().FindObject("gaus")

def getParentDir(adir):
    pardir = os.path.dirname(adir)
    if adir[-1] == '/':
        pardir = os.path.dirname(pardir)
    return pardir
