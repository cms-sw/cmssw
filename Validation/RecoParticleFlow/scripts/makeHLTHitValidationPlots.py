#!/usr/bin/env python3

import os
import argparse
import numpy as np
import utils
import matplotlib.pyplot as plt
plt.style.use('tableau-colorblind10')

import ROOT
import mplhep as hep
hep.style.use("CMS")

from makeHLTPFValidationPlots import plot2D
from utils import debug

if __name__ == '__main__':

    class DependencyAction(argparse.Action):
        def __call__(self, parser, namespace, values, option_string=None):
            if option_string == "--compare_files_labels" and not namespace.compare_files:
                parser.error("`--compare_files_labels` requires `--compare_files` to be set")
            if option_string == "--compare_files_labels" and not namespace.met:
                parser.error("`--compare_files_labels` requires `--met` to be set")
            if len(namespace.met) > 1:
                parser.error("When comparing files only one MET collection can be used.")
            if len(values) != len(namespace.compare_files):
                parser.error("`--compare_files_labels` must have the same size as `--compare_files`")
            setattr(namespace, self.dest, values)
        
    class HelpFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
        pass

    description = """\
Make the ECAL hit or digi validation plots (2D maps, PNG and PDF) from a harvested DQM file.

Input: a DQMIO harvested ROOT file, i.e. the output of the HARVESTING step, for instance
  cmsDriver.py step3 -s HARVESTING:@hltValidation --filetype DQM --scenario pp --mc <conditions/geometry/era> \\
      --filein file:step2_inDQM.root --fileout file:step3.root -n -1 --python_filename step3_cfg.py
  followed by `cmsRun step3_cfg.py`.

The histograms are read from the DQM folder HLT/ParticleFlow/Hits (simulated, uncalibrated, reconstructed and
PF rechits versus energy, eta and phi) or HLT/ParticleFlow/Digis (EB/EE digis, with --digis); empty histograms
are skipped. All plots are written directly into --odir."""

    epilog = r"""examples (paths are placeholders):

  # rechit plots
  python3 makeHLTHitValidationPlots.py -f DQM_SingleElectron_harvested.root -o OUT/Hits -l 'Single e$^{-}$'

  # digi plots
  python3 makeHLTHitValidationPlots.py -f DQM_SingleElectron_harvested.root -o OUT/Digis -l 'Single e$^{-}$' --digis
"""
    parser = argparse.ArgumentParser(description=description, epilog=epilog, formatter_class=HelpFormatter)

    g_in = parser.add_argument_group('inputs')
    mutual_excl2 = g_in.add_mutually_exclusive_group(required=True)
    mutual_excl2.add_argument('-f', '--file', help='Path to the harvested DQM ROOT file.')
    mutual_excl2.add_argument('-x', '--compare_files', nargs='+', metavar='FILE',
                              help='Not supported by this script (accepted for compatibility with makeHLTPFValidationPlots.py); use -f.')
    g_in.add_argument('-y', '--compare_files_labels', nargs='+', action=DependencyAction, metavar='LABEL',
                      help='Labels of the -x files; not supported by this script.')
    g_in.add_argument('--digis', action='store_true', help='Plot the digis folder instead of the hits folder.')

    g_lab = parser.add_argument_group('output and labels')
    g_lab.add_argument('-o', '--odir', default="HLTPFValidationPlots", help='Output directory (created if missing).')
    g_lab.add_argument('-l', '--sample_label', default="", help='Sample label written at the top right of the plots (LaTeX allowed).')
    g_lab.add_argument('-e', '--era', default="Phase2", choices=['Phase2', 'Run3'], help='Era, sets the plot header.')

    args = parser.parse_args()
    if args.compare_files and len(args.compare_files) < 2:
        parser.error('`--compare_files` needs at least two files')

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
              'merge': 'Merge Rate'}

    dqm_dir = f'DQMData/Run 1/HLT/Run summary/ParticleFlow/' + ('Digis' if args.digis else 'Hits')
    afile = ROOT.TFile.Open(args.file)
    utils.checkRootDir(afile, dqm_dir)

    debug('Start caching Hits histograms...')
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
    debug(' ...done.')

    if args.digis:
        vars2D = {
            'EcalEBDigisADC_Eta': dict(xtitle=r'$\max(ADC Counts)$', ytitle=r'$\eta$', var='# EB Digis'),
            'EcalEBDigisADC_Phi': dict(xtitle=r'$\max(ADC Counts)$', ytitle=r'$\phi$', var='# EB Digis'),
            'EcalEBDigisEta_Phi': dict(xtitle=r'$\eta$', ytitle=r'$\phi$', var='# EB Digis'),
            'EcalEEDigisADC_Eta': dict(xtitle=r'$\max(ADC Counts)$', ytitle=r'$\eta$', var='# EE Digis'),
            'EcalEEDigisADC_Phi': dict(xtitle=r'$\max(ADC Counts)$', ytitle=r'$\phi$', var='# EE Digis'),
            'EcalEEDigisEta_Phi': dict(xtitle=r'$\eta$', ytitle=r'$\phi$', var='# EE Digis'),
        }
    else:
        vars2D = {
            **{f'{det}UncalibRecHitsEn_Eta': dict(ytitle=r'$\eta$', var=f'# Uncalibrated {det} Reconstructed Hits', xtitle='Amplitude [ADC Counts]', logz=True)
               for det in ('EE', 'EB')},
            **{f'{det}UncalibRecHitsEn_Phi': dict(ytitle=r'$\phi$', var=f'# Uncalibrated {det} Reconstructed Hits', xtitle='Amplitude [ADC Counts]', logz=True)
               for det in ('EE', 'EB')},
            **{f'{det}UncalibRecHitsEta_Phi': dict(ytitle=r'$\phi$', var=f'# Uncalibrated {det} Reconstructed Hits', xtitle=r'$\eta$', logz=True)
           for det in ('EE', 'EB')},
            **{f'{det}UncalibRecHitsEta_Phi': dict(ytitle=r'$\phi$', var=f'# Uncalibrated {det} Reconstructed Hits', xtitle=r'$\eta$', logz=True)
           for det in ('EE', 'EB')},
            **{f'{det}RecHitsEn_Eta': dict(ytitle=r'$\eta$', var=f'# Reconstructed {det} Hits', xtitle='Energy [GeV]', logz=True)
           for det in ('EE', 'EB')},
            **{f'{det}RecHitsEn_Phi': dict(ytitle=r'$\phi$', var=f'# Reconstructed {det} Hits', xtitle='Energy [GeV]', logz=True)
           for det in ('EE', 'EB')},
            **{f'{det}RecHitsEta_Phi': dict(ytitle=r'$\phi$', var=f'# Reconstructed {det} Hits', xtitle=r'$\eta$', logz=True)
           for det in ('EE', 'EB')},
            **{f'{det}SimHitsEn_Eta': dict(ytitle=r'$\eta$', var=f'# Simulated {det} Hits', xtitle='Energy [GeV]', logz=True)
           for det in ('EE', 'EB')},
            **{f'{det}SimHitsEn_Phi': dict(ytitle=r'$\phi$', var=f'# Simulated {det} Hits', xtitle='Energy [GeV]', logz=True)
           for det in ('EE', 'EB')},
            **{f'{det}SimHitsEta_Phi': dict(ytitle=r'$\phi$', var=f'# Simulated {det} Hits', xtitle=r'$\eta$', logz=True)
           for det in ('EE', 'EB')},
            'PFRecHitsEn_Eta': dict(ytitle=r'$\eta$', var='# PF Reconstructed Hits', xtitle='Energy [GeV]', logz=False),
            'PFRecHitsEn_Phi': dict(ytitle=r'$\phi$', var='# PF Reconstructed Hits', xtitle='Energy [GeV]', logz=False),
            'PFRecHitsEta_Phi': dict(ytitle=r'$\phi$', var='# PF Reconstructed Hits', xtitle=r'$\eta$', logz=False),
        }

    for name, props in vars2D.items():
        root_hist = cached_histos[f"{name}"]
        if root_hist.GetEntries() == 0:
            debug(f'{name} is empty, skipping.')
            continue
        plot2D(root_hist, args.sample_label, args.era, props, outname=os.path.join(args.odir, name))
