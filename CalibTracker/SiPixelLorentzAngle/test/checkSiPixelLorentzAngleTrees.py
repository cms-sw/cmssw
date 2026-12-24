#!/usr/bin/env python3
"""Check that the Lorentz angle trees in a file are filled, and that their content is sensible."""
import sys

import ROOT

inputFile = ROOT.TFile.Open(sys.argv[1])
if not inputFile or inputFile.IsZombie():
    sys.exit("cannot open %s" % sys.argv[1])

for name in "SiPixelLorentzAngleTree_", "SiPixelLorentzAngleTreeForward_":
    tree = inputFile.Get("SiPixelLorentzAngle/" + name)
    if not tree:
        sys.exit("%s is missing" % name)
    if tree.GetEntries() == 0:
        sys.exit("%s is empty" % name)
    # the sensor properties must come from the geometry, and the pixels must be on the sensor
    invalid = ("detid == 0 || thickness <= 0 || pitchx <= 0 || pitchy <= 0 || npix < 1 "
               "|| rowpix < 0 || rowpix >= nrows || colpix < 0 || colpix >= ncols")
    nInvalid = tree.GetEntries(invalid)
    if nInvalid:
        sys.exit("%s has %d invalid entries" % (name, nInvalid))
    print("%s: %d entries" % (name, tree.GetEntries()))
