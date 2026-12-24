# Checks the track boundary of the candidate whose trackster is in a second product: valid when the product is in the
# event, invalid when it is not.
import sys
import ROOT

def boundaryZ(fileName):
    rootFile = ROOT.TFile.Open(fileName)
    values = []
    for event in rootFile.Get("Events"):
        values.append((list(event.TICLCandidatesExtra_tracksterIndex), list(event.TICLCandidatesExtra_track_boundaryZ)))
    return values

ok = True
for fileName, valid in (("nano_WRITE.root", True), ("nano_READ.root", False)):
    for keys, z in boundaryZ(fileName):
        print(fileName, "tracksterIndex", keys, "track_boundaryZ", z)
        ok &= keys == [1, 0] and z[0] == -999. and (z[1] > 300. if valid else z[1] == -999.)
sys.exit(0 if ok else 1)
