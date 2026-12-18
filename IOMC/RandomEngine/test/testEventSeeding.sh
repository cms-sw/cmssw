#!/bin/bash

function die { echo Failure $1: status $2 ; exit $2 ; }

# Runs testEventSeeded_cfg.py and keeps the sorted EVENTRANDOM and LUMIRANDOM lines.
function eventSeeded {
  name=$1
  shift
  cmsRun ${SCRAM_TEST_PATH}/testEventSeeded_cfg.py "$@" > ${name}.log || die "cmsRun testEventSeeded_cfg.py $*" $?
  grep -E "^(EVENT|LUMI)RANDOM" ${name}.log | sort > ${name}.sorted
}
# The random numbers of the EVENTRANDOM lines of module $2, without run, lumi, event and module label.
function eventNumbers { awk -v m="$2" '$1 == "EVENTRANDOM" && (m == "" || $5 == m) { s = ""; for (i = 6; i <= NF; ++i) s = s " " $i; print s }' $1 | sort; }

# Each module writes one line per event and one per lumi. The job has 12 events in 4 lumis,
# so 4 modules give 4 x (12 + 4) = 64 lines, and 5 modules 80 lines.
eventSeeded eventSeeded1 --streams 1
eventSeeded eventSeeded4 --streams 4
diff eventSeeded1.sorted eventSeeded4.sorted || die "comparing the numbers with 1 and 4 streams" $?
[ $(wc -l < eventSeeded1.sorted) -eq 64 ] || die "counting the lines of eventSeeded1.sorted" 1
diff ${SCRAM_TEST_PATH}/unit_test_outputs/testEventSeeded.txt eventSeeded1.sorted || die "comparing eventSeeded1.sorted with the reference" $?

# Every event and engine gets other numbers. Two modules with the same engine and seeds get the same numbers.
eventSeeded eventSeededAdded --streams 2 --addedModule
[ $(wc -l < eventSeededAdded.sorted) -eq 80 ] || die "counting the lines of eventSeededAdded.sorted" 1
[ $(eventNumbers eventSeeded1.sorted | uniq | wc -l) -eq 48 ] || die "finding repeated numbers in eventSeeded1.sorted" 1
diff <(eventNumbers eventSeededAdded.sorted mixMax) <(eventNumbers eventSeededAdded.sorted added) || die "comparing two modules with the same seeds" $?

# Every lumi gets the same numbers: one line for each of the 4 modules after removing run and lumi.
[ $(awk '$1 == "LUMIRANDOM" { $2 = ""; $3 = ""; print }' eventSeeded1.sorted | sort -u | wc -l) -eq 4 ] || die "comparing the numbers of the lumis" 1

# Another run, another initialSeed or another eventSeedOffset gives other event numbers.
# The offset 1000 is any value that is not 0.
eventSeeded eventSeededRun2 --streams 1 --firstRun 2
[ $(comm -12 <(eventNumbers eventSeededRun2.sorted) <(eventNumbers eventSeeded1.sorted) | wc -l) -eq 0 ] || die "comparing jobs with different runs" 1
eventSeeded eventSeededOffset --streams 1 --seedOffset 1000
[ $(comm -12 <(eventNumbers eventSeededOffset.sorted) <(eventNumbers eventSeeded1.sorted) | wc -l) -eq 0 ] || die "comparing jobs with different seeds" 1
eventSeeded eventSeededEventOffset --streams 2 --eventSeedOffset 1000
[ $(comm -12 <(eventNumbers eventSeededEventOffset.sorted) <(eventNumbers eventSeeded1.sorted) | wc -l) -eq 0 ] || die "comparing jobs with different eventSeedOffset" 1

# A job on a subset of the luminosity blocks gives the same numbers for those blocks.
# Lumis 2 and 3 have 6 events: 4 x (6 + 2) = 32 lines.
eventSeeded eventSeededSubset --streams 3 --firstLumi 2 --events 6
[ $(wc -l < eventSeededSubset.sorted) -eq 32 ] || die "counting the lines of eventSeededSubset.sorted" 1
[ $(comm -23 eventSeededSubset.sorted eventSeeded1.sorted | wc -l) -eq 0 ] || die "comparing the subset with the full job" 1

# A replay from the stored engine states reproduces the numbers, also with other seeds and stream count.
eventSeeded eventSeededSave --streams 3 --output eventSeededStates.root
eventSeeded eventSeededReplay --streams 2 --seedOffset 1000 --input eventSeededStates.root
diff eventSeededSave.sorted eventSeededReplay.sorted || die "comparing the job and its replay" $?

# In a replay, a module with no stored state gets the numbers of the event mode.
eventSeeded eventSeededReplayAdded1 --streams 1 --addedModule --input eventSeededStates.root
eventSeeded eventSeededReplayAdded4 --streams 4 --addedModule --input eventSeededStates.root
diff eventSeededAdded.sorted eventSeededReplayAdded1.sorted || die "comparing the replay with an added module and 1 stream" $?
diff eventSeededAdded.sorted eventSeededReplayAdded4.sorted || die "comparing the replay with an added module and 4 streams" $?
