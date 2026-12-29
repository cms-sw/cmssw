#!/usr/bin/env python3
"""
L1 Track CI Comparison Unit Test

Compares the PR's tracking performance against two references, metric by metric:
  1. The IB (current code): catches a degradation introduced by this single PR.
  2. The long-term baseline (table at the bottom of this file): catches slow drift
     that builds up over many PRs, each within the IB allowance.
Passes only if no metric is worse than its allowed limit in either check.

COMMAND-LINE ARGS:
  -i <IB results dir>   output dir of an L1TKRunTest.sh run on the IB (needed for the full check only)
  -p <PR results dir>   output dir of an L1TKRunTest.sh run on the PR
  Each dir is expected to look like (only results.out is read; anything
  else under <ALGO>/ is ignored):
      <dir>/HYBRID/results.out
      <dir>/HYBRID_NEWKF/results.out
      <dir>/HYBRID_DISPLACED/results.out
      <dir>/HYBRID_SIM_DISPLACED/results.out

NOTE: results.out is written by the plotting macro
  L1Trigger/TrackFindingTracklet/test/L1TrackNtuplePlot.C (run via makeHists.csh).
  Its line wording dictates the METRICS text below -- if the macro's output
  changes, update METRICS to match (a missing line is reported as a FAILURE).

Event counts: the PR's event count decides the check.
  Exactly LIGHT_EVENTS: light check against the fixed LIGHT_REFERENCE (the same first
    events of the same files), allowing LIGHT_BUFFER_FACTOR x BUFFER; no IB needed,
    and metrics in LIGHT_SKIP are not checked.
  Fewer than BASELINE_EVENTS otherwise: failure.
  Otherwise: full check. The IB reference needs at least BASELINE_EVENTS, and the PR
    at least as many events as the IB.
"""

import argparse
import os
import re
import sys

N_CHECKS = 0  # number of metric checks performed, for the summary line


def report(ok, message):
    """Count every check; print only failed ones, to keep the log short on success."""
    global N_CHECKS
    N_CHECKS += 1
    if not ok:
        print(f"FAILURE -- {message}")


ALGOS = ["HYBRID", "HYBRID_NEWKF", "HYBRID_DISPLACED", "HYBRID_SIM_DISPLACED"]

# A single PR may use at most this fraction of the long-term BUFFER when compared
# with the IB; the full BUFFER is allowed against the long-term baseline.
IB_BUFFER_FRACTION = 0.5

# =============================================================================
# METRICS -- one entry per checked value: (name, text identifying its line in results.out, mode)
#   "min" = higher is better (fails if PR drops below the limit)
#   "max" = lower is better  (fails if PR rises above the limit)
# The text is the start of the line, matched ignoring capitalisation; the first
# matching line is used. The name is also the key used in the BASELINE_REFERENCE
# and BUFFER tables.
# =============================================================================
METRICS = [
    # Inclusive quantities only: each uses the macro's base selection (pt > 2.00,
    # |eta| < 2.50; the fake and duplicate rates have no pt or eta cuts). The search
    # text stops before the cut value, and get_value takes the first matching line,
    # which in results.out is always the base-selection one.
    ("combined effi",       "combined efficiency for |eta| <",  "min"),
    ("tracks/event",        "tracks/event (pt >",               "max"),
    ("fake tracks %",       "Percentage fake tracks",           "max"),
    ("duplicate tracks %",  "Percentage duplicate tracks",      "max"),
    ("z0 res |eta|=0.05",   "at |eta| = 0.05",                  "max"),
    ("z0 res |eta|=1.95",   "at |eta| = 1.95",                  "max"),
]


# =============================================================================
# HELPERS
# =============================================================================

class MissingValue(Exception):
    """A metric's line was not found in results.out, or held no number."""


# First number after the first "=", which covers every line format:
#   "... = 95.49 +- 1.80"   "... = 2.52%"   "... = 0.10cm at |eta| = 0.05"
NUMBER_AFTER_EQUALS = re.compile(r"^[^=]*=\s*([0-9]+(?:\.[0-9]+)?)")


def get_value(lines, text, path):
    """Return the value on the first line containing `text` (ignoring capitalisation),
    as a string (kept for printing exactly as written in results.out).
    Raises MissingValue if absent."""
    for line in lines:
        if text.lower() in line.lower():
            match = NUMBER_AFTER_EQUALS.match(line)
            if match:
                return match.group(1)
            break
    raise MissingValue(f"'{text}' not found or not numeric in {path}")


def limit_for(reference, mode, buffer):
    """Allowed limit: the reference moved by the buffer in the 'worse' direction."""
    return round(reference - buffer, 4) if mode == "min" else round(reference + buffer, 4)


def is_worse(value, limit, mode):
    """True if value is on the wrong side of limit for this metric's direction."""
    return value < limit if mode == "min" else value > limit


def read_lines(path):
    with open(path) as f:
        return f.read().splitlines()


def check_tables():
    """Make sure BASELINE_REFERENCE, BUFFER and LIGHT_REFERENCE have a value for every
    algorithm and every metric they need, and no unknown (e.g. misspelled) metric names.
    Returns a list of problems."""
    problems = []
    all_names = [name for name, _, _ in METRICS]
    light_names = [name for name in all_names if name not in LIGHT_SKIP]
    for table_name, tables, names in (("BASELINE_REFERENCE", BASELINE_REFERENCE, all_names),
                                      ("BUFFER", BUFFER, all_names),
                                      ("LIGHT_REFERENCE", LIGHT_REFERENCE, light_names)):
        for algo in ALGOS:
            if algo not in tables:
                problems.append(f"{table_name}: nothing defined for {algo}")
                continue
            table = tables[algo]
            for name in names:
                if table.get(name) is None:
                    problems.append(f"{table_name}: [{algo}] missing value for '{name}'")
            for name in table:
                if name not in names:
                    problems.append(f"{table_name}: [{algo}] unknown metric '{name}' (not in METRICS -- typo?)")
    return problems


def check_algo(algo, ib_dir, pr_dir):
    """Compare every metric for one algorithm. The PR's event count decides the check:
      exactly LIGHT_EVENTS     -> light check against LIGHT_REFERENCE (no IB needed)
      fewer than BASELINE_EVENTS -> failure
      otherwise                -> full check against the IB and the long-term baseline
    Returns True if all checks passed."""
    pr_file = os.path.join(pr_dir, algo, "results.out")
    if not os.path.isfile(pr_file):
        print(f"FAILURE -- {pr_file} not found")
        return False
    pr_lines = read_lines(pr_file)

    try:
        pr_events = int(float(get_value(pr_lines, "Number of events =", pr_file)))
        passed = True

        # Light check: the same first LIGHT_EVENTS events as LIGHT_REFERENCE
        if pr_events == LIGHT_EVENTS:
            print(f"[{algo}] light check: {LIGHT_EVENTS} events vs the fixed LIGHT_REFERENCE, "
                  f"allowing {LIGHT_BUFFER_FACTOR} x BUFFER; z0 not checked")
            for name, text, mode in METRICS:
                if name in LIGHT_SKIP:
                    continue
                pr = get_value(pr_lines, text, pr_file)
                ref = LIGHT_REFERENCE[algo][name]
                limit = limit_for(ref, mode, LIGHT_BUFFER_FACTOR * BUFFER[algo][name])
                worse = is_worse(float(pr), limit, mode)
                passed &= not worse
                report(not worse, f"[{algo}] (light) {name}: PR = {pr}, light ref = {ref} ({mode} allowed: {limit:.4f})")
            return passed

        if pr_events < BASELINE_EVENTS:
            print(f"FAILURE -- [{algo}] PR has {pr_events} events: need exactly {LIGHT_EVENTS} (light check) "
                  f"or at least {BASELINE_EVENTS} (full check)")
            return False

        # Full check: needs the IB reference
        if ib_dir is None:
            print(f"FAILURE -- [{algo}] PR has {pr_events} events: the full check needs an IB results dir (-i)")
            return False
        ib_file = os.path.join(ib_dir, algo, "results.out")
        if not os.path.isfile(ib_file):
            print(f"FAILURE -- {ib_file} not found")
            return False
        ib_lines = read_lines(ib_file)

        # Event counts: the IB needs at least BASELINE_EVENTS, and the PR at least as
        # many as the IB -- so the PR always has >= the events of both references.
        ib_events = int(float(get_value(ib_lines, "Number of events =", ib_file)))
        if ib_events < BASELINE_EVENTS:
            print(f"FAILURE -- [{algo}] IB reference has {ib_events} events, fewer than the long-term baseline's {BASELINE_EVENTS}")
            return False
        if pr_events < ib_events:
            print(f"FAILURE -- [{algo}] PR has {pr_events} events, fewer than the IB's {ib_events}")
            return False

        baseline = BASELINE_REFERENCE[algo]   # completeness already checked by check_tables()
        buffers = BUFFER[algo]
        for name, text, mode in METRICS:
            ib = get_value(ib_lines, text, ib_file)
            pr = get_value(pr_lines, text, pr_file)
            buffer = buffers[name]

            # 1. Short-term: PR vs IB -- a single PR may use only part of the allowance
            limit = limit_for(float(ib), mode, IB_BUFFER_FRACTION * buffer)
            worse = is_worse(float(pr), limit, mode)
            passed &= not worse
            report(not worse, f"[{algo}] {name}: PR = {pr}, IB = {ib} ({mode} allowed: {limit:.4f})")

            # 2. Long-term: PR vs long-term baseline -- the full allowance
            ref = baseline[name]
            limit = limit_for(ref, mode, buffer)
            worse = is_worse(float(pr), limit, mode)
            passed &= not worse
            report(not worse, f"[{algo}] (baseline) {name}: PR = {pr}, baseline ref = {ref} ({mode} allowed: {limit:.4f})")
        return passed

    except MissingValue as err:
        print(f"FAILURE -- [{algo}] {err}")
        return False

# =============================================================================
# MAIN
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Compare PR tracking performance against the IB and the long-term baseline.")
    parser.add_argument("-i", dest="ib_dir", help="IB results dir (reference: current code); needed for the full check only")
    parser.add_argument("-p", dest="pr_dir", required=True, help="PR results dir (under test)")
    args = parser.parse_args()

    # Check that the results directories exist: the PR run (-p), and the IB run (-i) if given
    dirs = [("PR", "-p", args.pr_dir)] + ([("IB", "-i", args.ib_dir)] if args.ib_dir else [])
    for label, flag, path in dirs:
        if not os.path.isdir(path):
            print(f"ERROR: {label} results directory ({flag}) not found: '{path}'")
            parser.print_usage()
            sys.exit(1)

    # Every algorithm must have complete tables for this mode -- nothing is ever skipped
    problems = check_tables()
    if problems:
        for problem in problems:
            print(f"ERROR: {problem}")
        print("=== OVERALL RESULT: FAILURE -- fix the tables at the bottom of this file ===")
        sys.exit(1)

    all_passed = True
    for algo in ALGOS:
        all_passed &= check_algo(algo, args.ib_dir, args.pr_dir)

    if not all_passed:
        print(f"=== OVERALL RESULT: FAILURE ({N_CHECKS} checks) -- see FAILURE lines above ===")
        sys.exit(1)
    print(f"=== OVERALL RESULT: SUCCESS ({N_CHECKS} checks) ===")


# =============================================================================
# LONG-TERM BASELINE -- long-term reference values, one dictionary per algorithm,
# keyed by the metric names in METRICS. Every algorithm in ALGOS must list every
# metric in METRICS, spelled exactly the same, with a value -- the test fails otherwise.
# Last updated: December 2026.
# Produced by: L1TKRunTest, 750 events per algorithm, L1TK code (L1TK-dev-20_1_0_pre1 at #394).
#              Displaced algorithms use the macro's useDisplacedTrkCuts switch.
# Samples:     RelValTTbar_14TeV / RelValDisplacedSUSY_14TeV,
#              CMSSW_20_0_0_patch1-PU_150X_mcRun4_realistic_v1_STD_D121_RegeneratedGS_PU_20260904_125332_RV11-v1
# =============================================================================
BASELINE_EVENTS = 750   # events per algorithm used to produce BASELINE_REFERENCE (update with it).
                        # Also the minimum event count for the IB, and therefore the PR.

BASELINE_REFERENCE = {
    "HYBRID": {                 # ttbar+PU200
        "combined effi":         94.72,
        "tracks/event":          173.28,
        "fake tracks %":         3.26,
        "duplicate tracks %":    5.73,
        "z0 res |eta|=0.05":     0.10,
        "z0 res |eta|=1.95":     0.41,
    },
    "HYBRID_NEWKF": {           # ttbar+PU200
        "combined effi":         95.22,
        "tracks/event":          184.42,
        "fake tracks %":         6.30,
        "duplicate tracks %":    6.61,
        "z0 res |eta|=0.05":     0.11,
        "z0 res |eta|=1.95":     0.37,
    },
    "HYBRID_DISPLACED": {       # displacedSUSY+PU200, displaced cuts
        "combined effi":         83.73,
        "tracks/event":          308.13,
        "fake tracks %":         40.98,
        "duplicate tracks %":    5.20,
        "z0 res |eta|=0.05":     0.11,
        "z0 res |eta|=1.95":     0.43,
    },
    "HYBRID_SIM_DISPLACED": {   # displacedSUSY+PU200, displaced cuts
        "combined effi":         84.38,
        "tracks/event":          452.15,
        "fake tracks %":         56.47,
        "duplicate tracks %":    5.24,
        "z0 res |eta|=0.05":     0.13,
        "z0 res |eta|=1.95":     0.45,
    },
}

# =============================================================================
# BUFFER -- allowed change per metric, in the metric's own units (absolute, not %).
# A PR fails a check if it is worse than the reference by more than the allowance:
#   "min" metrics: PR < ref - allowance       "max" metrics: PR > ref + allowance
# Allowance: the full BUFFER against the long-term baseline, and
#            IB_BUFFER_FRACTION x BUFFER against the IB.
# Deliberately lenient, so they need changing rarely: the references can only be updated
# a few times per year (once in central CMSSW, via a PR there). Each value is at least 4x the
# L1TK git CI margin (threshold - historic), with extra room where recent PRs changed a metric
# by more. They can be tightened once there is experience with the tests.
# The IB, PR and baseline runs use the same fixed events, so with unchanged code every
# metric is identical. Recompute together with BASELINE_REFERENCE.
# =============================================================================
BUFFER = {
    "HYBRID": {                 # ttbar+PU200
        "combined effi":         0.80,
        "tracks/event":          36.00,
        "fake tracks %":         1.08,
        "duplicate tracks %":    1.08,
        "z0 res |eta|=0.05":     0.06,
        "z0 res |eta|=1.95":     0.12,
    },
    "HYBRID_NEWKF": {           # ttbar+PU200
        "combined effi":         2.00,
        "tracks/event":          32.00,
        "fake tracks %":         2.80,
        "duplicate tracks %":    1.36,
        "z0 res |eta|=0.05":     0.06,
        "z0 res |eta|=1.95":     0.12,
    },
    "HYBRID_DISPLACED": {       # displacedSUSY+PU200, displaced cuts
        "combined effi":         1.29,
        "tracks/event":          104.00,
        "fake tracks %":         23.20,
        "duplicate tracks %":    2.50,
        "z0 res |eta|=0.05":     0.08,
        "z0 res |eta|=1.95":     0.16,
    },
    "HYBRID_SIM_DISPLACED": {   # displacedSUSY+PU200, displaced cuts
        "combined effi":         1.60,
        "tracks/event":          84.00,
        "fake tracks %":         19.60,
        "duplicate tracks %":    4.30,
        "z0 res |eta|=0.05":     0.08,
        "z0 res |eta|=1.95":     0.16,
    },
}

# =============================================================================
# LIGHT CHECK -- used when the PR has exactly LIGHT_EVENTS events (the default PR run).
# LIGHT_REFERENCE: produced by L1TKRunTest with LIGHT_EVENTS events per algorithm,
# same samples as the long-term baseline (its first events); L1TK code at #394, December 2026.
# Refresh it together with BASELINE_REFERENCE. Allowed change: LIGHT_BUFFER_FACTOR x BUFFER
# (same convention as BUFFER), wide since at this event count a single track moves a metric noticeably.
# =============================================================================
LIGHT_EVENTS = 10
LIGHT_BUFFER_FACTOR = 7.5   # the light check allows this many times the long-term BUFFER
LIGHT_SKIP = {"z0 res |eta|=0.05", "z0 res |eta|=1.95"}   # too few entries at this event count

LIGHT_REFERENCE = {
    "HYBRID": {                 # ttbar+PU200
        "combined effi":         93.45,
        "tracks/event":          163.20,
        "fake tracks %":         3.03,
        "duplicate tracks %":    5.71,
    },
    "HYBRID_NEWKF": {           # ttbar+PU200
        "combined effi":         93.89,
        "tracks/event":          170.80,
        "fake tracks %":         6.15,
        "duplicate tracks %":    5.30,
    },
    "HYBRID_DISPLACED": {       # displacedSUSY+PU200, displaced cuts
        "combined effi":         80.00,
        "tracks/event":          264.10,
        "fake tracks %":         31.17,
        "duplicate tracks %":    5.16,
    },
    "HYBRID_SIM_DISPLACED": {   # displacedSUSY+PU200, displaced cuts
        "combined effi":         85.14,
        "tracks/event":          369.40,
        "fake tracks %":         47.16,
        "duplicate tracks %":    5.49,
    },
}

# Run. Kept at the very end so everything above, including the tables,
# is defined before main() starts.
if __name__ == "__main__":
    main()