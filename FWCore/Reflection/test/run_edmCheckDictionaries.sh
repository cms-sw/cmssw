#!/bin/bash

function die { echo Failure $1: status $2 ; exit $2 ; }

W='edm::Wrapper<edmtest::reflection::IntObject>'
WN='edm::Wrapper<edmtest::reflection::IntObjectWithoutDictionary>'
NS='edmtest::reflection'
WTI='edm::Wrapper<edmtest::reflection::TemplatedObject<int>>'
WTD='edm::Wrapper<edmtest::reflection::TemplatedObject<double>>'
WM='edm::Wrapper<edmtest::reflection::ObjectWithMemberWithoutDictionary>'

# Usage: runCheck <expect-success|expect-failure> <grep-pattern> <args...>
function runCheck {
    local EXPECT="$1"
    local PATTERN="$2"
    shift 2
    edmCheckDictionaries "$@" > log.txt 2>&1
    local RET=$?
    local FAILED=0
    if [ "$EXPECT" == "success" ] && [ "$RET" != "0" ]; then
        echo "edmCheckDictionaries $* was expected to succeed, but exited with status $RET"
        FAILED=1
    elif [ "$EXPECT" == "failure" ] && [ "$RET" == "0" ]; then
        echo "edmCheckDictionaries $* was expected to fail, but exited with status 0"
        FAILED=1
    elif [ -n "$PATTERN" ] && ! grep -qF -- "$PATTERN" log.txt; then
        echo "edmCheckDictionaries $* output did not contain '$PATTERN'"
        FAILED=1
    fi
    if [ "$FAILED" != "0" ]; then
        echo "Log is below"
        cat log.txt
        exit 1
    fi
}

function runSuccess { runCheck success "$@" ; }
function runFailure { runCheck failure "$@" ; }

USAGE="Usage: edmCheckDictionaries"

# Help and usage
runSuccess "$USAGE" -h
runSuccess "$USAGE" --help
runSuccess "$USAGE"
runFailure "$USAGE" --bogus

# Class lookup
runSuccess "Found TClass for $W" "$W"
runSuccess "Found TClass for $NS::IntObject" "$W" "$NS::IntObject"
runFailure "No TClass for $NS::DoesNotExist" "$NS::DoesNotExist"
runFailure "No TClass for $NS::DoesNotExist" "$W" "$NS::DoesNotExist"

# Wrapper whose contained type has no dictionary
runFailure "no dictionary for class $NS::IntObjectWithoutDictionary" "$WN"

# Class with a dictionary, whose data member's class has no dictionary
MISSING="no dictionary for class $NS::IntObjectWithoutDictionary"
runFailure "$MISSING" "$NS::ObjectWithMemberWithoutDictionary"
runFailure "$MISSING" "$WM"
runFailure "$MISSING" --recurse-template-args "$WM"
runFailure "$MISSING" --io-roundtrip "$NS::ObjectWithMemberWithoutDictionary"

# Class template instantiation without a dictionary, whose template is
# known via another instantiation with a dictionary (the first class
# loads the library, the second one triggers auto-parsing)
runSuccess "Found TClass for $NS::TemplatedObject<int>" "$NS::TemplatedObject<int>"
runFailure "Classes were auto-parsed" "$NS::TemplatedObject<int>" "$NS::TemplatedObject<double>"
runFailure "  $NS::TemplatedObject<double>" "$NS::TemplatedObject<int>" "$NS::TemplatedObject<double>"

# Same, but starting from edm::Wrapper. Asking only for the wrapper of the
# instantiation without a dictionary does not auto-parse anything (ROOT
# reports no TClass), the wrapper of an instantiation with a dictionary
# needs to be asked first.
runFailure "No TClass for $WTD" "$WTD"
runSuccess "Found TClass for edm::Wrapper<$NS::TemplatedObject<int> >" "$WTI"
runFailure "Classes were auto-parsed" "$WTI" "$WTD"
runFailure "  edm::Wrapper" "$WTI" "$WTD"
runFailure "  $NS::TemplatedObject<double>" "$WTI" "$WTD"

# Options
runSuccess "Recursing to template argument '$NS::IntObject'" --recurse-template-args "$W"
runFailure "$NS::IntObjectWithoutDictionary" --recurse-template-args "$WN"
runSuccess "Found TClass for $W" --no-autoparsing "$W"
runSuccess "Found TClass for $W" --io-roundtrip "$W"
runFailure "$NS::IntObjectWithoutDictionary" --io-roundtrip "$WN"
runSuccess "Found TClass for $W" --root-debug 1 "$W"
runFailure "$USAGE" --root-debug
runFailure "$USAGE" --root-debug abc "$W"

exit 0
