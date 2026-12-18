#!/usr/bin/env bash

# Install camp2ascii first: pip install camp2ascii
# Run this example from the repository root: bash examples/example.sh

set -e

# Work from the directory containing this script, wherever it was started.
cd "$(dirname "$0")"

# Convert a sample binary file to TOA5 in the converted/cli directory.
# -odir specifies where output files go; the directory is created if needed.
camp2ascii data/slow/64293_SlowRaw5.dat -odir converted/cli -output-format toa5 -pbar

# For more options, run: camp2ascii --help
