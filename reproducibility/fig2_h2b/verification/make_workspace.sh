#!/bin/bash
# Build the WORKSPACE that the a*.py, rescore/ and export/ checks expect, from a
# bfs-paper-figures checkout (PR #8 head 958e372ae9 or later with the same Figure 2 data).
#   FIGREPO=<checkout> WORKSPACE=<new empty folder> bash make_workspace.sh
# Copies only; reads nothing on F:/D:.
set -eu
F=${FIGREPO:?set FIGREPO}; W=${WORKSPACE:?set WORKSPACE}
mkdir -p "$W/data/data" "$W/rescore" "$W/src"
cp -r "$F/data/figure2_reference_options_2026-09-23" "$F/data/figure2_matched" "$W/data/data/"
cp -r "$F/src" "$W/rescore/src"
cp -r "$F/scripts" "$W/rescore/scripts"
cp "$F/figures/provenance/figure_2.json" "$W/src/prov_figure_2.json"
cp "$F/release/manifests/by-figure/figure_2.csv" "$W/src/release_figure_2.csv"
echo "workspace ready: $W (from $(git -C "$F" rev-parse HEAD))"
