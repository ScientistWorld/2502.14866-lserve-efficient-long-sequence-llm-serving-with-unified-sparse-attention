#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0 GB
# Estimated disk usage after extraction: less than 20 MB
#
# This script is for future portability. Write every fetch to workspace-local
# paths such as data/downloads/ or checkpoints/ so a future user with just
# this repository can run the script and get everything they need.

set -e

cd /home/user

mkdir -p data/fixtures data/downloads
echo "No external downloads are required for this scaled reproduction."
