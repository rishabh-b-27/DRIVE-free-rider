#!/usr/bin/env bash
# Fetch the authors' code at the exact version used here (it has no licence, so it is not copied into this repo).
set -e
cd "$(dirname "$0")"
[ -d DRIVE ] || git clone https://github.com/philippaltmann/DRIVE DRIVE
git -C DRIVE checkout -q 06aefeaa293b964cc7a64a3d39ec24e37107fcbd
pip install -r requirements.txt
