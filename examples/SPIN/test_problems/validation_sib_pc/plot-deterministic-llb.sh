#!/bin/bash

set -euo pipefail

python3 "$(dirname "$0")/plot_deterministic_llb.py"
