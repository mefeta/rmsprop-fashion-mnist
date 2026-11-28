#!/usr/bin/env bash
# Sourced by the other scripts. Defines the project root and the virtual-env
# Python, and keeps tool caches inside the project (DECISIONS.md D-019).
# BASH_SOURCE works in bash; zsh sets $0 to the sourced file instead.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
export PROJECT_ROOT
export PIP_CACHE_DIR="$PROJECT_ROOT/.cache/pip"
export MPLCONFIGDIR="$PROJECT_ROOT/.cache/matplotlib"
export TORCH_HOME="$PROJECT_ROOT/.cache/torch"
PY="$PROJECT_ROOT/.venv/bin/python"
