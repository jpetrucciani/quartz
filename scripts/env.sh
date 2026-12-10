#!/usr/bin/env bash
# Portable Quartz environment helper.
# Set QUARTZ_PYTHON in your shell or .env to override the Python interpreter.
QUARTZ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export QUARTZ_PYTHON="${QUARTZ_PYTHON:-$(command -v python3 || echo python3)}"
export PYTHONPATH="${QUARTZ_ROOT}/python/src${PYTHONPATH:+:${PYTHONPATH}}"
if [[ -f "${QUARTZ_ROOT}/.env.local" ]]; then
  # shellcheck disable=SC1091
  source "${QUARTZ_ROOT}/.env.local"
fi
