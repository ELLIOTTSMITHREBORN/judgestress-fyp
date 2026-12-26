#!/bin/bash
# Opened from Finder, the shell may not have the PATH of a normal terminal.
cd "$(dirname "$0")" || exit 1
export PATH="$PATH:/opt/homebrew/bin:/usr/local/bin"
for python in python3.14 python3.13 python3.12 python3.11 python3.10 python3; do
  if "$python" -c 'import sys; sys.exit(sys.version_info < (3, 10))' >/dev/null 2>&1; then
    "$python" scripts/start.py "$@" && exit 0
    read -r -p "Press Enter to close this window. "
    exit 1
  fi
done
echo "Python 3.10 or later was not found. Install it from https://www.python.org/downloads/ and open this file again."
read -r -p "Press Enter to close this window. "
exit 1
