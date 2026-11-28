#!/usr/bin/env bash
# Waits for part A (already running in tmux saatvik-overnight) to finish, then runs part B.
#   tmux new -d -s saatvik-overnight-b /data/szp6118/Multitudes/scripts/overnight.sh
cd "$(dirname "$0")/.."
until grep -q "part A done" out/overnight_a.log 2>/dev/null; do sleep 60; done
mkdir -p out/labels
exec scripts/overnight_b.sh
