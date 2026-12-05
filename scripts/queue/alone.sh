#!/bin/sh
# Run a command with the queue's training paused (scripts/queue/pause.ps1), resuming it however the
# command ends.   sh scripts/queue/alone.sh <command...>
# PAUSE="pattern,pattern" pauses other jobs too (literal parts of their command lines).
cd "$(dirname "$0")/../.."
P="${PAUSE:-grounding.models.train}"
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/queue/pause.ps1 -Pattern "$P" -Action suspend
trap 'powershell -NoProfile -ExecutionPolicy Bypass -File scripts/queue/pause.ps1 -Pattern "$P" -Action resume' EXIT INT TERM
"$@"
