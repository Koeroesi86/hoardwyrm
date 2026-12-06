#!/usr/bin/env bash
# Lowers the NVIDIA GPU power limit and/or caps its clock while model training runs, and puts the old state back.
# usage: gpu-power.sh on|off|status
# GPU_POWER_LIMIT (whole watts) and GPU_CLOCK_LIMIT (MHz) come from the environment or from `.env` in the repository root; empty means off.
# A laptop GPU often locks the power limit (firmware) but accepts a clock cap. See README.md (Background training).
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
state="${XDG_STATE_HOME:-$HOME/.local/state}/hoardwyrm-gpu-power"
clock_state="${state}-clock"

setting() {
  local name="$1" value="${!1:-}"
  if [ -z "${!name+x}" ] && [ -f "$root/.env" ]; then
    value="$(sed -n "s/^$name=//p" "$root/.env" | tail -n 1 | tr -d "\"' ")"
  fi
  echo "$value"
}
limit="$(setting GPU_POWER_LIMIT)"
clock="$(setting GPU_CLOCK_LIMIT)"

# newer drivers answer [N/A] to the power.limit query and list the limit under "GPU Ceiling Power Limit" of `-q -d POWER`
# awk reads to the end: leaving early would SIGPIPE nvidia-smi and, with pipefail, stop the script
current() {
  local value
  value="$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | head -n 1 | cut -d. -f1)"
  [[ "$value" =~ ^[1-9][0-9]*$ ]] || value="$(nvidia-smi -q -d POWER | awk '/Current Power Limit/ && $NF == "W" && !found { print $(NF-1); found = 1 }' | cut -d. -f1)"
  echo "$value"
}

current_clock() {
  nvidia-smi --query-gpu=clocks.sm --format=csv,noheader,nounits | head -n 1
}

# a laptop GPU often reports [N/A]: that is not a limit that can be saved or restored
readable() {
  [[ "$(current)" =~ ^[1-9][0-9]*$ ]] || { echo "nvidia-smi does not report a power limit ($(current)): this GPU probably does not support \`nvidia-smi -pl\`" >&2; exit 1; }
}

set_limit() {
  # sudo gets the terminal, so it can ask for a password
  sudo nvidia-smi -pl "$1" >/dev/null
}

power_on() {
  [[ "$limit" =~ ^[1-9][0-9]*$ ]] || { echo "GPU_POWER_LIMIT must be a whole number of watts" >&2; exit 1; }
  readable
  # keep the first saved value, so a second `on` does not store the throttled limit as the original
  [ -f "$state" ] || { mkdir -p "$(dirname "$state")"; current > "$state"; }
  set_limit "$limit"
  # nvidia-smi exits 0 with "not supported ... moving on" when the firmware locks the limit
  [ "$(current)" = "$limit" ] || { rm "$state"; echo "the limit is still $(current) W: this GPU does not accept \`nvidia-smi -pl\` (firmware lock), try GPU_CLOCK_LIMIT" >&2; exit 1; }
  echo "GPU power limit $(cat "$state") W -> $limit W"
}

clock_on() {
  [[ "$clock" =~ ^[1-9][0-9]*$ ]] || { echo "GPU_CLOCK_LIMIT must be a whole number of MHz" >&2; exit 1; }
  mkdir -p "$(dirname "$clock_state")"
  sudo nvidia-smi -lgc "0,$clock" >/dev/null
  echo "$clock" > "$clock_state"
  echo "GPU clock capped at $clock MHz (now $(current_clock) MHz)"
}

command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found" >&2; exit 1; }

case "${1:-status}" in
  on)
    [ -n "$limit$clock" ] || { echo "GPU_POWER_LIMIT and GPU_CLOCK_LIMIT are empty, not throttling"; exit 0; }
    [ -z "$limit" ] || power_on
    [ -z "$clock" ] || clock_on
    echo "run \`gpu-power.sh off\` when training is done"
    ;;
  off)
    [ -f "$state" ] || [ -f "$clock_state" ] || { echo "nothing to restore"; exit 0; }
    if [ -f "$state" ]; then
      [[ "$(cat "$state")" =~ ^[1-9][0-9]*$ ]] || { rm "$state"; echo "saved limit was not a number, dropped it" >&2; exit 1; }
      set_limit "$(cat "$state")"
      echo "GPU power limit back to $(cat "$state") W"
      rm "$state"
    fi
    if [ -f "$clock_state" ]; then
      sudo nvidia-smi -rgc >/dev/null
      echo "GPU clock cap removed"
      rm "$clock_state"
    fi
    ;;
  status)
    echo "power limit $(current) W, configured GPU_POWER_LIMIT=${limit:-unset}, original $( [ -f "$state" ] && cat "$state" || echo "not saved")"
    echo "clock $(current_clock) MHz, configured GPU_CLOCK_LIMIT=${clock:-unset}, cap $( [ -f "$clock_state" ] && echo "set by this script ($(cat "$clock_state") MHz)" || echo "not set by this script")"
    ;;
  *)
    echo "usage: gpu-power.sh on|off|status" >&2
    exit 2
    ;;
esac
