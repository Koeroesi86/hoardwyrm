#!/usr/bin/env bash
# Runs TRAIN_COMMAND while the laptop is idle and stops it (SIGTERM, so it can checkpoint) when it is in use.
# With GPU_CLOCK_LIMIT_ACTIVE set it also trains while the screen is on, at that lower clock, until another program uses the GPU.
# GPU_CLOCK_LIMIT=0 disables training with the screen off, GPU_CLOCK_LIMIT_ACTIVE=0 (or empty) with the screen on.
# usage: idle-runner.sh            run the watcher in the foreground (what the systemd unit does)
#        idle-runner.sh status     show what the watcher would decide now
# Settings come from the environment or `.env` in the project root; see `.env.example`.
# Trainer contract: exit 0 = training finished (the runner stops for good), any other code = interrupted or failed, try again at the next idle period.
set -uo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

setting() {
  local name="$1" fallback="$2" value="${!1:-}"
  if [ -z "${!name+x}" ] && [ -f "$root/.env" ]; then
    value="$(sed -n "s/^$name=//p" "$root/.env" | tail -n 1 | sed -e 's/^["'\'']//' -e 's/["'\'']$//')"
  fi
  echo "${value:-$fallback}"
}

trainCommand="$(setting TRAIN_COMMAND '')"
idleMode="$(setting IDLE_MODE screen-off)"
idleCommand="$(setting IDLE_COMMAND '')"
idleMinSeconds="$(setting IDLE_MIN_SECONDS 300)"
stopTimeout="$(setting STOP_TIMEOUT 180)"
requireAc="$(setting REQUIRE_AC 1)"
idleClock="$(setting GPU_CLOCK_LIMIT '')"
activeClock="$(setting GPU_CLOCK_LIMIT_ACTIVE '')"
pollSeconds=10
# someone is at the machine: give the GPU up sooner
lowPollSeconds=3
gpuPower="$root/scripts/gpu-power.sh"
drmRoot="${DRM_ROOT:-/sys/class/drm}"
# processes that always hold the GPU for the desktop: not a reason to stay out of the way
ignoredGpuProcesses='kwin_wayland|Xwayland|plasmashell'

log() { echo "$(date '+%F %T') $*"; }

onAcPower() {
  [ "$requireAc" != 1 ] || grep -qx 1 /sys/class/power_supply/A*/online 2>/dev/null
}

# a monitor switched off with its own button still looks lit to the system, so ask it over DDC/CI
# (VCP feature D6: 01 is on, 02 to 05 are standby or off); without ddcutil or an answer it counts as on
monitorOff() {
  command -v ddcutil >/dev/null || return 1
  timeout 10 ddcutil --edid "$(od -An -tx1 -v -N128 "$1/edid" 2>/dev/null | tr -d ' \n')" --brief --syslog never getvcp d6 2>/dev/null \
    | grep -q -E 'x0[2-5]$'
}

displayLit() {
  grep -qx enabled "$1/enabled" 2>/dev/null && grep -qx On "$1/dpms" 2>/dev/null && ! monitorOff "$1"
}

# every display is powered down; with no display state to read, assume someone is there
screenOff() {
  local connector
  compgen -G "$drmRoot/card*-*/dpms" >/dev/null || return 1
  for connector in "$drmRoot"/card*-*; do
    ! displayLit "$connector" || return 1
  done
}

screenIdle() {
  case "$idleMode" in
    screen-off) screenOff ;;
    locked) [ "$(gdbus call --session --dest org.freedesktop.ScreenSaver --object-path /ScreenSaver --method org.freedesktop.ScreenSaver.GetActive 2>/dev/null)" = "(true,)" ] ;;
    logind) [ "$(loginctl show-session "$(loginctl list-sessions --no-legend | awk -v u="$USER" '$3 == u { print $1; exit }')" -p IdleHint --value 2>/dev/null)" = yes ] ;;
    command) [ -n "$idleCommand" ] && bash -c "$idleCommand" >/dev/null 2>&1 ;;
    always) true ;;
    *) log "unknown IDLE_MODE=$idleMode" >&2; false ;;
  esac
}

computeProcesses() {
  nvidia-smi --query-compute-apps=pid,name --format=csv,noheader 2>/dev/null
}

# compute and graphics processes (games, 3D apps) as "pid, name"
allProcesses() {
  nvidia-smi pmon -c 1 2>/dev/null | awk '$2 ~ /^[0-9]+$/ { print $2 ", " $NF }'
}

# another program is using the GPU (a game, video encoding, a model server): not our trainer, not the desktop
# at low pace someone may start a game, so graphics processes count too
gpuBusyElsewhere() {
  { computeProcesses; [ "$1" != low ] || allProcesses; } \
    | grep -v -E "$ignoredGpuProcesses" \
    | awk -F', ' -v own="${trainPid:-0}" '$1 != own { found = 1 } END { exit !found }'
}

# full = screen idle, low = screen in use
screenPace() {
  screenIdle && echo full || echo low
}

# a clock limit of 0 turns a pace off; the low pace also needs a limit to be set at all
paceEnabled() {
  case "$1" in
    full) [ "$idleClock" != 0 ] ;;
    low) [ -n "$activeClock" ] && [ "$activeClock" != 0 ] ;;
  esac
}

disabledReason() {
  case "$1" in
    full) echo "idle, but training is disabled (GPU_CLOCK_LIMIT=0)" ;;
    low) echo "in use (IDLE_MODE=$idleMode)" ;;
  esac
}

# prints the pace to train at (full or low), fails when training must not run
wantedPace() {
  local wanted
  onAcPower || return 1
  wanted="$(screenPace)"
  paceEnabled "$wanted" || return 1
  ! gpuBusyElsewhere "$wanted" || return 1
  echo "$wanted"
}

reason() {
  local wanted
  onAcPower || { echo "on battery"; return; }
  wanted="$(screenPace)"
  paceEnabled "$wanted" || { disabledReason "$wanted"; return; }
  gpuBusyElsewhere "$wanted" && { echo "another program uses the GPU"; return; }
  [ "$wanted" = full ] && echo "free" || echo "in use, GPU free: low pace ($activeClock MHz)"
}

# the low cap is a promise to whoever is at the machine, so its failure is reported to the caller
capLow() {
  GPU_CLOCK_LIMIT="$activeClock" "$gpuPower" on
}

capFull() {
  # drop a low cap first: `on` with no GPU_CLOCK_LIMIT would leave it in place
  "$gpuPower" off || true
  "$gpuPower" on || log "GPU cap not applied (see message above), training anyway"
}

applyCap() {
  case "$1" in
    full) capFull ;;
    low) capLow ;;
  esac
}

startTraining() {
  log "free for ${idleMinSeconds}s: starting training at $1 pace"
  applyCap "$1" || { log "low GPU cap not applied (see message above): not training"; idleSince=; return; }
  # own session, so SIGTERM reaches the trainer and everything it spawned
  (cd "$root" && exec setsid bash -c "$trainCommand") &
  trainPid=$!
  trainPace="$1"
}

# the clock cap changes under the running trainer, no restart needed
changePace() {
  log "switching to $1 pace"
  applyCap "$1" || { log "low GPU cap not applied (see message above)"; stopTraining; return; }
  trainPace="$1"
}

stopTraining() {
  log "machine in use: asking training to checkpoint and stop"
  kill -TERM -- "-$trainPid" 2>/dev/null
  local waited=0
  while kill -0 "$trainPid" 2>/dev/null && [ "$waited" -lt "$stopTimeout" ]; do
    sleep 1
    waited=$((waited + 1))
  done
  kill -0 "$trainPid" 2>/dev/null && { log "no exit after ${stopTimeout}s: killing"; kill -KILL -- "-$trainPid" 2>/dev/null; }
  wait "$trainPid" 2>/dev/null
  trainPid=
  "$gpuPower" off || true
}

cleanup() {
  [ -z "${trainPid:-}" ] || stopTraining
  exit 0
}

if [ "${1:-}" = status ]; then
  echo "state: $(reason) (mode $idleMode, low clock: ${activeClock:-off}, AC required: $requireAc, train command: ${trainCommand:-unset})"
  exit 0
fi

[ -n "$trainCommand" ] || { echo "TRAIN_COMMAND is empty: set it in .env" >&2; exit 1; }
command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found" >&2; exit 1; }
trap cleanup TERM INT

trainPid=
trainPace=
idleSince=
while true; do
  if [ -n "$trainPid" ] && ! kill -0 "$trainPid" 2>/dev/null; then
    wait "$trainPid"
    code=$?
    trainPid=
    "$gpuPower" off || true
    [ "$code" -ne 0 ] || { log "training finished (exit 0): stopping the runner"; exit 0; }
    log "trainer exited with code $code: waiting for the next idle period"
    idleSince=
  fi
  if pace="$(wantedPace)"; then
    [ -n "$idleSince" ] || idleSince=$SECONDS
  else
    idleSince=
    [ -z "$trainPid" ] || stopTraining
  fi
  [ -z "$trainPid" ] || [ "$pace" = "$trainPace" ] || changePace "$pace"
  [ -n "$trainPid" ] || [ -z "$idleSince" ] || [ $((SECONDS - idleSince)) -lt "$idleMinSeconds" ] || startTraining "$pace"
  [ -n "$trainPid" ] && [ "$trainPace" = low ] && interval=$lowPollSeconds || interval=$pollSeconds
  sleep "$interval" &
  wait $!
done
