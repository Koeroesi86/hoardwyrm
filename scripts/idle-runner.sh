#!/usr/bin/env bash
# Runs TRAIN_COMMAND only while the laptop is idle and stops it (SIGTERM, so it can checkpoint) when it is in use.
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
pollSeconds=10
gpuPower="$root/scripts/gpu-power.sh"
drmRoot="${DRM_ROOT:-/sys/class/drm}"
# processes that always hold the GPU for the desktop: not a reason to stay out of the way
ignoredGpuProcesses='kwin_wayland|Xwayland|plasmashell'

log() { echo "$(date '+%F %T') $*"; }

onAcPower() {
  [ "$requireAc" != 1 ] || grep -qx 1 /sys/class/power_supply/A*/online 2>/dev/null
}

displayLit() {
  grep -qx enabled "$1/enabled" 2>/dev/null && grep -qx On "$1/dpms" 2>/dev/null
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

# another program is using the GPU (a game, video encoding, a model server): not our trainer, not the desktop
gpuBusyElsewhere() {
  nvidia-smi --query-compute-apps=pid,name --format=csv,noheader 2>/dev/null \
    | grep -v -E "$ignoredGpuProcesses" \
    | awk -F', ' -v own="${trainPid:-0}" '$1 != own { found = 1 } END { exit !found }'
}

machineFree() {
  onAcPower && screenIdle && ! gpuBusyElsewhere
}

reason() {
  onAcPower || { echo "on battery"; return; }
  screenIdle || { echo "in use (IDLE_MODE=$idleMode)"; return; }
  gpuBusyElsewhere && { echo "another program uses the GPU"; return; }
  echo "free"
}

startTraining() {
  log "idle for ${idleMinSeconds}s: starting training"
  "$gpuPower" on || log "GPU cap not applied (see message above), training anyway"
  # own session, so SIGTERM reaches the trainer and everything it spawned
  (cd "$root" && exec setsid bash -c "$trainCommand") &
  trainPid=$!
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
  echo "state: $(reason) (mode $idleMode, AC required: $requireAc, train command: ${trainCommand:-unset})"
  exit 0
fi

[ -n "$trainCommand" ] || { echo "TRAIN_COMMAND is empty: set it in .env" >&2; exit 1; }
command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found" >&2; exit 1; }
trap cleanup TERM INT

trainPid=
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
  if machineFree; then
    [ -n "$idleSince" ] || idleSince=$SECONDS
  else
    idleSince=
    [ -z "$trainPid" ] || stopTraining
  fi
  [ -n "$trainPid" ] || [ -z "$idleSince" ] || [ $((SECONDS - idleSince)) -lt "$idleMinSeconds" ] || startTraining
  sleep "$pollSeconds" &
  wait $!
done
