# Background training

## Background training (idle-only, capped GPU clock)

Training is meant to run for weeks on the laptop without getting in the way. Three pieces, all in this repo:

| File | Does |
|---|---|
| `scripts/gpu-power.sh` | Same script as the tunelle project: `on` caps the GPU clock at `GPU_CLOCK_LIMIT` (`nvidia-smi -lgc 0,<MHz>`), `off` removes the cap, `status` shows it. The power limit is firmware-locked on this laptop (`[N/A]`), so only the clock cap is used. |
| `scripts/idle-runner.sh` | Watcher. Starts `TRAIN_COMMAND` after the machine has been free for `IDLE_MIN_SECONDS`, and sends SIGTERM when it is in use, so the trainer can write a checkpoint (`STOP_TIMEOUT` seconds, then SIGKILL). Applies the clock cap on start and removes it on stop. `idle-runner.sh status` shows what it would decide now. |
| `systemd/hoardwyrm-train.service` | User service that keeps the watcher running. |

"Free" means all of: on AC power (`REQUIRE_AC=1`), idle by `IDLE_MODE`, and no other program using the GPU (the KDE compositor is ignored).

**Low pace with the screen on (optional).** Set `GPU_CLOCK_LIMIT_ACTIVE` (MHz, lower than `GPU_CLOCK_LIMIT`) to also train while you use the laptop. A value of `0` disables training in that mode: `GPU_CLOCK_LIMIT=0` with the screen off, `GPU_CLOCK_LIMIT_ACTIVE=0` (same as empty) with the screen on. The watcher then starts after `IDLE_MIN_SECONDS` without another GPU program, switches between the two caps as the screen turns off and on (without restarting the trainer), and stops training when another program uses the GPU. While the screen is on it checks every 3 s and counts graphics processes (`nvidia-smi pmon`) as well as compute ones. The other program shares the GPU until the trainer has checkpointed and exited, and may fail to get video memory during that time. If the low cap cannot be applied, it does not train with the screen on. Switching between the two caps is checked on the GPU; stopping for another program is tested only with a fake `nvidia-smi`.

**Idle modes.** KDE Wayland here does not support `GetSessionIdleTime`, so the default `IDLE_MODE=screen-off` counts the machine as idle while **every display is powered down** (`dpms` and `enabled` under `/sys/class/drm`). Switching a monitor off with its own button does not change that state, so with `ddcutil` installed the watcher also asks each lit monitor for its power mode over DDC/CI (checked by hand on a Dell SE2717H, which reports `x05` when switched off). Without `ddcutil`, or if the monitor does not answer, it counts as on. `locked` counts it as idle while the screen is locked (the `org.freedesktop.ScreenSaver` D-Bus interface). `logind` uses the logind IdleHint (not verified to change on KDE), `command` runs your own `IDLE_COMMAND` (exit 0 = idle, for example a script reading input-device activity, which needs the `input` group), and `always` ignores activity.

**Trainer contract** (`scripts/train.py` follows it): on SIGTERM finish the current step, write a checkpoint, and exit with a non-zero code (75); exit 0 only when training is finished, which stops the runner. On start, resume from the latest checkpoint.

### Setup

1. `cp .env.example .env`, then set `GPU_CLOCK_LIMIT` (MHz; the GPU maximum is 3105) and `TRAIN_COMMAND` (for example `.venv/bin/python scripts/train.py --name s-core --preset small --resume`). Leave `GPU_POWER_LIMIT` empty. `.env` is git-ignored.
2. Allow the clock commands without a password, because the service has no terminal (`sudo visudo -f /etc/sudoers.d/nvidia-clock`; check the path with `command -v nvidia-smi`; replace `youruser`):

   ```
   youruser ALL=(root) NOPASSWD: /usr/bin/nvidia-smi -lgc *, /usr/bin/nvidia-smi -rgc
   ```

3. Try the cap by hand first: `scripts/gpu-power.sh on`, watch `nvidia-smi` under load, then `scripts/gpu-power.sh off`. Undo manually with `sudo nvidia-smi -rgc`. The cap also resets on reboot.
4. Install and start the service:

   ```
   mkdir -p ~/.config/systemd/user
   ln -sf "$PWD/systemd/hoardwyrm-train.service" ~/.config/systemd/user/
   systemctl --user daemon-reload
   systemctl --user enable --now hoardwyrm-train
   journalctl --user -u hoardwyrm-train -f      # follow the log
   systemctl --user stop hoardwyrm-train        # stop it (the trainer checkpoints first)
   ```

   The unit assumes the repo is at `~/Development/hoardwyrm`; edit the paths if you move it. To keep it running while you are logged out of the session, `loginctl enable-linger $USER` (not needed for the lock-screen mode, which needs a session).
5. Check without starting anything: `scripts/idle-runner.sh status`.

Tested here with a dummy trainer: it started after the idle period, received SIGTERM on activity, "checkpointed", and left no stray processes. With the real trainer and the screen turned off it started, applied the clock cap, saved a checkpoint on stop and removed the cap (2026-12-08, `docs/training.md`). The systemd service has not been tested.
