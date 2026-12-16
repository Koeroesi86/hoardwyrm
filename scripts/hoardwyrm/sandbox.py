"""Run generated programs under bubblewrap: no network, no access to the home directory, a private /tmp, a time and memory limit.

Model output is untrusted code, so there is deliberately no way to run it without the sandbox. Memory is limited per
process with RLIMIT_DATA, not RLIMIT_AS, because node and go reserve large address ranges. Adding a language means adding one entry to RUNNERS.
"""

import resource
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

TIMEOUT_SECONDS = 20
TMP_BYTES = 512 * 1024 * 1024
MEMORY_BYTES = 4 * 1024 * 1024 * 1024


@dataclass(frozen=True)
class Runner:
    fileName: str
    command: str
    hello: str  # a program that must pass, to tell a missing toolchain from a failing solution


RUNNERS = {
    "python": Runner("main.py", "python3 main.py", "assert 1 + 1 == 2\n"),
    "typescript": Runner("main.ts", "node --experimental-strip-types main.ts", "const two: number = 2;\n"),
    "go": Runner("main_test.go", "go test main_test.go", 'package main_test\nimport "testing"\nfunc TestHello(t *testing.T) {}\n'),
    "rust": Runner("main.rs", "rustc main.rs -o /tmp/main && /tmp/main", "fn main() {}\n"),
}


def sandboxCommand(workDir: Path, command: str, toolchains: list[Path]) -> list[str]:
    binds = [part for path in toolchains for part in ("--ro-bind", str(path), str(path))]
    searchPath = ":".join([*(str(path / "bin") for path in toolchains), "/usr/bin"])
    return [
        "bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
        "--ro-bind", "/usr", "/usr", "--ro-bind-try", "/etc/alternatives", "/etc/alternatives",
        "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
        "--proc", "/proc", "--dev", "/dev", "--size", str(TMP_BYTES), "--tmpfs", "/tmp", *binds,
        "--bind", str(workDir), "/work", "--chdir", "/work",
        "--setenv", "PATH", searchPath, "--setenv", "HOME", "/tmp", "--setenv", "GOCACHE", "/tmp/gocache",
        "sh", "-c", command,
    ]


def limitResources() -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (TIMEOUT_SECONDS, TIMEOUT_SECONDS))
    resource.setrlimit(resource.RLIMIT_FSIZE, (TMP_BYTES, TMP_BYTES))
    resource.setrlimit(resource.RLIMIT_DATA, (MEMORY_BYTES, MEMORY_BYTES))


def finishes(command: list[str]) -> bool:
    """True when the command exits 0 within the time limit."""
    try:
        done = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=TIMEOUT_SECONDS, preexec_fn=limitResources)
    except subprocess.TimeoutExpired:
        return False
    return done.returncode == 0


def passes(language: str, program: str, toolchains: list[Path]) -> bool:
    runner = RUNNERS[language]
    with tempfile.TemporaryDirectory() as directory:
        Path(directory, runner.fileName).write_text(program)
        return finishes(sandboxCommand(Path(directory), runner.command, toolchains))


def requireRunner(language: str, toolchains: list[Path]) -> None:
    """Stop before any evaluation when the sandbox or the language's toolchain is not usable."""
    if not shutil.which("bwrap"):
        raise SystemExit("bubblewrap (bwrap) is not installed; generated code is only run inside it")
    if not passes(language, RUNNERS[language].hello, toolchains):
        raise SystemExit(f"a trivial {language} program fails in the sandbox: install the toolchain, or pass --toolchain <dir>")
