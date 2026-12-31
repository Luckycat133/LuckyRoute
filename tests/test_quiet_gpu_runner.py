from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = REPO_ROOT / "scripts" / "quiet_gpu_runner.sh"
BASH_BIN = shutil.which("bash")
pytestmark = pytest.mark.skipif(not BASH_BIN or not Path("/bin/sh").exists(), reason="requires POSIX shell")


def _setup_env(tmp_path: Path, busy: bool = False, hot_save: str | None = None, rc: int = 0):
    home = tmp_path / "home"
    (home / "Library" / "LaunchAgents").mkdir(parents=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log_file = tmp_path / "launchctl.log"

    for cmd in ("date", "seq", "grep"):
        src = f"/bin/{cmd}"
        if not Path(src).exists():
            src = f"/usr/bin/{cmd}"
        (bin_dir / cmd).symlink_to(src)
    (bin_dir / "python3").symlink_to(sys.executable)

    launchctl = bin_dir / "launchctl"
    launchctl.write_text(
        "#!/bin/sh\n"
        "case \"$1\" in\n"
        "  load|unload) printf '%s %s\\n' \"$1\" \"${2##*/}\" >> \"$LAUNCHCTL_LOG\" ;;\n"
        "  list) exit 0 ;;\n"
        "esac\n"
        "exit 0\n",
        encoding="utf-8",
    )
    launchctl.chmod(0o755)

    darkbloom = bin_dir / "darkbloom"
    darkbloom.write_text("#!/bin/sh\necho 'Daemon: running'\n", encoding="utf-8")
    darkbloom.chmod(0o755)

    sleep_cmd = bin_dir / "sleep"
    sleep_cmd.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    sleep_cmd.chmod(0o755)

    pgrep_cmd = bin_dir / "pgrep"
    pgrep_cmd.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    pgrep_cmd.chmod(0o755)

    lsof_cmd = bin_dir / "lsof"
    lsof_cmd.write_text(
        "#!/bin/sh\n"
        "if [ \"${BUSY:-0}\" = \"1\" ]; then exit 0; fi\n"
        "exit 1\n",
        encoding="utf-8",
    )
    lsof_cmd.chmod(0o755)

    env = {
        "HOME": str(home),
        "PATH": str(bin_dir),
        "LAUNCHCTL_LOG": str(log_file),
        "BUSY": "1" if busy else "0",
        "RC": str(rc),
    }
    if hot_save is not None:
        env["OMLX_V41_HOT_SAVE"] = hot_save
    return env, log_file


@pytest.mark.parametrize("rc", [0, 17])
@pytest.mark.parametrize("hot_save", [None, "1"])
def test_quiet_gpu_runner_lifecycle_and_flags(tmp_path: Path, rc: int, hot_save: str | None) -> None:
    env, log_file = _setup_env(tmp_path, busy=False, hot_save=hot_save, rc=rc)
    cmd = [
        BASH_BIN,
        str(RUNNER_PATH),
        "--",
        "/bin/sh",
        "-c",
        'echo "flags=$LUCKYROUTE_QUIET_GPU,$OMLX_V41_HOT_SAVE"; exit "$RC"',
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )

    assert proc.returncode == rc
    expected_flags = "flags=1,1" if hot_save == "1" else "flags=1,0"
    assert expected_flags in proc.stdout

    calls = log_file.read_text(encoding="utf-8").splitlines()
    assert calls == [
        "unload io.darkbloom.watchdog.plist",
        "unload io.darkbloom.provider.plist",
        "load io.darkbloom.provider.plist",
        "load io.darkbloom.watchdog.plist",
    ]


def test_quiet_gpu_runner_pre_busy_aborts_without_launchctl(tmp_path: Path) -> None:
    env, log_file = _setup_env(tmp_path, busy=True, hot_save=None, rc=0)
    cmd = [
        BASH_BIN,
        str(RUNNER_PATH),
        "--",
        "/bin/sh",
        "-c",
        'echo "flags=$LUCKYROUTE_QUIET_GPU,$OMLX_V41_HOT_SAVE"; exit "$RC"',
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )

    assert proc.returncode == 11
    assert not log_file.exists()
