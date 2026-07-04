import os
import stat
import subprocess
from pathlib import Path


def _write_executable(path: Path, content: str) -> None:
    path.write_text(content)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def test_run_redesign_uses_python_environment_override(tmp_path):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    log_path = tmp_path / "python_calls.log"
    good_python = tmp_path / "good_python.sh"
    bad_python = fake_bin / "python"

    _write_executable(
        good_python,
        f"#!/usr/bin/env bash\nprintf '%s\\n' \"$1\" >> {log_path}\nexit 0\n",
    )
    _write_executable(
        bad_python,
        "#!/usr/bin/env bash\necho 'PATH python should not be used' >&2\nexit 97\n",
    )

    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{env['PATH']}"
    env["PYTHON"] = str(good_python)
    env["RESULT_DIR"] = str(tmp_path / "results")

    result = subprocess.run(
        ["bash", "scripts/run_redesign.sh", "--quick"],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    calls = log_path.read_text().splitlines()
    assert len(calls) == 7
    assert calls[0] == "experiments/pre_eac/metric_sanity.py"
