"""Bootstrap .venv on first double-click launch, then start the Streamlit dashboard.

Uses only stdlib so it works before dependencies are installed.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv"
PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
INSTALLED = VENV / "judgestress-installed.txt"


def works(*args) -> bool:
    try:
        return (
            subprocess.run(
                [PYTHON, *args], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            ).returncode
            == 0
        )
    except OSError:
        return False


def prepare() -> None:
    # save ROOT path too so moving the repo folder forces a clean reinstall
    wanted = f"{ROOT}\n" + (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    if INSTALLED.exists() and INSTALLED.read_text(encoding="utf-8") == wanted and works("-c", "import streamlit, judgestress"):
        return
    print("Setting up JudgeStress (first run needs internet and takes a minute or two)...\n", flush=True)
    if not works("-m", "pip", "--version"):
        subprocess.run([sys.executable, "-m", "venv", "--clear", VENV], check=True)
    subprocess.run(
        [PYTHON, "-m", "pip", "install", "--disable-pip-version-check", "-e", ".[judges,ui]"],
        cwd=ROOT,
        check=True,
    )
    INSTALLED.write_text(wanted, encoding="utf-8")


def main() -> int:
    if sys.version_info < (3, 10):
        print(
            f"JudgeStress needs Python 3.10+ (found {sys.version.split()[0]}).\n"
            "Install a newer version from https://www.python.org/downloads/ and try again."
        )
        return 1
    try:
        prepare()
    except (subprocess.CalledProcessError, OSError) as exc:
        print(f"\nSetup failed: {exc}\nCheck the error above and your internet connection.")
        return 1
    print("\nStarting JudgeStress in your browser. Close this window to stop.\n", flush=True)
    try:
        return subprocess.run(
            [PYTHON, "-m", "streamlit", "run", "src/judgestress/ui/app.py", *sys.argv[1:]],
            cwd=ROOT,
        ).returncode
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
