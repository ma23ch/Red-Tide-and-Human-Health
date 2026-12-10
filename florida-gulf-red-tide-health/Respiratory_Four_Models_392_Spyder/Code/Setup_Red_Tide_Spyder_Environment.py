"""Prepare a separate Python environment for the four respiratory models.

Open this file in Spyder and press F5. If the current kernel already imports
the model packages, it reports readiness. Otherwise it uses an installed
Conda distribution to prepare red-tide-models and prints the interpreter
path to select in Spyder. Project files and the current environment are
left in place.
"""

import importlib.metadata
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ENV_PREFIX = Path.home() / ".conda" / "envs" / "red-tide-models"
PYTHON_RELATIVE = Path("python.exe") if os.name == "nt" else Path("bin/python")
REQUIREMENTS = (
    "numpy>=1.26,<3",
    "pandas>=2.2,<3",
    "openpyxl>=3.1,<4",
    "scipy>=1.12,<2",
    "statsmodels>=0.14.4,<0.15",
    "patsy>=1.0,<2",
    "threadpoolctl>=3,<4",
    "xgboost-cpu>=3.1,<4",
    "shapely>=2.1,<3",
    "pyproj>=3.6,<4",
    "matplotlib>=3.8,<4",
)
IMPORT_TEST = (
    "import numpy, pandas, openpyxl, scipy, statsmodels.api, patsy, "
    "threadpoolctl, xgboost, shapely, pyproj, matplotlib, spyder_kernels; "
    "print('Verified imports for the fit, input preparation, and figure scripts.')"
)


def find_conda():
    """Find the external executable even when Spyder has a short PATH."""
    candidates = [os.environ.get("CONDA_EXE"), shutil.which("conda.exe"), shutil.which("conda")]
    if os.name == "nt":
        install_roots = [Path.home()]
        for variable in ("LOCALAPPDATA", "USERPROFILE", "PROGRAMDATA"):
            folder = os.environ.get(variable)
            if folder:
                install_roots.append(Path(folder))
        for root in dict.fromkeys(install_roots):
            for name in ("miniforge3", "miniconda3", "anaconda3"):
                candidates.extend(root / relative / "Scripts" / "conda.exe"
                                  for relative in (Path(name), Path("Programs") / name))
    return next((str(Path(path)) for path in candidates if path and Path(path).is_file()), None)


def run(command):
    """Run with the target interpreter's own packages and report output in Spyder."""
    env = os.environ.copy()
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(command, env=env, text=True, encoding="utf-8",
                          errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def require_success(command, label):
    result = run(command)
    if result.stdout.strip():
        print(result.stdout.strip(), flush=True)
    if result.returncode:
        raise SystemExit(f"{label} failed. Use the message above to diagnose the setup.")


def main():
    print("Current Spyder interpreter:", sys.executable, flush=True)
    current = run([sys.executable, "-c", IMPORT_TEST])
    if current.returncode == 0:
        print(current.stdout.strip())
        print("This console is ready. Open the respiratory model and run it.")
        return

    conda = find_conda()
    if conda is None:
        raise SystemExit(
            "No external Conda executable was found. Install Miniforge for Windows, "
            "then reopen Spyder and run this setup script again. "
            "Download at https://github.com/conda-forge/miniforge/releases/latest"
        )

    version = importlib.metadata.version("spyder-kernels")
    release = re.match(r"^([0-9]+)\.([0-9]+)", version)
    if release is None:
        raise SystemExit(f"Could not determine the Spyder kernel version from {version!r}.")
    major, minor = map(int, release.groups())
    kernel_series = f"{major}.{minor}"
    kernel_requirement = f"spyder-kernels>={kernel_series}.0a0,<{major}.{minor + 1}.0a0"
    kernel_check = (
        "from importlib.metadata import version; import spyder_kernels; "
        "installed = version('spyder-kernels'); "
        f"assert installed.startswith({kernel_series + '.'!r}), installed; "
        "print('Verified Spyder kernel:', installed)"
    )
    interpreter = ENV_PREFIX / PYTHON_RELATIVE
    print("Conda executable:", conda, flush=True)
    print("Preparing environment:", ENV_PREFIX, flush=True)
    if not interpreter.is_file():
        require_success(
            [conda, "create", "--yes", "--override-channels", "-c", "conda-forge",
             "--prefix", str(ENV_PREFIX), "python=3.12", "pip"],
            "Conda environment creation",
        )

    command_prefix = [conda, "run", "--no-capture-output", "--prefix", str(ENV_PREFIX), "python"]
    kernel = run([*command_prefix, "-c", kernel_check])
    if kernel.returncode:
        # The desktop app can ship a prerelease kernel before Conda publishes it.
        print(f"Installing the Spyder {kernel_series} kernel from PyPI.", flush=True)
        require_success([*command_prefix, "-m", "pip", "install", "--pre", kernel_requirement],
                        "Spyder kernel installation")
        require_success([*command_prefix, "-c", kernel_check], "Spyder kernel verification")
    else:
        print(kernel.stdout.strip(), flush=True)

    ready = run([*command_prefix, "-c", IMPORT_TEST])
    if ready.returncode:
        print("Installing model packages. This may take several minutes.", flush=True)
        require_success([*command_prefix, "-m", "pip", "install", *REQUIREMENTS],
                        "Model dependency installation")
        require_success([*command_prefix, "-c", IMPORT_TEST], "Dependency verification")
    else:
        print(ready.stdout.strip())

    print("Environment ready.")
    print("In Spyder, select this Python interpreter and restart the kernel:")
    print(interpreter)


if __name__ == "__main__":
    main()
