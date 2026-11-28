import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

from .utils import np_to_csv

R_SCRIPTS_DIR = Path(__file__).parent / "r_scripts"


class RNotFoundError(RuntimeError):
    """Raised when R (``Rscript``) or the ``mgcv`` R package is unavailable."""


def _find_rscript():
    rscript = shutil.which("Rscript")
    if rscript is None:
        raise RNotFoundError(
            "DOTS uses R (with the 'mgcv' package) for CAM pruning, but 'Rscript' "
            "was not found on your PATH. Install R (https://cran.r-project.org/) "
            "and then run in R: install.packages('mgcv')"
        )
    return rscript


def launch_R_script(template, arguments, output_function, verbose=False):
    """Fill placeholders in an R script template and run it with ``Rscript``.

    Lightweight replacement for ``cdt.utils.R.launch_R_script`` so that the
    package does not depend on the Causal Discovery Toolbox.
    """
    rscript = _find_rscript()
    script = Path(template).read_text()
    for key, value in arguments.items():
        script = script.replace(key, value)

    with tempfile.TemporaryDirectory() as tmp:
        script_path = os.path.join(tmp, "instance_" + Path(template).name)
        with open(script_path, "w") as f:
            f.write(script)
        result = subprocess.run(
            [rscript, "--vanilla", script_path],
            stdout=None if verbose else subprocess.PIPE,
            stderr=None if verbose else subprocess.PIPE,
            text=True,
        )
    if result.returncode != 0:
        stderr = result.stderr or ""
        if "there is no package called" in stderr and "mgcv" in stderr:
            raise RNotFoundError(
                "The R package 'mgcv' is required for CAM pruning. "
                "Install it in R with: install.packages('mgcv')"
            )
        raise RuntimeError(
            f"R script {Path(template).name} failed (exit code {result.returncode}).\n{stderr}"
        )
    return output_function()


def cam_pruning(A, X, cutoff, verbose=False):
    with tempfile.TemporaryDirectory() as save_path:
        pruning_path = R_SCRIPTS_DIR / "cam_pruning.R"

        data_csv_path = np_to_csv(X, save_path)
        dag_csv_path = np_to_csv(A, save_path)

        arguments = dict()
        arguments['{R_DIR}'] = R_SCRIPTS_DIR.as_posix()
        arguments['{PATH_DATA}'] = Path(data_csv_path).as_posix()
        arguments['{PATH_DAG}'] = Path(dag_csv_path).as_posix()
        arguments['{PATH_RESULTS}'] = Path(save_path, "results.csv").as_posix()
        arguments['{CUTOFF}'] = str(cutoff)
        arguments['{VERBOSE}'] = "TRUE" if verbose else "FALSE"

        def retrieve_result():
            return pd.read_csv(arguments['{PATH_RESULTS}']).values

        dag = launch_R_script(str(pruning_path), arguments, output_function=retrieve_result, verbose=verbose)
    return dag
