# SPDX-License-Identifier: GPL-3.0-or-later
"""Public entry points, portable benchmarks and component isolation."""

import json
import math
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    return subprocess.run(
        [sys.executable, *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout


def test_version():
    assert (
        run("-m", "smooth_smd_toolkit.cli", "--version").strip()
        == "smooth-smd-toolkit 1.0.0"
    )


@pytest.mark.parametrize(
    "command,args,key",
    [
        (
            "eval",
            [
                "examples/water.xyz",
                "--solvent",
                "dma",
                "--kind",
                "gaussian",
                "--ng",
                "5810",
                "--zeta",
                "0.1",
            ],
            "preflight",
        ),
        (
            "audit",
            ["examples/sample_pinned_contact.xyz", "--solvent", "DMA"],
            "summary",
        ),
        ("kinetics", ["examples/monomer_dimer.json"], "order"),
    ],
)
def test_dispatch(tmp_path, command, args, key):
    output = tmp_path / "output.json"
    summary = run("-m", "smooth_smd_toolkit.cli", command, *args, "-o", str(output))
    assert 0 < len(summary) < 300 and not summary.startswith("{")
    unified = json.loads(output.read_text())
    assert key in unified
    if command == "eval":
        assert unified["preflight"]["rms_tolerance"] == 5e-6
        assert unified["model"]["solvent"] == "N,N-dimethylacetamide"
    assert unified == json.loads(
        run("-m", "smooth_smd_toolkit.cli", command, *args, "--json")
    )


def test_inv_refute_main_isolation():
    output = run(
        "-c",
        """
import sys
from smooth_smd_toolkit import equilibrium_kinetics, inv_refute

assert inv_refute is equilibrium_kinetics
assert inv_refute._main is equilibrium_kinetics._main

status = inv_refute.main(["examples/monomer_dimer.json", "--json"])
assert status == 0
loaded = {name for name in sys.modules if name.startswith("smooth_smd_toolkit.")}
assert loaded == {"smooth_smd_toolkit.inv_refute", "smooth_smd_toolkit.equilibrium_kinetics", "smooth_smd_toolkit.cli"}, loaded
""",
    )
    assert json.loads(output)["order"] == pytest.approx(0.65034625)


def test_quickstart():
    assert "Monomer-dimer order" in run("examples/quickstart.py")


def test_benchmarks():
    report = json.loads(run("benchmarks/run_benchmarks.py", "--json"))
    shifts = {
        "PBE0-D3BJ": (-0.7186653619, 1.8408661017, -0.1355611895),
        "B3LYP-D3BJ": (-1.1472351738, 1.4464521995, -0.3134772633),
        "wB97X-V": (-1.1205988148, 1.8155805519, -0.1455798011),
        "wB97M-V": (-1.0175996195, 2.8346540687, -0.1068241852),
    }
    expected = {
        f"{name}/{view}": pct
        for name, values in shifts.items()
        for view, pct in zip("ABC", values, strict=True)
    }
    assert {k: v["change_pct"] for k, v in report["kinetics"].items()} == pytest.approx(
        expected, abs=1e-8
    )
    contacts = report["contacts"]
    assert {k: v["heavy_rmsd_A"] for k, v in contacts.items()} == pytest.approx(
        {"pd_oac2_2pyridone_dma": 0.006772, "pd_oac_pyo_dma": 0.005243}, abs=1e-4
    )
    for row in contacts.values():
        assert (
            row["hessian_asymmetry_Eh_bohr2"]
            <= row["hessian_asymmetry_inf_Eh_bohr2"]
            < 1e-12
        )
    assert report["analytical"]["monomer_dimer"][1]["order"] == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    "module", ["smooth_cds_core", "inv_refute", "equilibrium_kinetics"]
)
def test_component_isolation(module):
    run(
        "-c",
        """
import sys,importlib
import smooth_smd_toolkit
assert "numpy" not in sys.modules
importlib.import_module("smooth_smd_toolkit."+sys.argv[1])
loaded={name for name in sys.modules if name.startswith("smooth_smd_toolkit.")}
allowed = {"smooth_smd_toolkit."+sys.argv[1]}
if sys.argv[1] == "inv_refute":
    allowed.add("smooth_smd_toolkit.equilibrium_kinetics")
elif sys.argv[1] == "smooth_cds_core":
    allowed.add("smooth_smd_toolkit._lebedev")
assert loaded <= allowed, loaded
assert not {"pyscf","gpu4pyscf","cupy"}.intersection(sys.modules)
""",
        module,
    )


@pytest.mark.parametrize("command", ["eval", "audit", "kinetics"])
def test_help_names(command):
    help_text = run("-m", "smooth_smd_toolkit.cli", command, "--help")
    assert f"usage: scmd {command} " in help_text
    assert "--json" in help_text and "-o FILE" in help_text


@pytest.mark.parametrize(
    "args",
    [
        ["eval", "examples/water.xyz", "--solvent", "missing"],
        ["eval", "examples/water.xyz", "--ng", "7"],
        ["audit", "missing.xyz"],
        ["audit", "examples/water.xyz", "--tol", "0.03"],
        ["kinetics", "examples/water.xyz"],
        ["kinetics", "missing.json"],
    ],
)
def test_input_errors(args):
    with pytest.raises(subprocess.CalledProcessError) as exc:
        run("-m", "smooth_smd_toolkit.cli", *args)
    proc = exc.value
    assert proc.returncode != 0
    assert any(line.startswith("error:") for line in proc.stderr.splitlines())
    assert "Traceback" not in proc.stderr


def test_preflight_status():
    with pytest.raises(subprocess.CalledProcessError) as exc:
        run("-m", "smooth_smd_toolkit.cli", "eval", "examples/water.xyz", "--ng", "590")
    assert exc.value.returncode == 3
    assert "Rotation check failed" in exc.value.stdout


def test_missing_key(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"A": [[1]]}')
    with pytest.raises(subprocess.CalledProcessError) as exc:
        run("-m", "smooth_smd_toolkit.cli", "kinetics", str(path))
    assert exc.value.returncode == 1
    assert "Missing required JSON key: g" in exc.value.stderr


def test_contact_scan():
    lines = run("examples/01_contact_scan.py").splitlines()
    rows = [list(map(float, line.split())) for line in lines[2:]]
    assert len(rows) == 12
    left, right = rows[5:7]
    assert (left[0], right[0]) == (-0.002, 0.002)
    assert left[1] < right[1] == rows[7][1]
    assert left[-2] - right[-2] > 0.5
    assert abs(left[-1] - right[-1]) < 0.1


def test_water_example():
    pytest.importorskip("pyscf")
    output = run("examples/02_pyscf_water_smd.py")
    assert "stock SMD" in output and "Maximum CDS errors" in output


def test_kinetics_example():
    output = run("examples/03_monomer_dimer_kinetics.py")
    args = ("-m", "smooth_smd_toolkit.cli", "kinetics", "examples/monomer_dimer.json")
    result = json.loads(run(*args, "--json"))
    worked = runpy.run_path(str(ROOT / "examples/03_monomer_dimer_kinetics.py"))[
        "result"
    ]
    assert result["concentrations"] == worked["state"].x.tolist()
    assert result["log_rate"] == worked["log_rate"]
    assert result["order"] == worked["order"]
    m, d = result["concentrations"]
    rate = math.exp(result["log_rate"])
    order = result["order"]
    assert output.splitlines()[1:] == [
        f"Monomer: {m:.8f} M",
        f"Dimer: {d:.8f} M",
        f"Rate: {rate:.8g} M/s",
        f"Reaction order: {order:.8f}",
    ]
    assert (
        "concentrations 0.04623576, 0.02688212 | rate 0.099346725 | reaction order 0.65034625"
        in run(*args)
    )


def test_custom_rotation_tolerance():
    with pytest.raises(subprocess.CalledProcessError) as exc:
        run(
            "-m",
            "smooth_smd_toolkit.cli",
            "eval",
            "examples/water.xyz",
            "--tolerance",
            "1e-14",
            "--json",
        )
    assert exc.value.returncode == 3
    report = json.loads(exc.value.stdout)["preflight"]
    assert report["rms_tolerance"] == 1e-14 and not report["passed"]
