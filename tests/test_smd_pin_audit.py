# SPDX-License-Identifier: GPL-3.0-or-later
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from smooth_smd_toolkit import smd_pin_audit as a

ROOT = Path(__file__).resolve().parents[1]


def test_force_jump_formula(metric):
    ri, rj = a.radii(["O", "S"])
    x = np.array([[0.0, 0, 0], [ri + rj, 0, 0]])
    pair = a.audit_structure(["O", "S"], x)["pairs"][0]
    sig = [t.v for t in a.tensions(["O", "S"], x, "dma", order=0)]
    # d(cap height_i)/dd at external tangency = -r_j/(r_i+r_j).
    dA_in = np.array([2 * np.pi * ri * rj / (ri + rj)] * 2)
    expected = float(dA_in @ sig / 1000)
    assert (
        metric(
            "contact_jump_formula_kcal_mol_A",
            abs(pair["force_jump_kcal_mol_A"] - expected),
        )
        < 1e-15
    )
    assert abs(pair["force_jump_Eh_bohr"] - expected * a.B / a.KC) < 1e-15
    assert expected < 0 and pair["pinning_risk"]


def test_exposed_and_buried():
    sy, x = a.read_xyz(ROOT / "examples/sample_pinned_contact.xyz")
    exposed = a.audit_structure(sy, x)["pairs"][0]
    buried = a.audit_structure(sy + ["C"], np.vstack([x, x.mean(0)]))["pairs"][0]
    assert exposed["exposed"] and exposed["near"] and exposed["pinning_risk"]
    assert not buried["exposed"] and not buried["pinning_risk"]
    assert buried["third_sphere_clearance_A"] < 0


def test_contact_regression(reference):
    ref = reference("contacts")
    sy, x = a.read_xyz(ROOT / "examples/sample_pinned_contact.xyz")
    records = []
    for solvent in ["dma", "water", "toluene", "dmf"]:
        for symbols, coords in [(sy, x), (sy + ["C"], np.vstack([x, x.mean(0)]))]:
            got = a.audit_structure(symbols, coords, solvent)
            previous, values = ref[solvent + str(len(symbols))]
            assert [
                {k: v for k, v in p.items() if k != "classification"}
                for p in got["pairs"]
            ] == previous
            assert np.array_equal(
                [t.v for t in a.tensions(symbols, coords, solvent, order=0)], values
            )
            records.append(got)
    summary = a.summarize(records)
    previous = ref
    for label in ("exposed", "buried"):
        assert {k: summary[label][k] for k in previous[label]} == previous[label]


def test_audit_cli(tmp_path):
    xyz = ROOT / "examples/sample_pinned_contact.xyz"
    out = tmp_path / "audit.json"
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "smooth_smd_toolkit.smd_pin_audit",
        str(xyz),
        "-o",
        str(out),
    ]
    completed = subprocess.run(cmd, check=True, capture_output=True, text=True)
    assert not completed.stderr
    assert json.loads(out.read_text())["summary"]["exposed"]["near_count"] == 1


def test_multiple_tangency_and_positive_tol():
    o, si = [a.RAD[a.ELEMENTS.index(k) - 1] for k in ("O", "S")]
    c = a.radii(["C"])[0]
    x = [[0, 0, 0], [o + si, 0, 0], [o, c, 0]]
    with pytest.raises(ValueError, match="tol"):
        a.audit_structure(["O", "S", "C"], x, tol=0.0)
    record = a.audit_structure(["O", "S", "C"], x)
    pair = next(p for p in record["pairs"] if p["atoms_1based"] == [1, 2])
    assert pair["classification"] == "degenerate"
    assert a.summarize([record])["degenerate"]["near_count"] == 1


@pytest.mark.parametrize(
    "text",
    [
        "",
        "x\n",
        "0\ncomment",
        "2\ncomment\nH 0 0 0",
        "1\ncomment\nH 1 2",
        "1\ncomment\nO nan 0 0",
        "1\ncomment\nH 0 0 inf",
    ],
)
def test_malformed_xyz(tmp_path, text):
    p = tmp_path / "input.xyz"
    p.write_text(text)
    with pytest.raises(ValueError):
        a.read_xyz(p)


def test_trailing_blank_lines(tmp_path):
    p = tmp_path / "input.xyz"
    p.write_text("1\n\nHe 0 0 0\n\n")
    assert a.read_xyz(p)[0] == ["He"]


@pytest.mark.parametrize("order", [0, 1, 2])
def test_coincident_centres(order):
    with pytest.raises(ValueError, match="Coincident atom centres"):
        a.tensions(["C", "N"], np.zeros((2, 3)), "dma", order=order)


def test_all_contact_examples():
    paths = sorted((ROOT / "benchmarks" / "contact_geometries").glob("*.xyz"))
    assert len(paths) == 6
    for path in paths:
        s, x = a.read_xyz(path)
        assert a.audit_structure(s, x, "DMA") == a.audit_structure(
            s, x, "N,N-dimethylacetamide"
        )


def test_duplicate_paths_and_early_tolerance(monkeypatch):
    monkeypatch.chdir(ROOT)
    path = Path("examples/water.xyz")
    records = a.audit_files([path, path.resolve()])["structures"]
    assert [row["path"] for row in records] == [str(path)]
    with pytest.raises(ValueError, match="0.02"):
        a.audit_files("missing.xyz", tol=0.021)


def test_xyz_extra_columns_and_case(tmp_path):
    path = tmp_path / "atoms.xyz"
    path.write_text("2\ncomment\nCL 0 0 0 extra\nbr 4 0 0 3\n")
    assert a.read_xyz(path)[0] == ["Cl", "Br"]
    np.testing.assert_array_equal(a.radii([" CL "]), a.radii(["Cl"]))


def test_mixed_pair_order():
    x = [[0, 0, 0], [sum(a.radii(["O", "S"])), 0, 0]]
    pair = a.audit_structure(["o", "S"], x)["pairs"][0]
    assert pair["atoms_1based"] == [1, 2]
    assert pair["elements"] == ["O", "S"]
    assert pair["sigma_total_cal_mol_A2"] == [
        t.v for t in a.tensions(["O", "S"], x, "dma")
    ]


def test_helium_overlap_and_unknown_element():
    with pytest.raises(ValueError, match="Coincident"):
        a.tensions(["He", "He"], np.zeros((2, 3)), "dma")
    with pytest.raises(ValueError, match="Xx.*index 1"):
        a.radii(["He", "Xx"])


@pytest.mark.parametrize("gap,risk", [(0.05, False), (0.0005, True)])
def test_oxygen_pinning_requires_proximity(gap, risk):
    distance = sum(a.radii(["O", "O"])) + gap
    pair = a.audit_structure(["O", "O"], [[0, 0, 0], [distance, 0, 0]])["pairs"][0]
    assert pair["exposed"] and sum(pair["sigma_total_cal_mol_A2"]) < 0
    assert pair["pinning_risk"] is risk


def test_truncated_sideband():
    record = a.audit_structure(["O"], [[0, 0, 0]], max_gap=0.05)
    assert record["max_gap_A"] == 0.05
    with pytest.raises(ValueError, match="max_gap_A"):
        a.summarize([record])
