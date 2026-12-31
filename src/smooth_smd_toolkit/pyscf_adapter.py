# SPDX-License-Identifier: GPL-3.0-or-later
"""Smooth-CDS for PySCF SMD calculations."""

import importlib
from copy import copy
from threading import RLock

import numpy as np

from .smd_parameters import radii, resolve_solvent
from .smooth_cds import evaluate
from .smooth_cds_core import KC, B, validate_geometry, validate_grid

ROTATIONS = np.array(
    [
        [
            [-0.8586694929958917, 0.4707289457086202, -0.20273372060471082],
            [0.07591318203148961, -0.27438323488469607, -0.9586193348811943],
            [-0.5068766029242541, -0.8385273400946808, 0.19986998104194498],
        ],
        [
            [0.9300838109111189, 0.22817291157213837, 0.2878909986535586],
            [0.3401601272252315, -0.23906838575018635, -0.9094709422411001],
            [-0.1386909965612926, 0.943813238601522, -0.29996896191663286],
        ],
        [
            [0.5703527922913489, 0.4518587467314868, -0.6859455993937938],
            [-0.6298969221862425, -0.2953710863467996, -0.7183215079409845],
            [-0.5271883531962366, 0.841771699662421, 0.11615870996907024],
        ],
    ]
)
_LOCK = RLock()


class RotationalCovarianceError(RuntimeError):
    """Rotation changed the energy or derivatives beyond tolerance."""

    def __init__(self, report):
        self.report = report
        covariance = ""
        if report["covariance_tolerance"] is not None:
            covariance = (
                f"covariance {report['worst_covariance_F_Eh_bohr']:.6g} "
                f"(limit {report['covariance_tolerance']:.6g}), "
            )
        super().__init__(
            f"Rotation check failed: RMS {report['worst_rot_rms']:.6g} "
            f"(limit {report['rms_tolerance']:.6g}), {covariance}energy/gradient/Hessian errors "
            f"{report['max_energy_Eh']:.6g}, {report['max_gradient_Eh_bohr']:.6g}, "
            f"{report['max_hessian_Eh_bohr2']:.6g} (limits {report['finite_tolerances']}). Increase ng or zeta if needed"
        )


def rotation_diagnostics(evaluator, coords_bohr, rotations=ROTATIONS, *, base=None):
    """Check infinitesimal rotational covariance and finite changes of orientation."""
    if len(rotations) == 0:
        raise ValueError("Provide at least one rotation")
    x = np.asarray(coords_bohr)
    centered = x - x.mean(0)
    e, g, h = evaluator(x) if base is None else base

    def _rotational_covariance_residual(geometry, gradient, hessian):
        modes = np.column_stack(
            [np.cross(w, geometry - geometry.mean(0)).ravel() for w in np.eye(3)]
        )
        gradient_modes = np.column_stack(
            [np.cross(w, gradient).ravel() for w in np.eye(3)]
        )
        residual = hessian @ modes - gradient_modes
        return float(np.linalg.norm(residual)), float(
            np.linalg.norm(residual.reshape(-1, 9), axis=1).max()
        )

    frob, max_atom = _rotational_covariance_residual(x, g, h)
    errors = []
    for q in rotations:
        xr = centered @ q.T + x.mean(0)
        er, gr, hr = evaluator(xr)
        block = np.kron(np.eye(len(x)), q)
        frob_q, max_atom_q = _rotational_covariance_residual(xr, gr, hr)
        errors.append(
            {
                "energy_Eh": float(abs(er - e)),
                "gradient_Eh_bohr": float(np.max(abs(gr - g @ q.T))),
                "hessian_Eh_bohr2": float(np.max(abs(hr - block @ h @ block.T))),
                "covariance_F_Eh_bohr": frob_q,
                "rot_rms": frob_q / np.sqrt(x.size),
                "atom_residual_Eh_bohr": max_atom_q,
            }
        )
    result = {
        "covariance_F_Eh_bohr": frob,
        "rot_rms": frob / np.sqrt(x.size),
        "max_atom_Eh_bohr": max_atom,
        "orientation_errors": errors,
    }
    result.update({"max_" + key: max(row[key] for row in errors) for key in errors[0]})
    result["max_energy_kcal_mol"] = result["max_energy_Eh"] * KC
    return result


def _validate_tolerances(rms_tolerance, covariance_tolerance, finite_tolerances):
    def positive(value):
        return (
            isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, bool)
            and np.isfinite(value)
            and value > 0
        )

    if not positive(rms_tolerance):
        raise ValueError("RMS tolerance must be finite and positive")
    if covariance_tolerance is not None and not positive(covariance_tolerance):
        raise ValueError("Covariance tolerance must be finite and positive")
    limits = np.asarray(finite_tolerances)
    if limits.shape != (3,) or not all(positive(v) for v in limits):
        raise ValueError(
            "Provide three finite positive rotation tolerances for energy, gradient and Hessian"
        )
    return limits.astype(float)


def _preflight(
    symbols,
    coords_bohr,
    options,
    rms_tolerance=5e-6,
    covariance_tolerance=None,
    finite_tolerances=(1e-6, 1e-5, 1e-5),
):
    limits = _validate_tolerances(
        rms_tolerance, covariance_tolerance, finite_tolerances
    )

    def evaluator(x):
        return evaluate(symbols, x, **options)

    base = evaluator(coords_bohr)
    report = rotation_diagnostics(evaluator, coords_bohr, base=base)
    metrics = [
        report["max_" + key]
        for key in ("energy_Eh", "gradient_Eh_bohr", "hessian_Eh_bohr2")
    ]
    worst_covariance = max(
        report["covariance_F_Eh_bohr"], report["max_covariance_F_Eh_bohr"]
    )
    worst_rot_rms = max(report["rot_rms"], report["max_rot_rms"])
    report.update(
        worst_rot_rms=float(worst_rot_rms),
        rms_tolerance=float(rms_tolerance),
        covariance_tolerance=covariance_tolerance,
        worst_covariance_F_Eh_bohr=float(worst_covariance),
        passed=bool(
            worst_rot_rms < rms_tolerance
            and np.all(metrics < limits)
            and (
                covariance_tolerance is None or worst_covariance < covariance_tolerance
            )
        ),
        finite_tolerances=limits.tolist(),
        kind=options["kind"],
        zeta_A=float(options["zeta"]),
        ng=int(options["ng"]),
    )
    return report, base


def rotational_preflight(
    symbols,
    coords_bohr,
    *,
    solvent="N,N-dimethylacetamide",
    kind="gaussian",
    zeta=0.10,
    ng=5810,
    rms_tolerance=5e-6,
    covariance_tolerance=None,
    finite_tolerances=(1e-6, 1e-5, 1e-5),
):
    options = {"solvent": solvent, "kind": kind, "zeta": zeta, "ng": ng}
    return _preflight(
        symbols,
        coords_bohr,
        options,
        rms_tolerance,
        covariance_tolerance,
        finite_tolerances,
    )[0]


def _geometry(obj):
    symbols = []
    for i in range(obj.mol.natm):
        label = obj.mol.atom_symbol(i)
        if (
            label.upper() in ("X", "0")
            or label.lower().startswith(("ghost", "x-"))
            or (hasattr(obj.mol, "atom_charge") and obj.mol.atom_charge(i) == 0)
        ):
            raise ValueError(
                f"Remove ghost atom {label!r} at index {i}; Smooth-CDS requires physical atoms"
            )
        symbols.append(obj.mol.atom_pure_symbol(i))
    return tuple(symbols), obj.mol.atom_coords()


def _validate_descriptors(obj):
    if getattr(obj, "solvent_descriptors", None) is not None:
        raise ValueError(
            "Select a named SMD solvent; custom solvent descriptors are not accepted"
        )


def _evaluate_object(obj, order):
    _validate_descriptors(obj)
    symbols, x = _geometry(obj)
    options = dict(
        solvent=resolve_solvent(obj.solvent), **obj._smooth_smd_toolkit_options
    )
    limits = obj._smooth_smd_toolkit_limits
    key = (symbols, x.tobytes(), tuple(options.items()), *limits)
    cached = obj._smooth_smd_toolkit_cache
    if cached is not None and cached[0] == key:
        e, g, h = cached[1]
    elif obj._smooth_smd_toolkit_check_each_geometry:
        report, result = _preflight(symbols, x, options, *limits)
        if not report["passed"]:
            raise RotationalCovarianceError(report)
        obj._smooth_smd_toolkit_preflight = report
        obj._smooth_smd_toolkit_cache = key, result
        e, g, h = result
    else:
        return evaluate(symbols, x, order=order, **options)
    if order == 0:
        return e
    if order == 1:
        return e, g.copy()
    return e, g.copy(), h.copy()


class _SmoothSolvent:
    def get_cds(self):
        return _evaluate_object(self, 0)

    def __setstate__(self, state):
        self.__dict__.update(state)
        with _LOCK:
            _install_hooks(_prepare_hooks(self._smooth_smd_toolkit_backend))


def _solvent_class(gpu):
    module = ".pyscf_gpu_solvent" if gpu else ".pyscf_cpu_solvent"
    return importlib.import_module(module, __package__).SmoothSMD


def _prepare_hooks(gpu):
    hooks = []
    prefixes = ["pyscf.solvent"] + (["gpu4pyscf.solvent"] if gpu else [])
    for prefix in prefixes:
        for suffix, name, order in [
            (".smd", "get_cds_legacy", 1),
            (".grad.smd", "get_cds", 1),
            (".hessian.smd", "get_cds", 2),
        ]:
            module = importlib.import_module(prefix + suffix)
            original = getattr(module, name, None)
            if not callable(original):
                raise RuntimeError(  # noqa: TRY004
                    f"Incompatible PySCF SMD API: {prefix + suffix}.{name} not found"
                )
            if getattr(original, "_smooth_smd_toolkit_dispatch", False):
                continue

            def dispatch(
                smdobj,
                *args,
                _original=original,
                _order=order,
                _suffix=suffix,
                **kwargs,
            ):
                if not isinstance(smdobj, _SmoothSolvent):
                    return _original(smdobj, *args, **kwargs)
                result = _evaluate_object(smdobj, _order)
                if _suffix == ".smd":
                    return result
                if _order == 1:
                    return result[1]
                n = smdobj.mol.natm
                return result[2].reshape(n, 3, n, 3).transpose(0, 2, 1, 3)

            dispatch._smooth_smd_toolkit_dispatch = True
            hooks.append((module, name, original, dispatch))

        owner = importlib.import_module(prefix + "._attach_solvent").SCFWithSolvent
        if "as_scanner" not in owner.__dict__:

            def as_scanner(self, *args, _owner=owner, **kwargs):
                scanner = super(_owner, self).as_scanner(*args, **kwargs)
                if scanner is not self and isinstance(
                    self.with_solvent, _SmoothSolvent
                ):
                    scanner.with_solvent = copy(self.with_solvent)
                    scanner.with_solvent._smooth_smd_toolkit_options = dict(
                        self.with_solvent._smooth_smd_toolkit_options
                    )
                return scanner

            as_scanner._smooth_smd_toolkit_dispatch = True
            hooks.append((owner, "as_scanner", None, as_scanner))
        elif not getattr(owner.as_scanner, "_smooth_smd_toolkit_dispatch", False):
            raise RuntimeError(f"Unsupported SMD scanner API: {prefix}")
    return hooks


def _install_hooks(hooks):
    changed = []
    try:
        for owner, name, original, replacement in hooks:
            setattr(owner, name, replacement)
            changed.append((owner, name, original))
    except BaseException:
        for owner, name, original in reversed(changed):
            if original is None:
                delattr(owner, name)
            else:
                setattr(owner, name, original)
        raise


def attach_smooth_cds(
    target,
    *,
    kind="gaussian",
    zeta=0.10,
    ng=5810,
    rms_tolerance=5e-6,
    covariance_tolerance=None,
    finite_tolerances=(1e-6, 1e-5, 1e-5),
    check_rotation_on_attach=True,
    check_each_geometry=False,
):
    """Attach Smooth-CDS in place and check the initial orientation by default."""
    finite = _validate_tolerances(
        rms_tolerance, covariance_tolerance, finite_tolerances
    )
    limits = rms_tolerance, covariance_tolerance, tuple(finite)
    try:
        cpu_smd = importlib.import_module("pyscf.solvent.smd")
    except ImportError as exc:
        raise ImportError(
            "PySCF adapter requires the optional 'pyscf' extra: pip install \"smooth-smd-toolkit[pyscf]\""
        ) from exc
    obj = getattr(target, "with_solvent", target)
    if obj is None:
        raise ValueError("Attach an SMD solvent object before Smooth-CDS")
    gpu = any(c.__module__.startswith("gpu4pyscf") for c in type(obj).__mro__)
    expected = (
        importlib.import_module("gpu4pyscf.solvent.smd").SMD if gpu else cpu_smd.SMD
    )
    if not isinstance(obj, expected):
        raise TypeError("Expected an SMD instance or a mean-field object with SMD")
    _validate_descriptors(obj)
    options = {"kind": kind, "zeta": zeta, "ng": ng}
    validate_grid(ng)
    symbols, x = _geometry(obj)
    validate_geometry(x * B, radii(symbols), zeta, kind, 0)
    solvent = resolve_solvent(obj.solvent)
    report = cache = None
    if check_rotation_on_attach:
        all_options = dict(solvent=solvent, **options)
        report, result = _preflight(symbols, x, all_options, *limits)
        if not report["passed"]:
            raise RotationalCovarianceError(report)
        cache = ((symbols, x.tobytes(), tuple(all_options.items()), *limits), result)

    cls = _solvent_class(gpu)
    if type(obj) not in (expected, cls):
        raise TypeError("Smooth-CDS requires the backend's standard SMD solvent class")
    with _LOCK:
        hooks = _prepare_hooks(gpu)
        old_class, old_state = type(obj), obj.__dict__.copy()
        new_state = {
            "_smooth_smd_toolkit_options": options,
            "_smooth_smd_toolkit_limits": limits,
            "_smooth_smd_toolkit_preflight": report,
            "_smooth_smd_toolkit_cache": cache,
            "_smooth_smd_toolkit_check_each_geometry": bool(check_each_geometry),
            "_smooth_smd_toolkit_backend": gpu,
        }
        try:
            obj.solvent = solvent
            obj.__class__ = cls
            obj.__dict__.update(
                new_state, _keys=set(obj._keys) | new_state.keys(), e_cds=None
            )
            _install_hooks(hooks)
        except BaseException:
            obj.__class__ = old_class
            obj.__dict__.clear()
            obj.__dict__.update(old_state)
            raise
    return target
