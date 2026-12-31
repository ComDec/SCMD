# Contributing

Open issues or pull requests at https://github.com/ComDec/SCMD.

## Development setup

```bash
git clone https://github.com/ComDec/SCMD.git
cd SCMD
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"        # or ".[dev,pyscf]" for live PySCF tests
pytest -v
python benchmarks/run_benchmarks.py
```

## License rules

- Keep module-load and numerical-core imports in the Apache-2.0 (`__init__.py`, `smooth_cds_core.py`, `_lebedev.py`) and MIT (`equilibrium_kinetics.py`, `inv_refute.py`) modules free of GPL imports (`smd_parameters`, `smooth_cds`, `smd_pin_audit`, `pyscf_adapter`, `cli`, or `gpu4pyscf`). Only CLI entry-point helpers may import `cli.py` lazily when invoked as a script.
- Include an SPDX license header on new Python files.
