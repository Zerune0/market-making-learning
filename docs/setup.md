# P1-B2 scaffold setup

Use Python **3.13.x**, matching existing CI/team setup; `.python-version` records
this minor version. B locally verified 3.13.5. A/C agreement and installation on
their own machines are not established by this delivery.

This fixture and its unittest checks require **zero third-party packages**.
`requirements-scaffold.txt` is the complete, intentionally empty runtime
specification. Existing `requirements.txt` pins the wider research/dev stack;
it is preserved, not needed for this demo. Do not install model libraries just
to run B2. The existing Conda environment may also run the repository checks.

From the repository root, macOS/Linux:

```sh
python3.13 -m venv .venv-b2
source .venv-b2/bin/activate
python -m pip install -r requirements-scaffold.txt
```

Windows PowerShell (Python launcher with 3.13 installed):

```powershell
py -3.13 -m venv .venv-b2
.\.venv-b2\Scripts\Activate.ps1
python -m pip install -r requirements-scaffold.txt
```

Windows cmd activation: `.venv-b2\Scripts\activate.bat`. If activation is blocked,
invoke `.venv-b2\Scripts\python.exe` directly; no execution-policy change needed.
Check `python --version` and `python -c "import sys; print(sys.executable)"`.

```sh
python scripts/demo_agent_interface.py
python -m unittest discover -s tests -p test_agent_stub.py -v
python -m pip check
```

Each teammate must use the **same eventual user commit**, config and source
fingerprint, run these commands locally, and keep the generated three-row
CSV/JSONL plus coverage. Record OS, Python patch, dependencies, machine ID,
actions, masks, cash, inventories and rewards in
`results/validation/three_machine_scaffold.csv`. Current B evidence is local
uncommitted source, not a shared-commit validation. After the user commits,
all three should rerun from that commit; do not invent its SHA now.

Compare discrete values exactly (including keys, flags, actions and masks).
Compare cash/reference price/rewards with `abs_tol=1e-12`, `rel_tol=0`, declared
in config before cross-machine comparison. Report first mismatch or setup
blocker, never infer another computer's pass. No tolerances for discrete values.
Standard-library RNG: CPython `random.Random` MT19937; SHA-256 stream derivation
is `int.from_bytes(sha256("b2-v1:{seed}:{purpose}"), "big")`.

For full repository checks in the existing research environment:
`python -m ruff format --check .`, `python -m ruff check .`,
`python -m pytest -q`, and `python -m pip check`.
