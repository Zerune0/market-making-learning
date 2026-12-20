# P1-B2 scaffold setup

Use Python **3.13.x**, matching existing CI/team setup; `.python-version` records
this minor version. B reran the shared fixture on 3.13.18. A/C agreement and installation on
their own machines are not established by this delivery.

This fixture and its core unittest checks require **zero third-party packages**.
The C planner compatibility check uses the existing research environment with
NumPy; it is explicitly skipped if NumPy is absent, so a core-only run must not
be reported as a C compatibility pass.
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

Each teammate must use the **same shared revision**, config and source
fingerprint, run these commands locally, and keep the generated three-row
CSV/JSONL plus coverage. Record OS, Python patch, dependencies, machine ID,
actions, masks, cash, inventories and rewards in
`results/validation/three_machine_scaffold.csv`. The common B2 baseline is `f215fe5ade6f0ca2ba42b6711b1e92b9015a5eb9` (PR #86).
The B Mac replay on Dec 20 matched all three saved outputs. A and C still need
to run that revision with the same settings. For later revisions record a new
set of results to keep versions separate.

Compare discrete values exactly (including keys, flags, actions and masks).
Compare cash/reference price/rewards with `abs_tol=1e-12`, `rel_tol=0`, declared
in config before cross-machine comparison. Report first mismatch or setup
blocker, never infer another computer's pass. No tolerances for discrete values.
C compatibility/full checks verified in existing qfc-research: Python 3.13.18,
NumPy 2.5.4, pytest 9.2.0, Ruff 0.17.4. Do not install numerical libraries into
the minimal fixture environment just for the demo.

Standard-library RNG: CPython `random.Random` MT19937; SHA-256 stream derivation
is `int.from_bytes(sha256("b2-a2-v2:{seed}:{purpose}"), "big")`.

For full repository checks in the existing research environment:
`python -m ruff format --check .`, `python -m ruff check .`,
`python -m pytest -q`, and `python -m pip check`.

## A2 review correction validation

The shared baseline includes A2, the C reference and the merged B2 stub.
In the research environment, run the main tests and the reference self-tests separately.

```sh
python -m pytest -q
python -m pytest docs/design/planner_reference.py -q
python -m ruff check .
python -m ruff format --check .
```

The first suite includes B2 consuming A2 examples and C consuming B2 packets
from both dealer identities. The second runs C's reference self-tests.
The machine CSV retains earlier local evidence for provenance. Compare only rows with a matching shared commit and configuration.
The original arithmetic remains a fixed-ID-0 regression check; random policy
quotes can legitimately change ledger values while the forced event schedule
stays fixed. No across-machine pass is implied.
