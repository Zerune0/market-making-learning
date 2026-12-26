# P2-B2 · restart an A1 rollout

Use the pinned Python environment. Generate the [comparison table](../../results/validation/resume_comparison.csv)
or keep one two-episode run in a local database.

```sh
python scripts/demo_resume.py
python scripts/demo_resume.py --db results/local/random.db --case random --stop-after 25
python scripts/demo_resume.py --db results/local/random.db --case random --resume
python -m pytest -q tests/test_checkpoints.py
```

The two database commands use the base environment, seed 20261221, two
50-step episodes and a checkpoint every 10 joint steps. The stop position
counts completed steps from the start of the run. A deliberate stop also
commits at the requested position. The first command with a database prints
25 rows and no summary. The second prints 100 rows and two summaries.
A completed restart returns the same stored history. Use a new path for
a fresh attempt. Keep journals private because they contain simulator state.

## What is durable

One SQLite transaction stores each block of raw joint steps, any final
summary on its terminal row, and the matching restart record. Sequence
numbers start at one. For a committed count N and horizon H, divmod(N, H)
gives the zero-based next episode and offset. The journal also saves the
hash chain over both columns, run ID, master seed, mode, environment class,
configuration and frozen-policy hashes, agent settings, episode budget,
format version, source digest and Python patch version.

The restart record includes cash, inventories, price, remaining time,
all four market RNG states and draw counts, both baseline dealer IDs and
their three private RNG states each, plus cumulative state/action visits.
Only the current episode prefix is read back to form a new summary. At a
boundary the market receives its next episode's seeds and the agents keep
their streams. A previous audit packet has no effect on future events.
Logging and snapshots stay outside the learner API.

## Recovery

Use one writer. Reopen the same database with explicit resume and identical
settings. SQLite rolls back the unfinished block after an exception or crash.
Repeat work since the last committed offset. Read authoritative history via
`journal.history()`. The episode generator yields newly finished episodes only.
Keep the database and SQLite sidecars together. Never append partial JSONL
exports to a new attempt. Regenerate them from committed history.

A missing snapshot, incompatible settings, changed source or Python version,
damaged history, gaps or unreadable database stops the run. Preserve the
failed files for diagnosis. Restore a known-good backup or begin a separately
identified attempt at a fresh path. No checkpoint exists before the first
commit. Checksums detect accidental corruption. Use only trusted local files.

The comparison covers both policies on the three-step tape and the sampled
market, including halfway, terminal and next-episode cuts. Raw rows and
summaries must match exactly under canonical JSON. Tests also exercise
repeated restarts and a simulated mid-transaction failure. Future learners
must supply their own complete policy, optimizer, schedule and RNG snapshots
and add their implementation to the source digest before using this path.

## Independent end-to-end check

Run `python -m pytest -q tests/test_checkpoints.py -k cli_restart` to
check the command-line workflow for both fixed and random policies. Each
case starts a fresh Python process, stops after step 25 and resumes in
a second process. The test compares the saved prefix and all 100 final
transitions against an uninterrupted B1 run with checkpointing disabled.
Only steps 50 and 100 have summaries, counting joint steps from one.
