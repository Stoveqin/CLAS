# Contributing

## Setting up

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e ".[dev]"

pytest -q                     # must pass before you start
python tools/audit_prompts.py # prompt libraries must be consistent
```

Nothing in the test suite needs an API key, a GPU or a SAM 3 checkpoint. If it
does, that is a bug — the segmentation backend has a deterministic stub and the
judge is exercised through a fake client precisely so that a fresh clone can be
verified offline.

## Adding an anomaly type

1. Add the entry to the prompt library, with all three fields:

   ```json
   {
     "type": "almonds_missing",
     "anomaly_desc": "A breakfast box in which ... contains no almonds at all.",
     "prompts": ["Remove only all the almonds ...; do not add oatmeal ..."]
   }
   ```

   `anomaly_desc` is an **objective description of the resulting scene**, not a
   command. `prompts` are **imperative instructions**. Swapping the two is the
   most common error and it quietly degrades the judge, because the judge would
   be asked to verify a command instead of a state.

2. Include a negative constraint in the prompt. Without one the `noneg` ablation
   arm is identical to the full arm and silently measures nothing;
   `tools/audit_prompts.py` warns about exactly this.

3. Map the type to a constraint family in
   `clas/prompts/data/constraint_map.json`.

4. Map the type to a mask strategy in
   `clas/masking/data/strategy_map.json`.

5. Add a test in `tests/test_prompts.py` asserting the mapping.

6. Run `python tools/audit_prompts.py` and `pytest -q`.

## Adding a scene

Same as above, plus a normal-variation hint in
`clas/generation/prompts.py` (`LOCO_VARIATIONS` or `VIDAD_VARIATIONS`). The hint
is what stops the normal branch from producing a logical violation: without a
scene-specific entry it falls back to a generic sentence, which works but is
noticeably weaker.

## Adding a mask rule

If a new scene needs a structural prior, add a function to
`clas/masking/prior_rules.py` and register it in `SRS_RULES` in
`clas/masking/builder.py`, then reference it by name from the strategy map:

```json
{"strategy": "SRS", "objects": [], "rule": "my_rule"}
```

Keep the rule a pure function of a `StrategyContext`: the segmenter, thresholds
and caches come in as configuration, so the rule itself stays geometry and stays
testable with `ConstantSegmenter`.

## Style

* Type hints on public functions; `from __future__ import annotations` at the
  top.
* Docstrings explain *why*, not *what*. `# remove the parts` adds nothing;
  `# fill before subtracting, or the hull paints the parts back in` is.
* No credentials in code or configs. Keys come from the environment through
  `EditAPIConfig` / `JudgeConfig`.
* Prefer extending a data file (strategy map, constraint map, prompt library)
  over adding a branch to a dispatcher.

## Tests

Every bug fix gets a regression test. Two cases that motivated this:

* `test_bag_minus_parts_subtracts_the_parts` — catches the hull-fill ordering bug,
  which produces a plausible-looking mask that is exactly wrong.
* `test_judge_fails_when_a_negative_criterion_is_true` — catches a criterion
  polarity inversion, which would inflate every reported pass rate.

## Commits

Conventional prefixes (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`), one
logical change per commit, and the test that covers it in the same commit.
