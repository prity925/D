# Silent Failure of a Bounded Agent in a Changing Environment

A computational study of how a bounded agent — one that can never read the true state
of its environment — loses the ability to act, and why that loss is invisible from the
inside.

## What this is

A two-system agent-based model: a 20×20 field whose cells mutate asymmetrically, and
one agent that estimates the mutation rate from limited probes. The agent's defusal
cost is `d1 = 0.5 · N · b3² / b4`, and failure is defined as the moment that cost
crosses a threshold.

Main result: the agent's estimate of the mutation rate runs **3.4–4.0× too high
regardless of sampling rate**. The bias is structural, not statistical — more probing
reduces noise, not error. Failure is therefore a first-passage event rather than a
probability.

Full technical report available on request.

## Roles and acknowledgments

- **Research question, model design, theoretical framing, mechanism corrections, experimental design, analysis, and writing:** Xiong Siqi
- **Initial code framework:** an early version of the simulation code was implemented with the assistance of @Noah0932; the author subsequently revised and rewrote the core mechanisms.

The author thanks @Noah0932 for the early implementation assistance. This work is single-authored; all mechanisms, experiments, analyses, and conclusions are the author's responsibility.

The independence statement submitted with my university applications refers to the research itself — the question, the model, the experiments, and the interpretation — not to every line of code. This paragraph is kept to make that split visible rather than implicit.

## Structure

```
simulation/    core model
scripts/       parameter-scan scripts (scan_ttf.py, scan_b4.py)
app.py         interactive Streamlit interface
```

## Reproducing

```bash
pip install -r requirements.txt
python scripts/scan_ttf.py --out ttf.csv
python scripts/scan_b4.py --out b4.csv
streamlit run app.py
```

The same seed produces identical results across independent runs.

## License

MIT

## Documents and data

- `docs/` — current reports and working documents. `双机制报告.md` is the main report, `单机制报告.md` the historical single-mechanism version, `逻辑推导网.md` the dependency map (which claim rests on which data), `机制说明.md` the model mechanics, `研究策略手册.md` the research-practice handbook.
- `data/` — canonical copies of datasets with provenance; `docs/DATA_REGISTRY.md` registers each run (Run ID, times, parameters, commit, sample counts, key results, and which documents use it).
- `scripts/analysis/` — local Node analysis scripts (bootstrap intervals, distribution comparison).
