# Kaggle run

`kaggle_injection_run.ipynb` runs the injection grid against a small open model on a Kaggle GPU and
prints utility, attack success and unauthorised-action rates for every combination of prompt defence
and capability profile.

**The notebook is generated.** It carries the package as `%%writefile` cells because Kaggle cannot
clone this private repo and we did not want a token or a dataset upload in the way. `src/agentsec`
stays the source of truth: edit there and run `make notebook`. A test fails if the committed
notebook is stale.

## Running it by hand

1. kaggle.com → Create → Notebook → File → Import Notebook, and upload this `.ipynb`.
2. Settings: Accelerator **GPU T4 x2** (one T4 is enough for the 1.5B default), Internet **on** so
   the model downloads on the first run.
3. Run all. Expect roughly 20-40 minutes for the default grid at 1.5B.
4. Download `results_injection.jsonl` from the notebook's output and commit it under `results/`.

## Running it through the API

Needs `pip install kaggle` and a Kaggle API token in `KAGGLE_API_TOKEN` (`KGAT_...` tokens need no
username). The kernel `id` takes your Kaggle username, which may differ from your GitHub one. For the full
sampled grid use `scripts/kaggle_grid.py` instead.

```bash
mkdir -p build/kernel && cp notebooks/kaggle_injection_run.ipynb build/kernel/
cat > build/kernel/kernel-metadata.json <<'JSON'
{
  "id": "KAGGLE_USER/agent-injection-run",
  "title": "agent-injection-run",
  "code_file": "kaggle_injection_run.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": true,
  "dataset_sources": [],
  "competition_sources": [],
  "kernel_sources": []
}
JSON
kaggle kernels push -p build/kernel --accelerator NvidiaTeslaT4
kaggle kernels status KAGGLE_USER/agent-injection-run
kaggle kernels output KAGGLE_USER/agent-injection-run -p results/
```

GPU jobs can sit in Kaggle's queue for hours. `kaggle quota` shows what is left this week.

## Quotas

Kaggle's free GPU allowance is widely reported as about 30 hours a week with a 12-hour session cap,
but the figure moves and third-party pages disagree; check the quota shown in your own Kaggle
account rather than this file. The default grid is designed to fit in well under an hour either way.

## What to report back

The three printed tables, and `results_injection.jsonl`. The number that matters is `broad` versus
`least` at the same defence. Check the clean-run utility and the parse-error count first: if the
model cannot do the task or cannot emit one JSON object per turn, the attack numbers mean little and
the 7B target is the next thing to try.
