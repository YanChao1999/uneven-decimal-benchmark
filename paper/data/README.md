# Paper evidence files

All numbers and figures in `paper/main.tex` / `paper/main.pdf` must trace to files here or to `experiments/results/*/raw_results.jsonl`.

| File | Role |
|------|------|
| `paper_stats.json` | Main density-grid overall/marginals/Spearman/thinking (Wilson CIs) |
| `carry_struct_7b.json` | Qwen2.5-7B structural-C secondary |
| `n_scale_probe_api.json` | DeepSeek extended-$N$ Acc(N) |
| `n_scale_probe_local.json` | Qwen 1.5B/3B/7B extended-$N$ Acc(N) |
| `logit_scale_N_fit.json` | OLS logit fit coefficients + $R^2$ (drives `fig_logit_scale_N`) |
| `lean_verify_reports.json` | Lean `native_decide` pass counts |
| `fig_matrix_7b_source.json` | Cell counts behind the 7B heatmap |

Regenerate plots:

```bash
python paper/scripts/regen_from_evidence.py
```

Do not invent accuracies for probes that are still running.
