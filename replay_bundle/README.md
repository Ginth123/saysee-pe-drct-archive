# Re-evaluate saved PE features without re-extraction

Unpack the feature archive so that one directory contains `test/` and `metadata/`. The code in this directory requires Python with `numpy`, `torch`, `scikit-learn`, and `joblib`; it does not load the 9.68 GB PE encoder checkpoint or the original images.

Run the fixed weighted signed residual score on all 100,000 GenImage TEST images:

```bash
python rescore_saved_pe_features.py /mnt/pe_full_test_v25 --output /mnt/pe_full_test_v25/replay_scores.npz
```

The script verifies the manifest, predictor, extraction configuration, each 64-image feature shard, row order, and fixed real-only threshold before reporting metrics. For a quick integrity check while extraction is still running, use `--limit 128`; partial runs save scores but do not report official metrics.

The predictor and threshold are archived in `metadata/`. The first feature archive is incomplete. Wait until `backup_status.json` reports `"stage": "complete"` before running the full command.
