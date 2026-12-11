# PE blur-to-clear evaluation on DRCT-2M

This repository archives a reproducible PE evaluation on the [official DRCT-2M dataset](https://modelscope.cn/datasets/BokingChen/DRCT-2M/files). It keeps the original idea: four Gaussian-blur transitions are encoded with PE-Core-G14-448, and a two-affine-layer predictor estimates each clearer state from blurred states. The detector scores prediction residuals. This is a PE transfer experiment on DRCT-2M, not an implementation of the DRCT paper's reconstruction training method.

## Evaluation protocol

- Test population: the official `val2017` split, with the same 5,000 [COCO](https://cocodataset.org/#download) real images paired by image ID to 5,000 generated images from each of 16 DRCT generator types.
- Original image files and formats are retained. No JPEG95 conversion is used in the primary results.
- The archived PE encoder, blur trajectory, five-crop preprocessing, two-layer predictor, and original four-stage signed weights define the fixed transfer baseline.
- A separate threshold is calibrated from 4,096 disjoint COCO `train2017` genuine images. The published report distinguishes this from the original fixed threshold.
- A development branch fits only four residual aggregation weights from a small, disjoint DRCT `train2017` sample. Its `val2017` result is reported separately, with the two inspected pilot generators identified as developmental.
- AUROC, AP, Acc, bAcc, real false-positive rate, and generated-image recall are computed for every generator. Each comparison contains equal numbers of real and generated images, so Acc equals bAcc.

See [DRCT_PROTOCOL.md](DRCT_PROTOCOL.md) for the exact source revisions, SHA256 identities, data splits, and audit rules. See [DRCT_RESULTS.md](DRCT_RESULTS.md) for the completed and independently verified metrics when the full evaluation is finished.

## Reuse saved PE features

The GitHub Release contains one `pe_drct_v1_<group>_features.tar` per completed group plus a corresponding `.tar.json` SHA256 receipt. Each tar holds SHA-pinned image metadata and 64-image PE trajectory shards with their own checksums. The release also contains the archived two-layer predictor package and fixed score selection. Download and verify the release assets, then extract the tar files into a `drct_v1` work directory. With the release model files in a local `metadata` directory, run `python replay_drct_release.py --root drct_v1 --metadata metadata --output replay_zero_shot.json` to reproduce the fixed-score results without running the PE encoder or downloading the raw images. Add `--coco-threshold coco_realonly_threshold.json` for the separately calibrated threshold. The image files are required only for a fresh extraction or a full raw-image audit.

Raw COCO and DRCT images are **not** redistributed here. Obtain them from the original sources when needed: [COCO downloads](https://cocodataset.org/#download), [DRCT-2M dataset](https://modelscope.cn/datasets/BokingChen/DRCT-2M/files), and [DRCT code](https://github.com/beibuwandeluori/DRCT). Cite [Chen et al., ICML 2024](https://proceedings.mlr.press/v235/chen24ay.html) when using DRCT-2M.
