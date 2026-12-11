# PE blur-to-clear evaluation on DRCT-2M

## Scope

This project evaluates the existing PE blur-to-clear detector on the **DRCT-2M dataset**. It does not replace the detector with the DRCT paper's diffusion reconstruction or contrastive training method. The test population follows the official `val2017` split: 5,000 MSCOCO real images versus 5,000 `val2017` images from each of the 16 DRCT-2M generator types. The official code enumerates indices 1–16 and uses all `val2017` images for testing. The PE predictor was trained earlier on GenImage genuine images, so the fixed-predictor result is a **cross-dataset transfer evaluation**, not a reproduction of DRCT's own detector training.

Sources: [DRCT official code](https://github.com/beibuwandeluori/DRCT), [DRCT-2M official dataset](https://modelscope.cn/datasets/BokingChen/DRCT-2M/files), [COCO 2017 downloads](https://cocodataset.org/#download), [DRCT paper](https://proceedings.mlr.press/v235/chen24ay.html).

## Locked detector

- PE-Core-G14-448 checkpoint SHA256: `516a20fb30394cc8080344c32d7e49e0e575cf2c6d141977207bf94b3bec192f`.
- Archived real-only two-affine-layer predictor SHA256: `04aec9670ac7a5a40a8fcc9440e50b39783454a79d0c56d315d835ca38ac6e21`.
- Archived signed-score weights and GenImage genuine-only threshold selection SHA256: `52bf1924b052f173169cbce00d56af2d4b8f84884888c552c48ba571eb5a43f5`.
- Original pixels, native-resolution five 448×448 crops, four sequential Gaussian steps at sigma 0.8, FP32 blur and unit normalization, FP16 PE image encoder, no TF32.
- Physical feature order is original → most blurred. Prediction order is most blurred → original. The same four prediction residuals are real-calibrated, kept signed, and averaged with weights `[1, 1, 2, 1]`.
- Primary zero-shot threshold `1.2172161479481725` was fixed using genuine GenImage training images before DRCT test data. No DRCT fake training labels are used to choose it.
- A second, explicitly separate domain-calibrated result uses a fixed 7% real-only order-statistic threshold from 4,096 deterministic COCO `train2017` photos. These are disjoint from the `val2017` test set; the PE encoder, predictor, calibration transform, and score weights remain fixed.

## Data and metrics

- DRCT-2M repository revision: `ba2d7a24fa10a4731ffdc0dcea1ed99bcefc5ec9`. Official Git LFS SHA256 and byte count are checked for each archive before extracting only `val2017` entries.
- COCO `val2017.zip` SHA256: `4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05`. The SJTU mirror is accepted only after matching this checksum. For genuine-only calibration, only 4,096 selected members are fetched by byte-range requests from the [official COCO `train2017.zip`](http://images.cocodataset.org/zips/train2017.zip), whose published full-archive size is 19,336,861,798 bytes. Each selected ZIP member is checked against its central-directory CRC32 and recorded with an image SHA256. The full 19GB archive is not downloaded or claimed to be SHA-verified. See [COCO archive checksums in TensorFlow Datasets](https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/url_checksums/coco_captions.txt).
- Each extracted image is recorded with source ID, SHA256, native dimensions, original format, group ID, and label. A single real feature set is reused for all 16 balanced generator comparisons.
- Report AUROC, AP, Acc, bAcc, real false-positive rate, and fake recall per generator. Positive class is generated. The macro average is the unweighted mean of 16 balanced comparisons. Because each comparison has 5,000 real and 5,000 generated images, Acc equals bAcc within each generator.
- Do not choose a threshold by maximizing test Acc or bAcc. Report zero-shot and independent real-only calibration separately. A format- or size-matched robustness diagnostic, if added, is labeled separately from the official original-format task.

## Architecture-preserving development branch

The zero-shot and real-only threshold reports above remain the fixed baseline. A separate development branch uses the official `train2017` portion of DRCT-2M to fit only the four weights that aggregate the same blur-to-clear prediction residuals. The frozen PE encoder, original five-crop/four-step trajectory, archived two-affine-layer predictor, and genuine-only residual calibration remain unchanged. A deterministic 512-image ID sample from each of LDM, SD v1.4, SD 2.1, and SDXL-base is disjoint from the `val2017` test IDs and the 4,096 COCO calibration IDs. Within those samples, 384 generated images per generator fit the four weights and 128 per generator select regularization. COCO `train2017` genuine images are split into 2,048 for fitting, 1,024 for regularization validation, and 1,024 for the independent real-only threshold. The final locked weights and threshold are evaluated once on all 16 `val2017` generator groups. This branch uses generated `train2017` labels, unlike the fixed genuine-only baseline; the two pilot `val2017` generators were inspected during development, so their optimized results are interpreted as developmental, and the other 14 generators supply the stronger cross-generator check.

## Reproducibility and storage

The server work directory is `/root/saysee_pe_v7/drct_v1`. Source ZIPs live in `archives/`, original `val2017` images in `images/`, SHA-pinned image lists in `manifests/`, resumable 64-image PE trajectories in `features/`, continuous scores in `scores/`, and reports in `results/`. A `.verified.json` receipt records each official archive. Feature shards have SHA256 receipts and a configuration fingerprint; completed DRCT features can be copied to local storage or a GitHub release so scores can later be recomputed without running the PE encoder.
