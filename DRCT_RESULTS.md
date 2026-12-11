# DRCT-2M PE transfer: paused checkpoint, 2026-12-11

The official `val2017` evaluation is in progress. Four of 16 generator groups have been fully extracted and scored. Every completed comparison uses 5,000 COCO real images and 5,000 generated images, paired by image ID. These figures are **partial checkpoint results**, not the final 16-generator macro result.

| Generator | AUROC | AP | Acc / bAcc, original fixed threshold | Acc / bAcc, COCO real-only calibrated threshold |
| --- | ---: | ---: | ---: | ---: |
| LDM | 99.68% | 99.59% | 93.13% | 96.39% |
| Stable Diffusion v1.4 | 92.09% | 87.76% | 85.67% | 74.91% |
| Stable Diffusion v1.5 | 91.99% | 87.90% | 85.29% | 74.98% |
| Stable Diffusion 2.1 | 88.21% | 84.09% | 77.23% | 67.13% |

The original fixed threshold is `1.2172161479481725`. The independent COCO `train2017` real-only threshold is `1.468784115902356`. Neither threshold was selected using DRCT `val2017` labels. AUROC and AP are the same under both thresholds because ranking scores are unchanged. Each test is class-balanced, so Acc equals bAcc.

The frozen PE encoder, original four-step Gaussian trajectory, original five-crop preprocessing, archived two-layer blur-to-clear predictor, and signed residual score are unchanged. A separate train2017-only four-stage weight-fit experiment is queued for the full baseline audit; it has not produced a result at this checkpoint. No claim of 95% across all generators is made.
