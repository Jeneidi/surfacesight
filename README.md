# SurfaceSight

SurfaceSight automatically checks photos of bottle openings for breaks and contamination.
On 59 held-out photos, the fine-tuned model caught 12 of 13 defects versus 10 for the baseline. Neither flagged a good bottle.
This was one supervised split of a controlled dataset. No factory line was tested.

[Recorded demo](https://surfacesight.mjeneidi.com) · [Split, predictions and raw timings](site/data/results.json)

## What the model missed

The model passed [a bottle with a small break](site/assets/sample-14-broken_small-005.png). It gave the wrong label a score of 97.6%. The scores have not been calibrated as probabilities. The model labels the whole photo and does not locate the damage.

## How the comparison works

The script pools the original MVTec AD bottle training and test folders. It takes labels from the folders and splits the 292 images by label with seed 42. Both methods learn from 233 photos, including labeled defects from the original test set. This differs from [MVTec’s anomaly detection task](https://www.mvtec.com/research-teaching/datasets/mvtec-ad), which trains on good samples alone.

The baseline fits logistic regression to frozen ImageNet ResNet18 features. The second model trains layer 4 and a new classifier for two epochs. Both use the same holdout. Defect F1 rose from 0.87 to 0.96. Defect F1 balances precision and recall. Correctly accepted bottles do not count toward F1.

The script exports the fine-tuned model to ONNX and calibrates INT8 quantization on 32 training images. The PyTorch model and both exports gave the same labels on all 59 photos. The script also checks that the largest logit difference between PyTorch and INT8 on the first photo is at most 1.0. That tolerance only applies to that photo.

## CPU measurements

| Model | Defect F1 | File bytes | Median per photo | Range of pass medians |
| --- | ---: | ---: | ---: | ---: |
| Frozen features + logistic regression | 0.870 | Unmeasured | Unmeasured | Unmeasured |
| Fine-tuned PyTorch | 0.960 | 44,788,648 | 79.53 ms | 15.85 to 209.41 ms |
| ONNX FP32 | 0.960 | 44,700,647 | 23.00 ms | 14.28 to 33.65 ms |
| ONNX INT8 | 0.960 | 11,231,354 | 13.60 ms | 8.87 to 18.74 ms |

To isolate compression, compare the two ONNX rows. INT8 had a lower median in all six passes. The Apple M4 Max was under load and times varied widely. These measurements do not predict production throughput.

Each version used two CPU threads and five warm-up calls. Each pass timed one call per photo on the same 59 prepared inputs. The six passes covered every ordering of the three versions. The table pools 354 calls per version. Timings exclude loading, decoding and resizing. The saved timing arrays use nanoseconds in holdout order. The same order applies to the model outputs. Positive baseline scores indicate defects. For the other models, the second logit is the defect score.

## Run the tests

Tests check the saved data and pipeline logic offline. They do not train models or run inference.

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest -q
```

## Rebuild the results

These commands download the photos and pretrained weights, train the models and replace the recorded results and demo images. Timing depends on your machine.

```bash
.venv/bin/python scripts/download_data.py
.venv/bin/python scripts/train.py
.venv/bin/python -m http.server 8000 --bind 127.0.0.1 --directory site
```

## Data and credits

[MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) by Paul Bergmann, Michael Fauser, David Sattlegger and Carsten Steger. Photos © 2019 MVTec Software GmbH, including the demo samples, under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The downloader checks each PNG against the [mirror’s](https://huggingface.co/datasets/foersben/mvtec-ad) SHA-256 hash. It does not compare the mirror to the original archive.

The models use torchvision, PyTorch and ONNX Runtime. The static demo uses Project Site Kit.
