# Table Transformer (DETR-R18) table detection pipeline

DIMER inference wrapper for **Table Transformer — detection** (`microsoft/table-transformer-detection`), the DETR model with a ResNet-18 backbone that Microsoft fine-tuned on PubTables-1M to find tables on document page images, pinned to an immutable Hugging Face revision and loaded only from a digest-verified local snapshot. The pipeline returns pixel-space boxes labelled `table` or `table rotated` with the model's softmax score; it does not read the table's structure or text.

## Upstream alignment

- Model: `microsoft/table-transformer-detection`
- Revision: `2357cbe2b5a5d1c03e54f32764f06058933b65ab`
- Upstream weight license: MIT
- Upstream task: object detection (two classes: `table`, `table rotated`) on document pages
- Repository adaptation: bounded supervised adaptation on `{id, image, boxes}` records (`adapt`) — new single-class detection heads on the frozen DETR decoder features (frozen policy) and an optional unfreeze of the last decoder layers (unfrozen policy) selected against the heads by validation set loss — measured by held-out AP@0.5 / AP@0.75 / mAP (`evaluate`, `evaluate_zero_shot`, `prior_baseline`); `detect` and the PubTables heads are unchanged; the base weights are never redistributed and the adapter is a tutorial output

## Quick start

```python
from PIL import Image
from table_transformer_detection_pipeline import TableTransformerDetectionPipeline, box_iou

pipe = TableTransformerDetectionPipeline.from_pretrained()   # stages + verifies weights/table-transformer-detection first
result = pipe.detect(Image.open("page.png"))
for det in result["detections"]:                             # sorted by score, boxes are [x0, y0, x1, y1] pixels
    print(det["label"], det["box"], round(det["score"], 3))

# the threshold is the Transformers documentation example value; override per call
result = pipe.detect(Image.open("page.png"), threshold=0.5)

# adaptation: the pinned Open Food Facts nutrition-table photographs (fetched and digest-checked at run time), a prior, the zero-shot row, two policies
from table_transformer_detection_pipeline import fetch_sample_dataset, prior_baseline

splits = fetch_sample_dataset()                                            # 72 / 24 / 25 {id, image, boxes} photographs, split by product
print(prior_baseline(splits["train"], splits["test"], threshold=0.9)["ap50"])
print(pipe.evaluate_zero_shot(splits["test"])["ap50"])                       # the PubTables heads, table + table rotated mass as the score
pipe.adapt(splits["train"], splits["validation"], trainable_layers=0)         # frozen policy: new heads on cached decoder features
print(pipe.evaluate(splits["test"])["ap50"])
pipe.adapt(splits["train"], splits["validation"])                           # unfrozen policy: last two decoder layers, selected on validation
print(pipe.adapter["policy"], pipe.evaluate(splits["test"])["ap50"])
print(pipe.detect_adapted(splits["test"][0]["image"], threshold=0.5)["detections"][:1])
pipe.save_artifact("outputs/ttd_adapter")                                   # adapter.safetensors + manifest.json
reloaded = TableTransformerDetectionPipeline.from_artifact("outputs/ttd_adapter")
```

Install into a Python 3.12 environment that already holds the pinned dependencies with `pip install -e . --no-deps`; run `pytest -q -o addopts= tests` for the offline test suite (no weights needed; 2 model-backed tests run when the snapshot is staged). On a fresh clone the manifest is committed but the weights are not: `TableTransformerDetectionPipeline.from_pretrained(allow_download=True)` fetches exactly the missing manifest-listed files at the pinned revision, then verifies them.

## Weights layout

```
weights/table-transformer-detection/
  dimer-base-manifest.json   # modelId, revision, per-file bytes + SHA-256 (4 files)
  config.json
  preprocessor_config.json
  model.safetensors          # git-ignored, 115,317,516 bytes
  README.md
weights/off-nutrition/       # git-ignored run-time cache of the 121 pinned Open Food Facts photographs (129 MB)
```

The upstream repository also hosts `pytorch_model.bin`; it is not staged, listed or loaded (DIMER does not accept `.bin` uploads).

## Input ceilings and threshold

`MIN_IMAGE_SIDE = 16`, `MAX_IMAGE_SIDE = 4096`, `MAX_DETECTIONS = 15` (the checkpoint's `num_queries`), `LABELS = ("table", "table rotated")`; `DETECTION_THRESHOLD = 0.9`. One page image per call; the processor resizes it to 800 px on the shortest edge. See `MODEL_CARD.md` for who owns tuning the threshold and the measured CPU timings.

## Tutorials

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kurtvalcorza/table-transformer-detection-pipeline/blob/main/tutorials/table_transformer_detection_colab.ipynb)

`tutorials/table_transformer_detection_colab.ipynb` is declared `E2E` (mode `GUIDED`) under DIMER Notebook Specification 2.2 and is **standalone** (§4): generated by `tools/build_notebook.py`, it carries the three pipeline modules (`pipeline.py`, `metrics.py`, `samples.py` — including the 121-row pinned photo table), the model identity, manifest digests and runtime pins, so the exported notebook runs without this repository (parity enforced by `tests/test_notebook_parity.py`; see `tutorials/README.md`). Its default path stages the missing `model.safetensors` with `stage_missing_files(..., allow_download=True)` and digest-verifies the snapshot, fetches the 121 digest-pinned Open Food Facts photographs (129 MB) and draws 72 / 24 / 25 by a seeded split of whole products with `validate_dataset`, `check_split_disjoint` and `split_summary`, runs one test photograph through the inference contract with a `sample-sanity` `evaluation_report` against its reference boxes, scores a fixed-box prior and the untouched checkpoint on the test split (AP@0.5 2.7 % and 9.7 % in the recorded run), trains a new class head and a copy of the box head on the frozen decoder features (37.6 %) and then the last two decoder layers with them, selected by validation set loss (selected `unfrozen last 2 decoder layers + new heads`, 39.8 % / mAP 16.3 %), renders detections before and after, and exports the trained tensors as a safetensors adapter that reloads to identical query scores. Six `outputs/` artifacts are written. BYOD (a `.zip` with `boxes.csv` beside the image files) is optional and gated off by default.

## Release status

**Candidate** — The current blob `5a10df6c` (PR #13, generated at `88217e3`: the sample photographs are fetched from `images.openfoodfacts.org` and a connection reset or timeout is retried) passed on a hosted Colab Tesla T4 on 2026-12-03 (Colab CLI 0.8.0 sequential execution, not a browser `Run all`): its default path (13/13 code cells, one pass, no restart, 0 errors; held-out AP@0.5 frozen 0.3912 / selected 0.3712, mAP 0.1498 / 0.1452; reload parity exact) and its scripted DAT20 refusal (`USE_BYOD=True;BYOD_PATH='/etc'`: exactly one `Refused:` line at cell `table_transformer_detection-16`, no traceback, earlier cells clean, VM released). These held-out numbers differ from the earlier record (0.3179 / 0.3315, mAP 0.1438 / 0.1288, identical across the 2026-10-09, 10-29 and 11-02 runs) because the Pillow 13.0.0 lock upgrade (PR #12) downscales 3 of the 121 photographs slightly differently and training is deterministic (reproduced offline; see `docs/release-verification.md`). REL12 (a hosted BYOD run) and REL2 (a browser `Run all`) stay open for this blob. History (REL14): blob `904376f9` (`db87138`) passed its default path on 2026-11-02 with the earlier numbers; blob `d7007f1a` (`main` at `4436ac0`, the first locked to Pillow 13) never completed, because three hosted attempts on 2026-11-03 stopped at the photograph fetch (connection reset / timeout). Blob `1829d8db` (code commit `67bfde0`) shows a refused BYOD input as one `Refused: <file>: <reason>` line with no traceback, removes the earlier run's results from the session and this notebook's exports from `outputs/`, and stops Run all at that cell, while genuine failures keep their traceback (NOTEBOOK_SPEC DAT19/DAT20); on 2026-10-29 its default path (13/13 code cells, one pass, no restart, 0 errors) and its scripted DAT20 refusal (`USE_BYOD=True;BYOD_PATH='/etc'`: exactly one `Refused:` line at cell `table_transformer_detection-16`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI sequential execution, not a browser `Run all`; see "Recorded executions" in `docs/release-verification.md`), and the hosted runs of earlier blobs are history for it (REL14). Before that change: The 2026-09-19 Kaggle T4 run of `35d1465` / blob `250740ff` needed a manual restart after the install cell, so it is not a one-pass `Run all` and not promotion evidence. The 2026-10-05 review-fix blob `ce92c2e9cd95` (commit `770fa1d`) completed one pass with no restart and 0 errors on a fresh Colab Tesla T4 on 2026-10-09 (Colab CLI sequential execution, 13/13 code cells, 1126.8 s; isolated `uv` environment, 48 locked packages; held-out AP@0.5 frozen 0.3179 / selected 0.3315, mAP 0.1438 / 0.1288; reload parity exact); the REL12 BYOD journeys are not exercised yet. The record is in `docs/release-verification.md` and `STATUS.md`. Static and unit checks — including the standalone generator parity checks — are necessary but were never the evidence; the hosted run is. A later change to the carried modules or the notebook returns the status to Candidate until re-verified.

## Documentation

- `MODEL_CARD.md` — MODEL_CARD_SPEC 1.1 card, provenance digests, input/output and adaptation contract, measured runtime.
- `docs/WEIGHTS.md` — weight provenance, hosting notes and the pinned adaptation corpus.
- `docs/release-verification.md` — the release gate and recorded notebook executions.
- `STATUS.md` — release status.

## Licensing

This repository's code is Apache-2.0 (see `LICENSE`). The upstream weights are MIT; see `docs/WEIGHTS.md` and `MODEL_CARD.md`.

## AI Assistance Disclosure

This repository’s code and accompanying documentation were developed with generative AI assistance for code development and technical writing under maintainer direction. The maintainer remains responsible for reviewing the implementation, validating results, and making release decisions. AI assistance does not constitute independent verification, provider endorsement, or release approval.
