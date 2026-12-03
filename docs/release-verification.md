# Release verification

`tutorials/table_transformer_detection_colab.ipynb` (`E2E`, **standalone** carrier) is a
**release candidate** until the exact notebook revision has executed top-to-bottom in a clean
supported runtime. Unit tests, JSON validation, code-cell compilation, the generator parity checks
and `tools/validate_release_assets.py` are necessary checks but are **not** runtime evidence under
DIMER Notebook Specification 2.0. This file is the durable release-gate record for the notebook.

## Automatic coverage (static, every pull request)

CI runs `tools/validate_release_assets.py`, which checks:

- notebook JSON parses; every code cell compiles as plain Python (no `%`/`!` magics); no
  persisted outputs or execution counts; no unresolved placeholder markers; every code cell
  is preceded by an explanatory markdown cell;
- exactly one tutorial notebook, named in `tutorials/README.md` with its `E2E`
  profile, the notebook-spec version and the standalone carrier; `metadata.dimer` declares that
  profile, spec `2.0`, a pedagogical mode, `standalone: true` and `generated_from` (repository, revision, module
  SHA-256, generator);
- the standalone carrier (ST1–ST8, PAR1–PAR4): no clone, repository install or repository import on
  the primary path; three cells tagged `embedded_module` equal to
  `src/table_transformer_detection_pipeline/{pipeline,metrics,samples}.py` after the generator's documented
  rewrites (in dependency order, relative imports removed); the
  inline `MANIFEST` equal to the committed snapshot manifest and the inline `PINS` equal to the
  `pyproject.toml` runtime pins; the notebook byte-identical (on LF) to `tools/build_notebook.py`
  output for its recorded revision; the pinned-install cell with its restart-on-stale-import guard;
  `NOTEBOOK_SOURCE` recorded in exports;
- `MODEL_ID`/`MODEL_REVISION` are bound only in the carried module cell (and repeated in the inline
  manifest, which the notebook asserts against the module before fetching), the revision is a 40-hex
  immutable commit, and the same identity string appears in `README.md`, `MODEL_CARD.md`, and
  `docs/WEIGHTS.md` with no stray revisions;
- the profile-specific public-API calls (`stage_missing_files`, `verify_snapshot`,
  `TableTransformerDetectionPipeline.from_pretrained(weights_dir=...)`, `fetch_corpus`, `read_corpus`,
  `build_sample_dataset`, `validate_dataset`, `check_split_disjoint`, `split_summary`, `write_dataset_csv`,
  `validate_inputs`, `detect`, `evaluation_report`, `prior_baseline`, `evaluate_zero_shot`, `adapt` with
  `trainable_layers=0` and with `TRAINABLE_LAYERS` / `LEARNING_RATE`, `evaluate`, `detect_adapted`,
  `save_artifact`, `from_artifact` with the parity assertion), the ceiling print (`MIN_IMAGE_SIDE`,
  `MAX_IMAGE_SIDE`, `MAX_DETECTIONS`, `NUM_QUERIES`, `D_MODEL`, `DECODER_LAYERS`, `PARAMETER_COUNT`),
  the six exports, the learner-facing statements (frozen and unfrozen policy, lowest validation loss,
  fixed-box prior, untouched checkpoint, AP@0.5, `sample-sanity`, no dispersion estimate, the PubTables
  heads never trained, capability exclusions, the corpus licence) and the gated-off BYOD default listed
  in the validator; forbidden patterns
  (credential-in-URL, any `git clone` / `github.com` / repository import on the primary path, a
  mutable `revision='main'`, direct `from transformers import` / `TableTransformerForObjectDetection`
  / `AutoImageProcessor` / `from huggingface_hub import` / `from safetensors` / `torch.optim` /
  `.backward(` / `last_hidden_state` / `pred_boxes` / `scipy` / `pipe._model` use **outside the carried
  module cells**,
  `trust_remote_code=True`, `pickle.load`, `torch.load(`, `extractall(`);
- `STATUS.md`, `README.md` and `tutorials/README.md` agree on one release-status token and no
  document makes an unsupported release-grade, production-readiness or benchmark claim;
- `MODEL_CARD.md` front matter (`model_card_spec: "1.1"`), single H1, required heading order, and
  immutable provenance.

CI also installs the pinned CPU-only torch wheel plus `transformers`, `timm`, `safetensors`, `numpy` and
`pillow`, runs `ruff check src tests tools`, `tools/build_notebook.py --check`, and the offline unit
suite (`tests/test_pipeline.py`, `tests/test_role_helpers.py`, `tests/test_adaptation.py`,
`tests/test_notebook_parity.py`; injected runner and fetcher, synthetic photographs, no weights;
`tests/test_model_backed.py` skips without the staged snapshot). These are source/provenance and unit checks. They are **not** execution
evidence.

## Executor paths

| Path | Runtime | Role |
|---|---|---|
| Google Colab (supported user path) | Colab CPU runtime (CUDA used automatically when present; float32 either way) | The runtime the tutorial is written for; a clean top-to-bottom run here is promotion evidence |
| Kaggle CLI kernel or equivalent fresh container | Fresh CPU or GPU container, Python 3.12 image; the committed notebook executed verbatim in a fresh interpreter with a `google.colab` shim and **no repository checkout** (the notebook is standalone) | Reproducible clean-room executor of the same class; needed whenever the hosted kernel pre-imports a NumPy, Pillow or torch that differs from the `pyproject.toml` pins, because the tutorial's fail-closed stale-import guard correctly halts the in-kernel path after the pinned install |
| Local harness (pre-flight only) | Workstation, sequential cell executor with a `google.colab` shim, pre-staged pins, `CUDA_VISIBLE_DEVICES=-1` | Builder pre-flight to catch defects before spending cloud runs; **not** a supported runtime and **not** promotion evidence |

## Supported release verification procedure

Before changing the registry status from `Candidate` to `Release-grade`:

1. resolve the exact PR/commit head under review and confirm static CI is green;
2. open that exact notebook revision in a new CPU or CUDA runtime (Colab, or a fresh-container executor above) with
   **no repository checkout**, an empty Hugging Face cache, and no pre-staged files under the working-directory
   snapshot `weights/table-transformer-detection/` or the corpus cache `weights/off-nutrition/` (the standalone path
   writes the manifest itself, stages the missing file from the Hub, and fetches the 121 pinned photographs from
   `static.openfoodfacts.org`, so neither directory may be seeded);
3. run the notebook top-to-bottom without editing implementation cells (form parameters at their defaults:
   `USE_BYOD = False`, `SPLIT_SEED = 42`, `HEAD_STEPS = 300`, `HEAD_LR = 1e-3`, `EPOCHS = 3`,
   `LEARNING_RATE = 1e-4`, `TRAINABLE_LAYERS = 2`);
4. verify that Section 1 reports `NOTEBOOK_SOURCE.repository_revision` equal to the revision recorded in
   `metadata.dimer.generated_from` and that the installed core package versions equal the inline `PINS`
   (= `pyproject.toml`): `torch==2.14.0`, `torchvision==0.29.0`, `transformers==4.57.6`, `timm==1.0.29`,
   `huggingface-hub==0.36.2`, `safetensors==0.8.0`, `numpy==2.5.3`, `pillow==11.3.0` (an interpreter restart after
   the install is expected where the runtime's preinstalled torch, numpy or Pillow differ from the pins);
5. verify every default-path stage completes:
   - pinned runtime installed from the inline `PINS` with no GitHub access;
   - the three carried module cells execute (defining `TableTransformerDetectionPipeline`, `verify_snapshot`,
     `stage_missing_files`, `validate_inputs`, `evaluation_report`, `box_iou`, `draw_boxes`, `detection_metrics`,
     `prior_baseline`, `SAMPLE_RECORDS`, `fetch_corpus`, `read_corpus`, `build_sample_dataset`, `validate_dataset`,
     `check_split_disjoint`, `split_summary`, `split_dataset`, `load_byod_dataset`, `write_dataset_csv` and the
     ceilings) with no import of the repository package;
   - the inline manifest asserted against the module's constants, then `stage_missing_files(WEIGHTS_DIR,
     allow_download=True)` reporting `['model.safetensors']` (and any other absent entry) fetched from
     `microsoft/table-transformer-detection` at the immutable revision, and `verify_snapshot` returning its dict
     (4 files); `from_pretrained(weights_dir=WEIGHTS_DIR)` loading from the verified directory;
   - Section 4: `fetch_corpus` fetching the 121 pinned photographs (129,318,620 bytes) from
     `static.openfoodfacts.org` into `weights/off-nutrition/`, 121 records read (downscaled to 1,280 px, one
     sliver box dropped), and the seeded draw of 71 / 24 / 24 whole products into 72 / 24 / 25 photographs
     (76 / 25 / 26 boxes) with `check_split_disjoint` reporting no shared photograph and no shared product,
     `split_summary` printed and the three dataset digests `075316de…` / `c7263afb…` / `b335035f…`;
     `outputs/…_train.csv` written; the four dataset refusal probes each raising `ValueError`;
   - Section 5: the ceilings (`MIN_IMAGE_SIDE` 16, `MAX_IMAGE_SIDE` 4096, `MAX_DETECTIONS` 15) and the contract
     (`NUM_QUERIES` 15, `D_MODEL` 256, `DECODER_LAYERS` 6, `PARAMETER_COUNT` 28,799,431) surfaced;
     `validate_inputs` writing `outputs/…_input_manifest.json` (verdict `accepted`, one recorded rejection finding
     from the out-of-range-threshold probe); `detect` on one test photograph at `DETECTION_THRESHOLD` with the
     four sanity checks; `evaluation_report` against the photograph's reference boxes at 0.05 with verdict
     **`sample-sanity`** and one `box_iou` entry per reference (≈ 0.47 on the recorded probe photograph, one
     `table` detection); the rendered preview displayed;
   - Section 6: the fixed-box prior (≈ 2.7 % AP@0.5) on the 25 test photographs, `pipe.evaluate_zero_shot` on the
     untouched checkpoint (≈ 9.7 %, mean best IoU ≈ 0.49), then `pipe.adapt(..., trainable_layers=0)` training the
     new heads for 300 steps (policy `frozen backbone, encoder and decoder + new heads`) and `pipe.evaluate`
     (≈ 37.6 % AP@0.5, mAP ≈ 15.5 %) with per-image rows and the cell's assertion that the heads beat the prior;
   - Section 7: `pipe.adapt` printing epoch 0 as the heads on validation (loss ≈ 3.418), then 3 epochs of the last
     two decoder layers (3,157,504 + 133,126 trainable of 28,799,431 parameters) with validation loss / AP@0.5 /
     mAP each epoch (3.418 → 3.350 → 3.305 → 3.292 in the recorded run) and the selected policy
     `unfrozen last 2 decoder layers + new heads` (`best_epoch` 3);
   - Section 8: `pipe.evaluate` on the validation and test splits with the four-way comparison (prior, zero-shot,
     frozen policy, selected policy), the operating points at 0.9 and 0.5, per-image rows and
     `outputs/…_evaluation_report.json` written (the cell asserts the selected model beats the prior — on the
     sample ≈ 39.8 % versus 2.7 %; the delta over the frozen heads, ≈ +2.2 points, is reported, not asserted);
   - Section 9: three test photographs rendered with `detect`, the heads-only detections (a fresh pipeline adapted
     with `trainable_layers=0`) and the selected model's `detect_adapted` at 0.5, `outputs/…_preview.png`
     written; `pipe.save_artifact` writing `outputs/…_adapter/{adapter.safetensors, manifest.json}` (60 tensors,
     about 13.2 MB with two trained decoder layers — 8 tensors, about 0.5 MB when the heads alone are selected;
     `policy` recorded) and `TableTransformerDetectionPipeline.from_artifact` reloading it with identical query
     scores on two test photographs and an identical test AP@0.5 (the cell asserts both); `outputs/…_result.json`
     written with `NOTEBOOK_SOURCE`, the model identity and licence, the snapshot block (`weight_format`,
     `weight_sha256`), the `corpus` block, the inference-contract items with the single-photograph report, the
     comparison, the before/after rows, the artifact digest and policy, the reload parity, the runtime versions and
     device;
6. verify the exports exist and the interpretation section matches the observed path;
7. record the notebook Git blob id, commit, runtime (platform, Python, PyTorch, Transformers, device), the model identifier
   and immutable revision, whether the model cache, the weights directory and the corpus cache were clean, outcome,
   produced outputs, the observed metrics and the selected policy (as observations, not a benchmark) and any warning
   or applicable `SHOULD` deviation in the tables below;
8. record no access tokens or other secrets.

A known-failing default path in the supported runtime blocks release (REL11).

## Manual clean-runtime evidence

| Notebook | Commit / notebook blob | Date (UTC) | Executor | Outcome |
|---|---|---|---|---|
| `table_transformer_detection_colab.ipynb` (`E2E`) | `770fa1d` / `ce92c2e9` | 2026-10-09 | Colab CLI 0.7.4 sequential execution, fresh Colab Tesla T4 (isolated `uv` CPython 3.12.12 environment, `cuda:0`) | **PASSED** — 13/13 code cells, 0 errors, no restart, 1126.8 s; evidence `docs/execution-evidence/2026-10-09-770fa1d/`; REL12 BYOD not exercised |
| `table_transformer_detection_colab.ipynb` (`E2E`) | `35d1465` / `250740ff` | 2026-09-19 | Kaggle Tesla T4 (`kurtvalcorza/dimer-nb2-table-transformer-detection` v3; image `torch 2.10.0+cu128` / `transformers 5.0.0` before the pinned install, `torch 2.14.0+cu130` / `transformers 4.57.6` after, Python 3.12.13, `cuda:0`) | **PASSED only after a manual restart** — 11/11 code cells ok (1 restart after install cell), so not a one-pass `Run all` and not promotion evidence (REL2/RUN10; review finding TTD-M1); 131 files, 245 MB staged from the Hub into a clean cache; comparison {ap50: {fixed_box_prior: 0.0266, zero_shot: 0.0967, frozen_policy: 0.3179, selected_policy: 0.3315}, ap75: {fixed_box_prior: 0, zero_shot: 0.0017, frozen_policy: 0.0681, selected_policy: 0.0659}, map: {fixed_box_prior: 0.0054, zero_shot: 0.029, frozen_policy: 0.1438, selected_policy: 0.1288}, mean_best_iou: {fixed_box_prior: 0.3155, zero_shot: 0.4887, frozen_policy: 0.5968, selected_policy: 0.6036}, recall_at_0.5: {fixed_box_prior: 0.1154, zero_shot: 0.0385, frozen_policy: 0.6923, selected_policy: 0.6538}, precision_at_0.5: {fixed_box_prior: 0.12, zero_shot: 0.2, frozen_policy: 0.1406, selected_policy: 0.1241}, recall_at_0.9: {fixed_box_prior: 0.1154, zero_shot: 0.0385, frozen_policy: 0, selected_policy: 0}, loss: {frozen_policy: 2.52, selected_policy: 2.517}, delta_vs_frozen: {ap50: 0.0136, ap75: -0.0022, map: -0.0149}, delta_vs_zero_shot: {ap50: 0.2348, ap75: 0.0642, map: 0.0998}, selected_policy: unfrozen last 2 decoder layers + new heads}; reload parity {queries_identical: True, ap50_in_memory: 0.3315, ap50_reloaded: 0.3315, classes_identical: True}; run summary and executed notebook archived under `.agent/backups/kaggle-e2e-2026-09-19/out/dimer-nb2-table-transformer-detection/v3/evidence/` in the workspace |
| `table_transformer_detection_colab.ipynb` (`E2E`) | `82fe721` / `5bae31f9` | 2026-09-19 | Local pre-flight harness (Windows, CPython 3.12.10, CPU, `google.colab` shim, pins pre-installed) | PASS — pre-flight only, **not** promotion evidence |
| `table_transformer_detection_colab.ipynb` (`TASK-INFERENCE`, superseded) | `0a86159` / `7a62e8eff1a9` | 2026-09-14 | Kaggle CPU (`kurtvalcorza/dimer-nb2-table-transformer-detection` v1) | PASSED — 8/8 code cells, 228.7 s, 10 files, 115 MB staged; evidence for the earlier inference-only notebook, which it promoted to Release-grade — not for the `E2E` blob |

## Recorded executions

Notebook identity is the Git blob id of `tutorials/table_transformer_detection_colab.ipynb` (verify with
`git rev-parse <commit>:tutorials/table_transformer_detection_colab.ipynb`). Wall times, when recorded,
are the sum of per-cell times reported by the executor and include installs and the model download;
they are measurements for the stated runtime, not general estimates.

| Date (UTC) | Commit / notebook blob | Executor | Path exercised | Wall | Outcome |
|---|---|---|---|---|---|
| 2026-12-03 | `d0a29fb8e66897eb8097fae7d446494f756df25f` (PR #13 head) / blob `5a10df6c8e8567d6ff75412245d40ebe02ffcf43` (current blob) | Colab CLI 0.8.0 sequential execution (`colab exec -f`), fresh Colab Tesla T4 (session `suite-table-d0a29fb-6f07`) | Default sample path, 13/13 code cells | 822.1 s | **One pass, no restart, 0 errors**; held-out AP@0.5 frozen 0.3912 / selected 0.3712, mAP 0.1498 / 0.1452 (Pillow 13; see the 2026-12-03 section); [evidence](execution-evidence/2026-12-03-d0a29fb/) |
| 2026-12-03 | same | same, fresh VM | Scripted DAT20 refusal: `USE_BYOD = True`; `BYOD_PATH = '/etc'`, run copy cut after cell `table_transformer_detection-16` | 120.0 s | **Refused as designed**: one `Refused:` line, no traceback, earlier cells clean; [evidence](execution-evidence/2026-12-03-d0a29fb/) |
| 2026-11-02 | `db87138` / blob `904376f915d16d999bfcd60f30e64f28fbed16c5` (history) | Colab CLI 0.7.5 sequential execution, fresh Colab Tesla T4 (session `suite-table-db87138-6f07`) | Default sample path, 13/13 code cells | 997.1 s | **One pass, 0 errors**; held-out AP@0.5 frozen 0.3179 / selected 0.3315, mAP 0.1438 / 0.1288 (Pillow 11.3.0); [evidence](execution-evidence/2026-11-02-db87138/) |
| 2026-10-29 | `cd457809fa8d3e2a2e2f651ba417778dcf06a744` (PR #9 head) / `table_transformer_detection_colab.ipynb` blob `1829d8dbea7927bb19382baf7526f40e05a0b7d0` (history) | Google Colab CLI sequential execution (`colab exec -f`), fresh Colab Tesla T4 (session `suite-table-cd45780-6f07`): every code cell run in order in one kernel; not a browser `Run all`, and the CLI records no execution counts, so order is evidenced by `exec.log` (cells 1–13 in order); kernel Python 3.13.16, isolated CPython 3.12.12 (48 locked packages, 49 s); the committed blob fetched at the 40-character SHA and Git-blob verified, input unchanged | Default path only, form fields at their defaults, no overrides | 990.2 s | **One pass, no restart, 0 errors**; 13/13 code cells; VM released (`stop_verified`); the executed notebook's SHA-256 equals `run_summary.json` `executed_sha256`. Held-out test AP@0.5 fixed-box prior 0.0266 / zero-shot 0.0967 / frozen policy 0.3179 / selected policy 0.3315, AP@0.75 0.0 / 0.0017 / 0.0681 / 0.0659, mAP 0.0054 / 0.029 / 0.1438 / 0.1288 (`delta_vs_frozen` AP@0.5 0.0136, mAP −0.0149); verdicts `selected_vs_frozen_ap50` `improved`, `selected_vs_frozen_map` `worse`, `selected_above_prior_ap50` `True`; `reload_parity` queries identical, AP@0.5 0.331495 in memory and reloaded. Evidence `docs/execution-evidence/2026-10-29-cd45780/`: SHA-256 captured → committed: `table_transformer_detection_colab_cd45780_colab-cli-t4_default.ipynb` `50cbb31561ea3afee194dc5fa5af19d869895d484b2b8e88e97c3102af28d7ff` → unchanged (no local path); `table_transformer_detection_colab_cd45780_colab-cli-t4_default_exec.log` `69f6bf5ab27f12fbf89f93bcda2ccf5add987bb957a833acddff52eb77119a4e` → `e0790cbddbd75969764863cd1faf944e11905596755910cb6bd811cd7046ad0c` (2 local-path replacements); `table_transformer_detection_colab_cd45780_colab-cli-t4_default_run_summary.json` `aa80baaf1fc5eeefe2d37d6274daa51fecaa1040b6e9ff96046b9ba16b83f615` → unchanged (no local path). Not exercised: an accepted BYOD input, optional switches off their defaults, and the form widgets |
| 2026-10-29 | same | same, fresh VM (session `suite-table-cd45780-6f07`) | Scripted DAT20 refusal: `USE_BYOD = True`; `BYOD_PATH = '/etc'` (set by `--set` on a copy; the run copy differs from the blob in exactly those 2 source lines), and the run copy cut right after the refusing cell `table_transformer_detection-16`, dropping 20 cells (6 code cells), which reproduces `Run all` stopping at the first error | 85.3 s | **Refused as designed** — 7/7 code cells of the cut copy. The 6 earlier code cells completed without an error; the refusing cell printed exactly one `Refused:` line, with no traceback: `Refused: etc: BYOD folder must contain boxes.csv; fix the input and run this cell again (the earlier results of this session were removed).`. The suite recorded the halting error as `IsolatedCellRefusal`. `verdict` `PASS`, input unchanged, VM released. Cut copy `run_copy.ipynb` SHA-256 `41c0f62b39c4bada49a2cae5aaca6b9af70d25de7d2c9614e606f12bb3be9bdc` (Git blob `057cb1a9`), equal to the summary's `run_copy_sha256`. This run says nothing about the 20 cut cells, which did not run in it. Evidence `docs/execution-evidence/2026-10-29-cd45780/`: SHA-256 captured → committed: `table_transformer_detection_colab_cd45780_colab-cli-t4_refusal.ipynb` `40bdc514ab2604534f7419c9563dd09c8eee0b92dfdafa4ceda255c46ed8840e` → unchanged (no local path); `table_transformer_detection_colab_cd45780_colab-cli-t4_refusal_exec.log` `5f861e4e4d7f86e56e0410e186bbfcd85fa0f8ca2b850509412e82a6fe2e7229` → `eb74dedf721881a50a099debd1252fdab26462fd56dad33c1287c7b32c78a916` (2 local-path replacements); `table_transformer_detection_colab_cd45780_colab-cli-t4_refusal_run_summary.json` `f3dac0e8e8e59fcbde1cb71774f3f103e40a4ed72a2ab41bd3642b9e4214c41b` → unchanged (no local path); `table_transformer_detection_colab_cd45780_colab-cli-t4_refusal_run_copy.ipynb` `41c0f62b39c4bada49a2cae5aaca6b9af70d25de7d2c9614e606f12bb3be9bdc` → unchanged (no local path) |
| 2026-10-09 | `770fa1d` / `ce92c2e9` | Colab CLI 0.7.4 sequential execution (`colab exec -f`), fresh Colab Tesla T4; kernel Python 3.13.15, isolated `uv` CPython 3.12.12 environment from the 48-package hash lock (setup 62 s), `cuda:0` | Default sample path, one pass from a fresh runtime, no repository checkout (blob verified before execution); BYOD and Section 10 off | 1126.8 s | **PASSED** — 13/13 code cells, 0 errors, no restart; probe `sample-sanity` `box_iou` 0.474; AP@0.5 prior 0.0266 / zero-shot 0.0967 / frozen 0.3179 / selected 0.3315; AP@0.75 0 / 0.0017 / 0.0681 / 0.0659; mAP 0.0054 / 0.0290 / 0.1438 / 0.1288; selected `unfrozen last 2 decoder layers + new heads` at `best_epoch` 1 (adapt 195.6 s); verdicts AP@0.5 improved, mAP worse; reload parity exact (0.331495 both ways); evidence `docs/execution-evidence/2026-10-09-770fa1d/` (executed notebook SHA-256 `de815d1da5b1…`, `run_summary.json` `77d2e78601a1…`, `exec.log` `9dc7569d83f3…`). Optional journeys not exercised |
| 2026-09-19 | `35d1465` / `250740ff` | Kaggle Tesla T4 (`kurtvalcorza/dimer-nb2-table-transformer-detection` v3; image `torch 2.10.0+cu128` / `transformers 5.0.0` before the pinned install, `torch 2.14.0+cu130` / `transformers 4.57.6` after, Python 3.12.13, `cuda:0`) | Default sample path, `Run all` from a fresh interpreter with an empty Hugging Face cache and no repository checkout (blob SHA-1 verified against GitHub before execution) | 1078.1 s | **PASSED only after a manual restart** — 11/11 code cells ok (1 restart after install cell), so not a one-pass `Run all` and not promotion evidence (REL2/RUN10; review finding TTD-M1); 131 files, 245 MB staged from the Hub into a clean cache; comparison {ap50: {fixed_box_prior: 0.0266, zero_shot: 0.0967, frozen_policy: 0.3179, selected_policy: 0.3315}, ap75: {fixed_box_prior: 0, zero_shot: 0.0017, frozen_policy: 0.0681, selected_policy: 0.0659}, map: {fixed_box_prior: 0.0054, zero_shot: 0.029, frozen_policy: 0.1438, selected_policy: 0.1288}, mean_best_iou: {fixed_box_prior: 0.3155, zero_shot: 0.4887, frozen_policy: 0.5968, selected_policy: 0.6036}, recall_at_0.5: {fixed_box_prior: 0.1154, zero_shot: 0.0385, frozen_policy: 0.6923, selected_policy: 0.6538}, precision_at_0.5: {fixed_box_prior: 0.12, zero_shot: 0.2, frozen_policy: 0.1406, selected_policy: 0.1241}, recall_at_0.9: {fixed_box_prior: 0.1154, zero_shot: 0.0385, frozen_policy: 0, selected_policy: 0}, loss: {frozen_policy: 2.52, selected_policy: 2.517}, delta_vs_frozen: {ap50: 0.0136, ap75: -0.0022, map: -0.0149}, delta_vs_zero_shot: {ap50: 0.2348, ap75: 0.0642, map: 0.0998}, selected_policy: unfrozen last 2 decoder layers + new heads}; reload parity {queries_identical: True, ap50_in_memory: 0.3315, ap50_reloaded: 0.3315, classes_identical: True}; run summary and executed notebook archived under `.agent/backups/kaggle-e2e-2026-09-19/out/dimer-nb2-table-transformer-detection/v3/evidence/` in the workspace |
| 2026-09-19 | `82fe721` / `5bae31f9` | Local pre-flight harness (Windows, CPython 3.12.10, CPU float32, `torch 2.14.0+cu130` with `CUDA_VISIBLE_DEVICES=-1`, `transformers 4.57.6`, `timm 1.0.29`) | Default sample path (install skipped, pins pre-installed → three carried modules → inline manifest assert → `stage_missing_files` fetched 0 of 4 entries because the snapshot was pre-staged → `verify_snapshot` 4 files / 115,320,191 B → `from_pretrained` on CPU → `fetch_corpus` served from the pre-staged cache after its 121 digest checks → 121 photographs read, 72 / 24 / 25 drawn by whole products with `check_split_disjoint` clean, digests `075316de…` / `c7263afb…` / `b335035f…` → four dataset refusals → input manifest with the threshold refusal → `detect` on `test-000` (949×1280, 0.19 s) with all four sanity checks `True`, 0 detections at 0.9 and 1 at 0.05 → `evaluation_report` **`sample-sanity`**, `box_iou` 0.474 → fixed-box prior → zero-shot → new heads (67.8 s incl. feature caching) → unfreeze ladder (117.4 s) → validation + test evaluation → before/after render + preview → adapter export → reload parity) | 286.6 s | **PASSED** — 11/11 code cells; fixed-box prior AP@0.5 0.0266 / mAP 0.0054; zero-shot 0.0967 / 0.0290 (mean best IoU 0.489); frozen policy 0.3764 / AP@0.75 0.0738 / mAP 0.1545 (set loss 2.544; validation loss 3.418); `adapt`: 133,126 head + 3,157,504 decoder-layer parameters of 28,799,431, validation loss 3.418 (heads) → 3.350 → 3.305 → 3.292 with AP@0.5 0.200 → 0.184 → 0.199 → 0.216, selected `unfrozen last 2 decoder layers + new heads` at `best_epoch` 3; **selected policy on the test split 0.3975 / 0.1337 / 0.1626 (Δ +0.021 AP@0.5, +0.060 AP@0.75, +0.008 mAP vs the heads; +0.301 AP@0.5 vs the checkpoint)**; recall 0.038 at 0.9 and 0.654 at 0.5; before/after best IoU on three test photographs 0.348→0.356, 0.580→0.572, 0.581→0.588; adapter 13,169,120 B / 60 tensors, SHA-256 `c29ce12a…`; reload parity exact (query scores identical, AP@0.5 0.397478 both ways); six exports written. Pre-flight; hosted clean-runtime run still required |
| 2026-09-14 | `0a86159` / `7a62e8eff1a9` (`TASK-INFERENCE`, superseded) | Kaggle CPU (`kurtvalcorza/dimer-nb2-table-transformer-detection` v1) | Default sample path of the inference-only notebook: synthetic 850×1100 page, `stage_missing_files` fetching the four manifest entries from the Hub, `verify_snapshot`, `detect` → 2 `table` boxes (0.9985 / 0.9973), `evaluation_report` `sample-sanity` with `box_iou` 0.80 / 0.66, 5 exports | 228.7 s | **PASSED** — 8/8 code cells, 10 files, 115 MB staged; history only |
| 2026-09-13 | working tree of the initial build (blob `410df1003fef`, commit `1cd378a`; `TASK-INFERENCE`, superseded) | Local Windows-venv harness, Python 3.12, torch 2.14.0+cu130, transformers 4.57.6, timm 1.0.29 | Default synthetic path, all 8 code cells | 19.9 s | PASS — pre-flight only; history |

### 2026-12-03: hosted runs of blob `5a10df6c` (PR #13), and why the held-out numbers changed

**Runs.** Both runs executed PR #13 head `d0a29fb8e66897eb8097fae7d446494f756df25f`, notebook blob `5a10df6c8e8567d6ff75412245d40ebe02ffcf43` (generated at `88217e3`), fetched at the full SHA and Git-blob verified. They ran on fresh Colab Tesla T4 sessions (`suite-table-d0a29fb-6f07`) with Colab CLI 0.8.0 (`colab exec -f`; the version is the one installed, not recorded in the run files). This is sequential CLI execution, not a browser `Run all`. Each `run_summary.json` records `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true, and the SHA-256 of each executed notebook equals the summary's `executed_sha256`.

- **Default path** (15:15:34 UTC start, 822.1 s): 13/13 code cells, 0 errors. All 121 photographs were fetched from `images.openfoodfacts.org` and matched their pinned SHA-256. Held-out test, 25 photographs:

  | | AP@0.5 | AP@0.75 | mAP |
  |---|---:|---:|---:|
  | fixed-box prior | 0.0266 | 0.0 | 0.0054 |
  | zero-shot | 0.0967 | 0.0017 | 0.029 |
  | frozen policy | 0.3912 | 0.1001 | 0.1498 |
  | selected policy | 0.3712 | 0.0865 | 0.1452 |

  The selected policy is the unfreeze of the last 2 decoder layers plus new heads, best epoch 2. Reload parity is exact (AP@0.5 in memory and reloaded both 0.371249).
- **Scripted DAT20 refusal** (15:30:36 UTC start, 120.0 s): `USE_BYOD = True` and `BYOD_PATH = '/etc'`, set by `--set` on a copy. The run copy was cut right after cell `table_transformer_detection-16`, dropping 20 cells (6 of them code cells). The cut copy is `run_copy.ipynb`, SHA-256 `52d8f4f92b192cc69cad0ff3d2c5c73b9a9e46ed9ca56ed86c490a713e3b93f1` (Git blob `c22cbb96`). The 6 earlier code cells ran without error. The refusing cell's only error output has `ename` `IsolatedCellRefusal`, and it printed exactly one line, with no traceback:

  ```text
  Refused: etc: BYOD folder must contain boxes.csv; fix the input and run this cell again (the earlier results of this session were removed).
  ```

**Comparison with the last completed default run** (2026-11-02, `db87138`, blob `904376f9`, evidence in `execution-evidence/2026-11-02-db87138/`). Every text output line was compared after removing durations and progress bars: 64 lines each. The fixed-box prior and zero-shot lines, the split sizes and the validation-split digest are identical. Three things differ:

- the train-split and test-split digests (`075316de…` → `3bb39901…`, `b335035f…` → `de7057ee…`);
- every value downstream of training: head loss 1.0115 → 0.9823, frozen-policy test AP@0.5 0.3179 → 0.3912, selected 0.3315 → 0.3712;
- the photograph URLs, and the source revision.

The 2026-10-09, 2026-10-29 and 2026-11-02 runs had printed identical numbers. Training on this split is deterministic, so the change is not run-to-run noise.

**Cause (reproduced offline).** The split digests hash the decoded, downscaled pixels (`samples.dataset_digest`), so the input pixels changed although every fetched file matched its pinned SHA-256. Between `db87138` and `4436ac0` the only change to the photograph path was the Pillow lock upgrade, 11.3.0 → 13.0.0 (PR #12, `692f76d`); PR #13 changes only the host and the retries.

Each pinned photograph was decoded and downscaled exactly as `samples.py` does it (`convert("RGB")`, then `resize(..., Image.LANCZOS)` to a longest side of 1,280 px) under both versions, on Python 3.12 without the model.

- 118 of the 121 photographs give identical pixels.
- Three tall photographs differ: `0021000653218_1` (455×2000), `0018627703211_3` (332×1360) and `0063667090067_4` (648×2000).
- Their decoded pixels are identical. Only the LANCZOS downscale differs: 203,947, 112,529 and 190,784 pixels, by at most 17, 2 and 18 intensity levels (mean 0.25, 0.16 and 0.18).

Slightly different training inputs give slightly different deterministic results. The new numbers are therefore those of the notebook as locked on `main` since PR #12. They are not caused by PR #13, and they are not a regression of the pipeline: the training split has only 72 photographs, and the test split has 25.

**Blob `d7007f1a`** (`main` at `4436ac0`, the first blob locked to Pillow 13) never completed on a hosted runtime. Three Colab T4 attempts on 2026-11-03 stopped at the photograph fetch in cell `table_transformer_detection-16` with a connection reset (errno 104) or timeout (errno 110). `_fetch_with_backoff` then retried only HTTP 429/5xx. PR #13 retries connection failures too.

**Local-path redaction.** Local paths were replaced byte-wise by `<local-run-dir>` before the first commit (2 replacements in each `exec.log`, nothing else changed). Each executed notebook and the run copy were checked against their `run_summary.json` before any edit.

| File (under `docs/execution-evidence/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `2026-12-03-d0a29fb/table_transformer_detection_colab_d0a29fb_colab-cli-t4_default.ipynb` | `5039201d7906ed06aadfdd369992df6c2dd9c5c6ec5fd7f70b8d8cae0a7c2358` | unchanged, no local path |
| `2026-12-03-d0a29fb/table_transformer_detection_colab_d0a29fb_colab-cli-t4_default_exec.log` | `be0929aafb67e4407c5e395d5772dd59bb67100e1aedea738b0e50bd1d1e4741` | `9b35706f08034d89847e49a53a81c7cfd70b146c89cce9fd2b6c3121f34d3ed2` (2 local-path replacements) |
| `2026-12-03-d0a29fb/table_transformer_detection_colab_d0a29fb_colab-cli-t4_default_run_summary.json` | `67e79d6c1bb64981267bb0897dbecfbeef289ce300858c44fcb76a4609515b42` | unchanged, no local path |
| `2026-12-03-d0a29fb/table_transformer_detection_colab_d0a29fb_colab-cli-t4_refusal.ipynb` | `cb154768f9c6c7465208583eb38f301a12a47d1e089aeb36594cf04f6c8e3ae8` | unchanged, no local path |
| `2026-12-03-d0a29fb/table_transformer_detection_colab_d0a29fb_colab-cli-t4_refusal_exec.log` | `745cd6610dca09f58d7faa726fdc665d3e7a4ecd39ce1486edcc5cac3a50f2f8` | `292992b6a64b6d92f35f3c12eede363b99887279aca2706f49a129fb886592ad` (2 local-path replacements) |
| `2026-12-03-d0a29fb/table_transformer_detection_colab_d0a29fb_colab-cli-t4_refusal_run_summary.json` | `b6a9ea9d609826999c1bfc2c3cb073b82eaf4c90d928f94166ac511135fbc9aa` | unchanged, no local path |
| `2026-12-03-d0a29fb/table_transformer_detection_colab_d0a29fb_colab-cli-t4_refusal_run_copy.ipynb` | `52d8f4f92b192cc69cad0ff3d2c5c73b9a9e46ed9ca56ed86c490a713e3b93f1` | unchanged, no local path |
| `2026-11-02-db87138/table_transformer_detection_colab_db87138_colab-cli-t4_default.ipynb` | `7cd36c81d7313d524e8965945cc2363cc2f382c199b40aff5a90b6a204ea36e9` | unchanged, no local path |
| `2026-11-02-db87138/table_transformer_detection_colab_db87138_colab-cli-t4_default_exec.log` | `3081ed41303e6dbda6a8a30cf477ae5c47e57d5f121c3944f5bc989adb03ab99` | `8b7841ca2f62505ba5bfca2f90f42c90b47511b9e9e8ba0bbd416ceac45a9ba8` (2 local-path replacements) |
| `2026-11-02-db87138/table_transformer_detection_colab_db87138_colab-cli-t4_default_run_summary.json` | `af339ff5605e39e3ee2ecf84e36157ff81b0cd89be862f02c789481fc0dff3a8` | unchanged, no local path |

Not exercised by these runs: an accepted BYOD input (REL12) and a browser `Run all` of the interactive journeys (REL2); these runs close neither.

## Current status

**Candidate.** The current blob `5a10df6c` (PR #13, generated at `88217e3`: the sample photographs are fetched from `images.openfoodfacts.org` and a connection reset or timeout is retried) passed on a hosted Colab Tesla T4 on 2026-12-03 (Colab CLI 0.8.0 sequential execution, not a browser `Run all`): its default path (13/13 code cells, one pass, no restart, 0 errors; held-out AP@0.5 frozen 0.3912 / selected 0.3712, mAP 0.1498 / 0.1452; reload parity exact) and its scripted DAT20 refusal (`USE_BYOD=True;BYOD_PATH='/etc'`: exactly one `Refused:` line at cell `table_transformer_detection-16`, no traceback, earlier cells clean, VM released). These held-out numbers differ from the earlier record (0.3179 / 0.3315, mAP 0.1438 / 0.1288, identical across the 2026-10-09, 10-29 and 11-02 runs) because the Pillow 13.0.0 lock upgrade (PR #12) downscales 3 of the 121 photographs slightly differently and training is deterministic (reproduced offline; see `docs/release-verification.md`). REL12 (a hosted BYOD run) and REL2 (a browser `Run all`) stay open for this blob. History (REL14): blob `904376f9` (`db87138`) passed its default path on 2026-11-02 with the earlier numbers; blob `d7007f1a` (`main` at `4436ac0`, the first locked to Pillow 13) never completed, because three hosted attempts on 2026-11-03 stopped at the photograph fetch (connection reset / timeout). Blob `1829d8db` (code commit `67bfde0`) shows a refused BYOD input as one `Refused: <file>: <reason>` line with no traceback, removes the earlier run's results from the session and this notebook's exports from `outputs/`, and stops Run all at that cell, while genuine failures keep their traceback (NOTEBOOK_SPEC DAT19/DAT20); on 2026-10-29 its default path (13/13 code cells, one pass, no restart, 0 errors) and its scripted DAT20 refusal (`USE_BYOD=True;BYOD_PATH='/etc'`: exactly one `Refused:` line at cell `table_transformer_detection-16`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI sequential execution, not a browser `Run all`; see "Recorded executions" in `docs/release-verification.md`), and the hosted runs of earlier blobs are history for it (REL14). Before that change: The 2026-09-19 Kaggle T4 run of `35d1465` / blob `250740ff` needed a manual restart after the install cell, so it is not a one-pass `Run all` and not promotion evidence (review finding TTD-M1), so the Release-grade label that rested on it is withdrawn. For the 2026-10-05 review-fix revision, the blob `ce92c2e9cd95` (commit `770fa1d`; now REL14 history) completed one pass with no restart and 0 errors on a fresh Colab Tesla T4 on 2026-10-09 (Colab CLI sequential execution, 13/13 code cells, 1126.8 s; isolated `uv` environment, 48 locked packages; held-out AP@0.5 frozen 0.3179 / selected 0.3315, mAP 0.1438 / 0.1288; reload parity exact). The REL12 BYOD journeys have not been run on a hosted runtime; until they are, the status stays Candidate. Any later change to the carried modules or to the notebook produces a new blob that needs its own recorded run.
