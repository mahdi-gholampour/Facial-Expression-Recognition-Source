# Real-Time Facial Expression Recognition

An undergraduate computer engineering research prototype for tracking faces across frames and stabilizing the classifier's visible-expression labels over time. It records when the model actually runs and when a track carries forward its last observation.

## What the saved run verifies

The sanitized validator report covers **214 face observations on one track**, with **25 fresh inference events** and **three stabilized label changes**. It records zero switches on carried-forward rows, zero under-confirmed switches and zero invalid update rows.

| Observation type | Effect on the label |
| --- | --- |
| First valid fresh inference | Initializes the probability EMA and accepts the initial label. |
| Later fresh inference | Updates the EMA. A new label needs three consecutive fresh confirmations. |
| Carried-forward observation | Retains the prediction between scheduled inferences. It does not advance confirmation. |

[Sanitized validator JSON](docs/real-video-validation.json) · [Verification record](docs/verification.md) · [Offline test output](docs/offline-test-results.txt)

The video result is owner-recorded and concerns temporal invariants on one input. The public evidence provides aggregate counts and invariant results. It cannot support a reconstructed event timeline, an accuracy claim or any measurement of frame rate or compute savings. Work/Codex checked the aggregate and ran the offline tests.

## Engineering design

- Face detection using an SSD/Caffe model, per-face bounding boxes and IoU-based track association.
- Face-crop expansion and CLAHE luminance preprocessing.
- Batched classifier inference on CPU, with configurable time-based inference intervals and reused predictions between inference events.
- Exponential moving average (EMA) of probability vectors, initialized directly from the first inference. Default video/webcam alpha is 0.65.
- A state machine that accepts the initial valid label immediately and requires three consecutive **fresh inference events** for subsequent label changes. Carried-forward frame rows do not advance the count.
- CSV and JSON evaluation records separating direct model, calibrated, EMA and stabilized outputs; a standalone validator checks temporal invariants.

The pretrained classifier is `mo-thecreator/vit-Facial-Expression-Recognition`. The supported expression labels in the original code are angry, disgust, fear, happy, neutral, sad and surprise. These labels represent model predictions of visible expressions, not reliable measurements of a person's internal emotions.

## Architecture

```mermaid
flowchart TD
    A[Authorized local input] --> B[OpenCV face detection and tracking]
    B --> C[Crop and CLAHE]
    C --> D[Scheduled batch ViT inference]
    D --> E[Probability EMA and label heuristics]
    E --> F[Fresh-inference label stabilizer]
    F --> G[Local visualization and evaluation records]
    G --> H[Offline log validator]
```

## Reproduce the offline tests

From the repository root, create a Python environment or use an existing compatible one:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-test.txt
python -m unittest discover -s tests -v
```

These tests need NumPy only; they do not download or load neural models. Runtime dependency versions are not pinned because the owner did not supply a complete environment lockfile.

## Local research reproduction

The original application requires the packages in `requirements.txt`, a GUI-capable OpenCV installation, the pretrained ViT model (cached for offline execution), and authorized local copies of the following detector files:

```text
face_dnn/deploy.prototxt
face_dnn/res10_300x300_ssd_iter_140000.caffemodel
```

Model assets, recordings and generated output are deliberately excluded. Before running any video or webcam session, review the original defaults: the code can save full frames and face crops when its optional alert logic fires. For a privacy-preserving demo, disable `ALERT_ENABLED`, `SAVE_SCREENSHOT_ON_ALERT`, and `FREEZE_ON_ALERT` in a local working copy before execution, and use only consented media. These are configuration changes, not changes to the archived tested source.

With the original dependencies and local model assets available:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLBACKEND=Agg python webcam_emotion_stage1_final.py video /path/to/authorized-video.mov

python validate_stage1_run.py evaluation_outputs/<run-directory>
```

The application also supports `image` and `webcam` modes. In video mode, let the run finish before validating its generated logs. Do not commit the media, face crops, timelines, prediction logs or local model files.

## Verification

| Check | Result |
| --- | --- |
| Offline software tests | 12 passed in the review environment and on the owner's Mac |
| Original local video run | Completed with offline cached models (owner-reported) |
| Logged face observations / distinct track IDs | 214 / 1 |
| Fresh inference events | 25 (11.68% of rows) |
| Stabilized label changes | 3 |
| Changes without fresh inference | 0 |
| Changes without required consecutive confirmations | 0 |
| Invalid update rows / reported issues | 0 / 0 |
| Temporal log validation | PASS (owner-reported) |

See the [local verification record](docs/verification.md), [sanitized validator report](docs/real-video-validation.json), and [offline test output](docs/offline-test-results.txt).

The row ratio is not classification accuracy, frames per second or measured latency savings. The video result establishes execution and selected temporal properties on one sample with one track ID. It does not establish independent accuracy, multi-face performance, demographic robustness or generalization. Historical ablation/academic figures predate the corrected implementation and are not attributed to this run.

## Limitations and responsible use

- Inference scheduling and the original plotted timelines depend on processing wall time; the structured CSV separately records source-video time. These clocks must not be conflated in evaluation.
- The original display score represents the current EMA top prediction and may differ from the score of the stabilized label; the structured log records both separately.
- The log validator checks temporal invariants, not ground-truth labels or exact numerical EMA values for every event. The latter is covered by targeted unit tests.
- This project is a research prototype for consensual demonstration, not a system for surveillance, personnel assessment, safety decisions or inferring intent from faces.
- Use only independently authorized model files and consented local media. The [source publication record](SOURCE-PUBLICATION.md) lists the separate inputs and evidence limits. No model weights, source video, identifiable output or unpublished manuscript are included. No open-source license is asserted.

## Repository contents

- `webcam_emotion_stage1_final.py` — recovered original October revision.
- `temporal_logic.py` — isolated EMA and stabilizer helpers.
- `validate_stage1_run.py` — offline CSV/metadata validation.
- `tests/` — original 12 regression and validator tests.
- `docs/` — sanitized verification evidence and scope.
- `README_FIRST_STEP_FA.md`, `CHANGES_AND_TESTS_FA.md` — original Persian revision notes (historical status, superseded by the current verification record).

## Local verification shortcut

Run `make verify` after installing the dependencies described above. The overview summarizes recorded evidence; it does not certify new execution or production readiness.

## Project history and contribution

This was Mohammad Mahdi Gholampour's undergraduate capstone. The public edition recovers the October 23, 2026 revision, which corrects EMA initialization and the observation unit used for switching labels. The upstream ViT classifier and detector assets are separate from the capstone and are required locally for inference. Public-source packaging and Work/Codex checks are later portfolio work. The historic media, unpublished manuscript and model files are excluded. The labels describe the classifier's visible-expression categories.
