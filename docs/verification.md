# Verification record — December 3, 2026

## Provenance

Recovered `Q1_Stage1_EMA_Stabilization_Fix.zip` dated October 23, 2026. All five Python source/test files and two historical Persian notes are preserved byte-for-byte; generated Python bytecode is excluded. See `source-sha256.txt`. The README, dependency lists, ignore rules and this verification record are new portfolio documentation.

## Independent offline review

The original 12 tests were rerun on the packaged source. The tests cover first-inference EMA initialization, subsequent standard EMA update, alpha bounds, fresh-inference-only label changes, required consecutive confirmations, resetting candidate state, and positive/negative validator examples. See `offline-test-results.txt`. Python syntax checks were also performed. No actual model or private recording was loaded in the review environment.

## Owner-reported local Mac run

The owner extracted the recovered archive into a separate QA directory, linked the existing local `face_dnn` folder, and confirmed imports of cv2, NumPy, torch, Pillow, transformers and matplotlib. All 12 tests passed in 0.015 s. The owner then ran the original video script with `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLBACKEND=Agg`; the cached pretrained model loaded and the program reported completion, two timeline plots and four structured CSV/JSON outputs. A nonblocking slow-image-processor warning was present.

The owner ran `python validate_stage1_run.py <local-run-directory>`. The supplied validator output reported 214 rows, one distinct face/track ID, 25 fresh inference updates, 11.68% inference updates per recorded row, and three stabilized switches. No switches without fresh inference, underconfirmed switches, invalid update rows or issues were reported. Required confirmation count: three. Result: PASS. The personal run path has been omitted from the sanitized JSON record.

## Scope and gaps

The local run was not independently replayed. No source video, face images, original prediction logs, model weights, or manuscript are included. Exact runtime dependency versions and timing/throughput measurements were not supplied. The reported counts describe the saved log rather than independent ground truth. One track ID is not a multi-person benchmark. No accuracy or generalization claim follows from this test. Earlier academic experiments have not been repeated on this corrected revision; do not merge their figures with the current run. The original source includes an optional alert and screenshot behavior enabled by default; only consensual local use is appropriate. Review the README privacy guidance before using it.
