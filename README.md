# Cognitix — Zero-Shot to Edge

No-code platform for video analytics. A person who knows their object, but not ML, describes the task in plain words,
checks the labels Claude proposes on real video frames, fixes mistakes where they see them, and gets a versioned
dataset, a locally trained detector and a CPU runtime package that runs without Claude.

Demo video: <!-- TODO: paste link to the demo video -->

## Who it is for and what problem it solves
**User:** a warehouse or site manager who knows the operation but not ML. They type: *«Отмечай моменты, когда
погрузчик въезжает в пешеходную зону. Стоящий рядом погрузчик событием не считай»*.

**Problem:** today this needs an ML engineer, weeks of manual labeling and custom code. Cognitix separates
**what to detect** (forklift → detector + tracker) from **when it is an event** (the forklift's floor point moves from
outside into the zone polygon; staying inside never re-fires), so the rule can be changed without retraining and the
final model runs offline on a CPU.

## What is implemented and what is not
| Stage | What the user can do in the UI | Status |
|---|---|---|
| Describe | Type the task; Claude (planner) returns an editable spec: objects, event interpretation, exclusions; asks one question that is answered by **drawing the zone on a frame** | done |
| Discover | See diverse keyframes, **frame count and cost estimate before labeling**, set a project spend limit, run Claude VLM labeling (cached per frame + spec version + model + prompt version) | done |
| Validate | Big frame, timeline with disputed marks, thumbnail strip; accept / fix (drag box or handles) / reject / add missed box; disputed frames first; keyboard (A, R, B, N, ←/→, Tab, Enter, Ctrl+Z); original Claude box and user edit shown side by side; per-frame history | done |
| Dataset | Versioned export: YOLO layout + COCO JSON + `manifest.json` with source, frame, timecode, original and corrected box; train/val split by contiguous time blocks | done |
| Improve | Zone + rule editors; tracks from verified boxes (OpenCV MIL); events with thumbnail and timecode; clip −3 s…+3 s; "false positive" (detection error → frame queued for next dataset; rule error → rule editor); "missed event" on the timeline. Changing zone/rule re-checks events on cached tracks **without retraining** | done |
| Train | Real local YOLO11n fine-tune on CPU (ultralytics), real validation metrics, Claude ML-engineer plan | done (detection only) |
| Deploy | Versioned zip: ONNX model, preprocessing, classes, zone + rule, runtime, `run.py`; **measured** latency/FPS on this CPU and an offline run of the package on the project video | done (CPU only) |
| Real-data project | Same pipeline on real forklift clips from the Safe and Unsafe Behaviours dataset (`scripts/fetch_demo_data.ps1`); the 4 test clips are downloaded separately and are not part of the training video | results below, filled in after the real run |
| Not in this version | U-Net / ResNet training, Jetson / Raspberry Pi targets, several videos per project, auth, multiple users | not done |

The synthetic demo video is a **rendered scene**; every project using it is marked «ДЕМО-ДАННЫЕ» in the UI.

### Results on real clips
<!-- RESULTS: filled in by lead after the real run -->
| clip | events found | expected (visual) | false positives | misses |
|---|---|---|---|---|
| | | | | |

Speed: <!-- RESULTS: ms/frame on <CPU> -->

## Run from a clean clone (Windows, PowerShell)
Requirements: **Python 3.13**, **Node 22**, **ffmpeg on PATH** (`winget install Gyan.FFmpeg`, then open a new
terminal), an Anthropic API key. All commands are run from the repository root.

1. Get the code and create a virtual environment:
   ```powershell
   git clone https://github.com/Alem-AI-Hackathon/hack-f34f511c-cognitix cognitix; cd cognitix
   python -m venv .venv
   ```
2. Install the backend (the ML file pulls CPU torch + ultralytics for the Train stage; without it everything except
   Train works and the UI says so):
   ```powershell
   .\.venv\Scripts\pip install -r backend/requirements.txt -r backend/requirements-ml.txt
   ```
3. Install the frontend:
   ```powershell
   npm --prefix web install
   ```
4. Configure keys (put at least `ANTHROPIC_API_KEY` into `.env`; all variables are listed in `.env.example`):
   ```powershell
   Copy-Item .env.example .env
   ```
5. Optional, for the real-clip scenario: download the clips (10 files, ~160 MB, CC BY 4.0) and build the training video
   `data/external/safety-clips/forklift_train.mp4` (1920x1080, 25 fps, 55.24 s). Existing files are skipped, so the
   script can be rerun. The synthetic demo video needs no download.
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts/fetch_demo_data.ps1
   ```
6. Start the backend and the frontend in two terminals:
   ```powershell
   .\.venv\Scripts\python -m uvicorn cognitix.api:app --app-dir backend --host 127.0.0.1 --port 8000
   ```
   ```powershell
   npm --prefix web run dev
   ```
7. Open http://localhost:5173. The first training run downloads `yolo11n.pt` (~5 MB).

Tests: `.\.venv\Scripts\python -m pytest backend -q` (the end-to-end training test runs with `COGNITIX_SLOW=1`).
Type check: `npm --prefix web run typecheck`.

## 3-minute check
### A. Synthetic demo (no download)
1. Start screen → «Пример: погрузчик и пешеходная зона» → «Нет видео под рукой — взять демо» → «Начать».
2. Describe: Claude's spec appears (~10 s). Answer its question by clicking 4 corners of the hatched area → «Сохранить зону».
3. Discover: check frame count and cost (~$0.01 per frame measured), set limit `2` → «Разметить 16 кадров».
4. Validate: drag an edge of a box → it turns «исправлено», the dashed Claude original stays visible, the queue counter drops.
   Press A / N to accept and move on; Ctrl+Z undoes. **Reload the page**: same frame, same correction, history shows it.
5. «Собрать и экспортировать» → download the zip (data.yaml, labels, COCO, manifest with the original vs corrected box).
6. Improve → «Построить треки и найти события» → 2 events (00:03.68, 00:15.84) for the moving forklift, none for the parked one.
   Move a zone corner → events are re-checked instantly, no retraining.
7. Train → «Обучить локально» (100 epochs ≈ 4–6 min on CPU); Deploy → «Собрать пакет и замерить» → latency measured
   on this CPU and an offline run of the package. Measured here on the demo video (i7-13650HX): ~22–30 ms/frame; the
   100-epoch model finds the same 2 entries (00:03.24, 00:15.48) on its own, without the annotations.

### B. Real clips (after step 5 of the run section)
1. Create a new project with the task: *«Отмечай моменты, когда погрузчик въезжает в зону. Стоящий в зоне погрузчик
   повторным событием не считай.»* and upload `data/external/safety-clips/forklift_train.mp4`.
2. Describe → video card: enter the clip boundaries (field «Склейки роликов») `13.0, 23.1, 34.1, 41.2, 51.2` and the
   source line, press «Сохранить». Tracks never run across cuts; validation takes whole clips (41.2–55.2 s).
3. Draw the zone on a frame when Claude asks for it (or in Improve → «Зона»).
4. Discover: set «Сколько кадров выбрать» to 72 → «Выбрать заново», check the frame count and cost estimate, set a
   spend limit, run Claude labeling.
5. Validate the proposals (accept / fix / reject / add), build the dataset, Train with a 15-minute time budget,
   Deploy → build the package.
6. Run the model on the test-only clips and look at the saved frames:
   `.\.venv\Scripts\python scripts/eval_clips.py <project_id> data/external/safety-clips/3_te1.mp4 data/external/safety-clips/7_te1.mp4 data/external/safety-clips/0_te1.mp4 data/external/safety-clips/4_te1.mp4`
   (event frames and a contact sheet go to `data/eval/<project_id>/<clip>/`).

## Architecture
```
web/ (Vite + React + TS)  --/api-->  backend/cognitix (FastAPI)
  service.py   pipeline stages; every edit stored as a revision (before/after) -> undo, history, provenance
  agents.py    Claude roles with structured outputs: planner, labeler (VLM), engineer, copilot
  llm.py       role -> key slot (1..3, editable), spend from API usage, per-key / shared-pool / per-project limits, cache
  jobs.py      background jobs with progress in SQLite; "interrupted" after a crash, resumable
  video.py     probe, H.264 preview, diverse keyframe selection
  tracking.py  tracks from verified boxes (OpenCV MIL), cached per run
  events.py    zone-entry rule, pure Python, shipped inside the edge package too
  export.py    YOLO / COCO / manifest
  ml/          YOLO training, ONNX runtime (numpy + cv2 + onnxruntime only), package builder
data/ (git-ignored): SQLite, frames, datasets, runs, packages, downloaded clips
```
Environment variables: see `.env.example`. Keys stay on the server; the UI only sees slot numbers and spend.

## Limitations
- **Single-user local app, no auth.** The server binds to 127.0.0.1; it rejects foreign `Host` headers (DNS
  rebinding) and cross-origin writes, but there are no accounts or roles.
- **Detection only, CPU only.** Training is YOLO11n detection; the edge package runs on a CPU via ONNX Runtime.
  No segmentation/classification models, no Jetson / Raspberry Pi builds.
- **Test clips come from the same cameras as the training clips.** The real-clip results therefore overestimate how
  well the model generalises to a new site or camera.
- **The demo video is synthetic** (a rendered scene) and is marked as demo data in the UI; real footage is harder.
- **Tiny datasets give inflated metrics.** mAP on a handful of validation frames says little; the UI warns about it,
  and event counts from the edge run are the more honest check.
- **Claude labels must be reviewed by a human.** The VLM proposals are a starting point; the Validate stage exists
  because they contain wrong and missed boxes.

## Data source
Safe and Unsafe Behaviours dataset, O. Önal and E. Dandıl, CC BY 4.0, https://doi.org/10.17632/xjmtb22pff.1

Clips are downloaded from the Voxel51 mirror on Hugging Face by `scripts/fetch_demo_data.ps1` and are not stored in git.

## How Claude Code was used (real cases from this build)
1. **VLM boxes had the wrong Y axis.** The labeler first returned boxes in 0..1000 normalised coordinates. Comparing
   the first real response with the demo's ground-truth boxes showed X matched within 1%, but every Y was scaled by
   ~0.57 (the model normalised both axes by width). Fix: ask for pixels of the image as sent, state its size in the
   prompt, normalise on the server, bump the prompt version so stale cache entries are not reused. After the fix,
   boxes match ground truth within ~1%.
2. **Independent review of the train/deploy module.** A sub-agent built `ml/` in parallel against a written contract;
   its report flagged that ultralytics fires the epoch callback one extra time from final validation ("epoch 4 of 3")
   and that the base weights download into the process cwd. Both were handled (filtered callback, weights cached in
   `data/weights`).
3. **Exported dataset was not portable.** The downloaded zip's `data.yaml` carried an absolute path of the build
   machine; the archive now gets `path: .` while the local copy used for training keeps the absolute path.
4. **Under-training caught by measuring, not by metrics.** The first 30-epoch model reported mAP50 = 1.0 on 3 val
   frames, but the packaged runtime produced 38 events instead of 2. Checking the ONNX decoder against ultralytics'
   own prediction proved the decoder right and the model wrong (it boxed the wall racks): 30 epochs on 13 images is
   only 30 optimiser steps. At 100 epochs the edge run finds exactly the 2 real entries. The UI now defaults to 100
   epochs and warns that tiny datasets give inflated metrics.
5. **Independent security review found a code-execution path.** A reviewer agent showed that a class name with a
   newline could add a `download:` key to `data.yaml`, which ultralytics executes. Class ids are now restricted to
   `[a-z0-9_]{1,40}` and `names` is written as JSON; Host/Origin checks close DNS rebinding against localhost.

Commits: <!-- lead adds links -->
