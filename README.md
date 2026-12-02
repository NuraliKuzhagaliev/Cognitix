# Cognitix — Zero-Shot to Edge

**Track: Ambitious AI-agent solution.** No-code computer vision for fixed cameras: describe what the camera should
notice in one sentence, review the boxes Claude proposes on real frames, and get a locally trained detector plus an
edge package that runs on a CPU without Claude. Claude agents audit the labels, write and smoke-test the training
code, and investigate wrong events, with a human approving every risky step.

![Cognitix start screen](docs/screenshot-home.jpg)

Demo video (1:14): [video/cognitix-launch.mp4](video/cognitix-launch.mp4)

## Quick start for absolute beginners (Windows, ~15 minutes)
You do not need to know programming. Copy each grey command, paste it, press **Enter**, wait until it finishes.

**Step 0. Install four programs (once).**
1. **Git**: https://git-scm.com/download/win → install with all default options.
2. **Python 3.13**: https://www.python.org/downloads/ → in the first installer window **tick "Add python.exe to PATH"**.
3. **Node.js 22 LTS**: https://nodejs.org → install with default options.
4. **ffmpeg**: open PowerShell (next step) and run `winget install Gyan.FFmpeg`.

Then **close and reopen PowerShell** and check that all four answer with a version number:
```powershell
git --version; python --version; node --version; ffmpeg -version
```

**Step 1. Open PowerShell.** Press the **Windows key**, type `PowerShell`, press **Enter**. A blue/black window opens.

**Step 2. Download Cognitix and go into its folder.**
```powershell
git clone https://github.com/Alem-AI-Hackathon/hack-f34f511c-cognitix cognitix
cd cognitix
```

**Step 3. Install everything (takes 3–10 minutes, lots of text scrolls by — that is normal).**
```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r backend/requirements.txt -r backend/requirements-ml.txt
npm --prefix web ci
```

**Step 4. Put your Claude key in.** You need an Anthropic API key (https://console.anthropic.com → *API Keys* →
*Create key*, it starts with `sk-ant-`).
```powershell
Copy-Item .env.example .env
notepad .env
```
Notepad opens. In the line `ANTHROPIC_API_KEY=` paste your key right after `=` (no spaces, no quotes), press
**Ctrl+S**, close Notepad. Never share or upload this file.

**Step 5. Start the server (window 1).** Run this and **leave the window open**:
```powershell
.\.venv\Scripts\python -m uvicorn cognitix.api:app --app-dir backend --host 127.0.0.1 --port 8000
```
Wait for the line `Application startup complete.`

**Step 6. Start the website (window 2).** Open a **second** PowerShell (Step 1 again), then:
```powershell
cd cognitix
npm --prefix web run dev
```
Wait for the line `Local:   http://localhost:5173/`. Leave this window open too.

**Step 7. Open the app.** In Chrome/Edge go to **http://localhost:5173**. You see the Cognitix start page.

**Step 8. First try (no video needed).** Click **Example: forklift and pedestrian zone** → **No video at hand? Use the
demo** → **Start**. Claude writes the task spec in ~10 s; then follow the stages at the top
(Describe → Discover → Validate → Train → Deploy → Improve) or the "3-minute check" below.

**Stop:** press **Ctrl+C** in both windows. **Next time:** open two PowerShell windows, `cd cognitix` in each, and
repeat only Steps 5–7.

**If something goes wrong**
| You see | Do this |
|---|---|
| `'python' is not recognized` | Reinstall Python and tick "Add python.exe to PATH", then reopen PowerShell |
| `'git' / 'node' / 'npm' is not recognized` | Install that program (Step 0), then **close and reopen** PowerShell |
| `No API key in slot 1` in the app | The key is missing in `.env` (Step 4). Fix it, then stop window 1 (Ctrl+C) and run Step 5 again |
| `address already in use` / port 8000 or 5173 busy | An old window is still running: close all PowerShell windows and start again from Step 5 |
| Page `localhost:5173` does not open | Window 2 is not running or still starting: check it shows `Local: http://localhost:5173/` |
| `Cannot reach the Cognitix server` in the app | Window 1 is not running: do Step 5 again |
| `[WinError 5] Access is denied` during Step 3 | A server is still running: close it (Ctrl+C) and repeat the install command |

## User and problem
**User:** a warehouse or site manager who knows the operation but not ML. They type: *«Отмечай моменты, когда
погрузчик въезжает в пешеходную зону. Стоящий рядом погрузчик событием не считай»*.

**Problem:** today this needs an ML engineer, manual boxes on every training frame and custom event code. Cognitix separates
**what to detect** (forklift → detector + tracker) from **when it is an event** (the forklift's floor point moves from
outside into the zone polygon; staying inside never re-fires), so the rule can be changed without retraining and the
final model runs offline on a CPU.

**What improves (measured in this repo, one real project, 72 keyframes):** the person reviewed instead of drawing —
of Claude's 67 proposed boxes, 63 were accepted unchanged, 4 corrected, 0 rejected, and the person added 5 missed boxes (72 in the dataset); Claude
labeling cost $0.61 (~$0.0085 per frame); the label auditor found 5/5 deliberately corrupted boxes in a separate
eval; the trained model runs at ~21 ms per frame on a laptop CPU with no cloud calls. A timed manual-vs-review trial
is built into the UI but was not run by a person, so time savings are not claimed.

## What is implemented and what is not
| Stage | What the user can do in the UI | Status |
|---|---|---|
| Describe | Type the task; Claude (planner) returns an editable spec: objects, event interpretation, exclusions; asks one question that is answered by **drawing the zone on a frame** | done |
| Discover | Diverse keyframes, **frame count and cost estimate before labeling**, project spend limit, Claude VLM labeling (cached per frame + spec version + model + prompt version) | done |
| Validate | Accept / fix (drag box or handles) / reject / add; disputed frames first; keyboard (A, R, B, N, ←/→, Tab, Enter, Ctrl+Z); Claude's original box and the user edit side by side; per-frame history; **auditor findings** with apply / dismiss | done |
| Dataset | Versioned export: YOLO + COCO JSON + `manifest.json` (source, frame, timecode, original and corrected box); train/val split by contiguous time blocks | done |
| Improve | Zone + rule editors; tracks from verified boxes (OpenCV MIL); events with thumbnail and timecode; clip −3 s…+3 s; "false positive" (detection vs rule error); "missed event". Changing zone/rule re-checks events on cached tracks **without retraining** | done |
| Train | Local YOLO11n fine-tune on CPU (ultralytics), real validation metrics | done (detection only) |
| Deploy | Versioned zip: ONNX model, preprocessing, classes, zone + rule, runtime, `run.py`; **measured** latency/FPS on this CPU and an offline run on the project video | done (CPU only) |
| Agents | Agents screen: live step feed (thinking summaries, tool calls, results, cost per step), human gate, cancel / resume; label auditor; ML engineer | done; agent-written full training: see Results |
| Real-data project | Same pipeline on real forklift clips from the Safe and Unsafe Behaviours dataset; 4 test clips are not part of the training video | results below |
| Object classes from the request | the planner takes classes from the user's words, not from what the frame shows ("flag safe walkway" → `person`, previously `forklift`); labeler notes follow the request language. Smoke test on `0_te1` with a people request: spec `person`, 79 Claude proposals on 16 frames ($0.23), zone, export with `names: ["person"]`. In that smoke test the proposals were accepted **without human review** and **no detector was trained on `person`**; detection quality for classes other than forklift is not measured | partly verified |
| ResNet18 frame classification | **planned, not built**: every human-reviewed frame in our projects contains a forklift (72/72 real, 16/16 demo), so there are no same-camera `no_forklift` labels; negatives from other cameras would teach "which camera", not "is there a forklift" | planned |
| U-Net segmentation | **planned, not built**: there are no masks, and boxes must not be passed off as masks | planned |
| Not in this version | Jetson / Raspberry Pi targets, several videos per project, auth / multiple users | not done |
| Event investigator agent | looks at frames around wrong/missed events, tests zone and rule changes on cached tracks (`whatif_events`, nothing saved), files the smallest fix for a human; verified on the demo project (3 turns, $0.042, no verdicts → no fix proposed) | done |
| Landing page | start screen with the real model output as hero video (`scripts/make_hero_video.py`), pipeline, agents, measured results, use cases, footer; EN/RU | done |
| Cut during the build | "Run pipeline" one-click orchestration | cut |

The synthetic demo video is a **rendered scene**; every project using it is marked «ДЕМО-ДАННЫЕ» in the UI.

## Agents and harness
Both agents run on one harness (`backend/cognitix/harness.py`, ~470 lines, no agent framework): a manual tool-use
loop on the Messages API. Developer details: [docs/agents.md](docs/agents.md).

```
 start / resume / human decision
            |
            v
   +------------------+   stop checks before every turn:
   |  model turn      |   cancelled? steps >= max (25/30)? run cost >= $25?
   |  (stream, slot k)|---- rate limit / bad key / no credit / slot budget spent
   +------------------+        -> retry on next key slot (3 slots), logged
            |  response.content appended unchanged (thinking kept)
            v
   tool_use blocks? --no--> nudge "use your tools, call finish" ----+
            | yes                                                    |
            v                                                        |
   run all tools in parallel (4 threads)                             |
            |                                                        |
            v                                                        |
   ONE user message with every tool_result (text + images) ----------+--> next turn
            |
            +-- finish  -> status done, result stored
            +-- gate    -> status waiting_human (code / plan shown in the UI)
                           approve / reject -> becomes that tool's result -> queued again
   stop_reason: refusal -> failed | max_tokens -> "continue" | pause_turn -> resend
```
- **Persistence and resume.** The full API history, tool-owned state and the pending gate live in SQLite after
  every step. On server start, running runs become `interrupted`; *Resume* continues from the stored history (an
  assistant turn whose tools never ran gets its tools executed first).
- **Logging.** Every step is a row: kind (thinking / text / tool_call / tool_result / human / error / system),
  summary, tool input and output, images, tokens, cost and key slot. The Agents screen polls this feed.
- **Budgets.** Per run ($25 cap, step limit) plus the per-key / shared-pool limits of `llm.py`.

| Agent | Tools | Human approves |
|---|---|---|
| **Label auditor** (effort `high`) | `view_frames` (≤6 frames, boxes drawn and numbered, zone overlaid), `flag_frame`, `propose_box_fix`, `check_events` (zone rule on cached tracks), `finish` | Every finding. The agent cannot edit labels; findings mark the frame disputed and wait in Validate for *apply* / *dismiss*. |
| **ML engineer** (effort `xhigh`) | `inspect_dataset`, `read_interface` (script contract + reference trainer), `write_code`, `run_smoke_test` (≤4: 1 epoch, imgsz 320, 8+4 images, ONNX loaded by the Cognitix runtime), `read_log`, `request_approval`, `start_full_training`, `finish` | The code and the full-run plan (epochs, imgsz, time budget) before full training. `start_full_training` refuses without an `APPROVED` decision. |

**Honest note on running agent-written code.** The ML agent's script runs in a separate process with a timeout,
after a static check of imports and calls, with every `*KEY*` / `*TOKEN*` / `*SECRET*` / `ANTHROPIC*` variable
removed from its environment. **This is not a real sandbox**: the process has the server user's file system and
network access, and a static check can be bypassed. The control is the human reading and approving the code
before the full run.

## How Cognitix uses Claude's capabilities
| Capability | Where |
|---|---|
| Tool use, manual loop | `harness.py`: `tool_choice: auto`, **strict** tool schemas, all tool results of a turn returned in **one** user message, tools executed in parallel |
| Vision | Labeler gets the keyframe and answers in pixels of the image as sent; auditor's `view_frames` returns rendered frames with numbered boxes and the zone, so it judges what it sees, not only numbers |
| Long context | The auditor receives **every frame and box of the project** (plus Claude's original box where a human changed it) in its first message, then decides where to look |
| Adaptive thinking + explicit effort | Agents: `thinking: adaptive` with summarized display, effort `high` (auditor) / `xhigh` (ML engineer); thinking summaries appear in the step feed. Structured roles: planner `medium`, labeler / copilot / training plan `low` |
| Structured outputs | Planner (project spec), labeler (boxes), training plan, copilot (answer + UI action) via `messages.parse` with Pydantic schemas |
| Prompt caching | Agent turns send top-level `cache_control` so the stable prefix (tools, system, earlier history) is cached between turns |
| Refusal handling | Structured calls use the server-side fallback beta (`fallbacks: "default"`); `refusal` / `max_tokens` / schema misses become readable errors; agents stop on `refusal` |
| Result cache | Labeler results keyed by frame hash + spec version + model + prompt version: reopening a project costs $0, a new spec is honestly re-labeled |
| Key slots | Roles map to up to 3 API keys with their own budgets; agents fail over between slots |

## Run from a clean clone (Windows, PowerShell)
Requirements: **Python 3.13**, **Node 22**, **ffmpeg on PATH** (`winget install Gyan.FFmpeg`, then open a new
terminal), an Anthropic API key. All commands are run from the repository root.

1. Get the code and create a virtual environment:
   ```powershell
   git clone https://github.com/Alem-AI-Hackathon/hack-f34f511c-cognitix cognitix; cd cognitix
   python -m venv .venv
   ```
2. Install the backend (the ML file pulls CPU torch + ultralytics for the Train stage and the ML engineer agent;
   without it everything except training works and the UI says so):
   ```powershell
   .\.venv\Scripts\pip install -r backend/requirements.txt -r backend/requirements-ml.txt
   ```
3. Install the frontend:
   ```powershell
   npm --prefix web ci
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

**macOS / Linux:** same steps with `python3 -m venv .venv`, `.venv/bin/pip install ...`, `cp .env.example .env`,
`.venv/bin/python -m uvicorn ...`; the clip script is PowerShell-only (or download the clips listed in it manually).

**An Anthropic API key is required for the main route.** Without it the app opens, projects can be created and
videos uploaded (keyframes are extracted), but the spec, proposals, Copilot and agents show a clear "No API key"
error, and the later stages need the spec's classes. The measured runs are documented below.

Tests: `.\.venv\Scripts\python -m pytest backend -q` (the end-to-end training test runs with `COGNITIX_SLOW=1`).
Type check: `npm --prefix web run typecheck`.

## 3-minute check
### A. Synthetic demo (no download)
1. Start screen → **Example: forklift and pedestrian zone** → **No video at hand? Use the demo** → **Start** (UI is English by default; RU toggle bottom-left).
2. Describe: Claude's spec appears (~10 s). Answer its question by clicking 4 corners of the hatched area → **Save zone**.
3. Discover: check frame count and cost (~$0.01 per frame measured), set limit `2` → **Label 16 frames**.
4. Validate: drag an edge of a box → it turns **corrected**, the dashed Claude original stays visible, the queue counter drops.
   Press A / N to accept and move on; Ctrl+Z undoes. **Reload the page**: same frame, same correction, history shows it.
5. **Build and export** → download the zip (data.yaml, labels, COCO, manifest with the original vs corrected box).
6. Agents → run the label auditor: watch it plan, look at frames and file findings; open Validate to apply or dismiss them.
7. Improve → **Build tracks and find events** → 2 events (00:03.68, 00:15.84) for the moving forklift, none for the parked one.
   Move a zone corner → events are re-checked instantly, no retraining.
8. Train → **Train locally** (100 epochs ≈ 4–6 min on CPU); Deploy → **Build package and measure** → latency measured
   on this CPU and an offline run of the package on the demo video.

### B. Real clips (after step 5 of the run section)
1. Create a new project with the task: *«Отмечай моменты, когда погрузчик въезжает в зону. Стоящий в зоне погрузчик
   повторным событием не считай.»* and upload `data/external/safety-clips/forklift_train.mp4`.
2. Describe → video card: enter the clip boundaries (field **Clip cuts, s**) `13.0, 23.1, 34.1, 41.2, 51.2` and the
   source line, press **Save**. Tracks never run across cuts; validation takes whole clips (41.2–55.2 s).
3. Draw the zone on a frame when Claude asks for it (or in Improve → **Zone**).
4. Discover: set the frame count to 72 → **Pick again**, check the frame count and cost estimate, set a
   spend limit, run Claude labeling.
5. Validate the proposals (accept / fix / reject / add), build the dataset, Train with a 15-minute time budget,
   Deploy → build the package.
6. Run the model on the test-only clips and look at the saved frames:
   `.\.venv\Scripts\python scripts/eval_clips.py <project_id> data/external/safety-clips/3_te1.mp4 data/external/safety-clips/7_te1.mp4 data/external/safety-clips/0_te1.mp4 data/external/safety-clips/4_te1.mp4`
   (event frames and a contact sheet go to `data/eval/<project_id>/<clip>/`).

To measure the auditor yourself: `.\.venv\Scripts\python scripts/eval_auditor.py <validated_project_id> 5 7` copies
the project, silently corrupts 5 boxes, runs the auditor and counts hits and false alarms.

## Results and measurements
**Label auditor** (`scripts/eval_auditor.py prj_a2124ce99293 5 7`; copy of the 16-frame synthetic demo project with
5 boxes silently corrupted: shift, shrink, grow, cut bottom, shift; run `run_b8c07eacfcb1`):
- found **5/5** corrupted boxes, each with a proposed fix close to the original box;
- **1 extra** finding, and it was a real error: a box whose top edge had been dragged down during an earlier UI test;
- 4 model turns, **$0.155**;
- the run was interrupted by a server restart after 2 turns and **resumed from its stored history** — this is how
  resume was verified.

**ML engineer** (run `run_c17303ae5931`, demo project): the first `write_code` was **rejected by the static check**;
the agent rewrote the script (213 lines); smoke test 1/4 **passed** (1 epoch, imgsz 320, 8+4 images, ONNX loaded by
the Cognitix runtime); it read the log, estimated epoch time and asked for approval: *"150 epochs max, imgsz 640,
14 min budget"*. 6 model turns, $0.319 up to the gate. That demo run was left at the gate on purpose (CPU time went
to the real project).

**ML engineer on the real clips** (run `run_27a46a3dec97`, project on `forklift_train.mp4`): again the first
`write_code` was rejected by the static check, the rewrite (195 lines) passed smoke test 1/4, and the agent asked for
*"60 epochs max, imgsz 640, 14.5 min budget"*. The user read the code and approved it in the UI; the agent then
started the full run. Ultralytics timed the first epoch and fitted 88 epochs into the budget: **880 s on CPU**,
validation on the 17 frames of the last two clips (41.2–55.2 s): mAP50 1.000, mAP50-95 0.923, precision 0.996,
recall 1.000. Validation frames come from the same camera as training frames, so these numbers overstate how the
model generalises.

**Claude VLM labeling.** Synthetic demo: boxes within ~1% of ground truth after switching to pixel coordinates;
~$0.0095 per 1024-px frame. Real clip project (72 keyframes from `forklift_train.mp4`): $0.61 for 72 frames
(≈$0.0085/frame), 67 boxes proposed, 11 frames disputed. Latency per frame: not verified for this README.

**Built-in training and edge package (synthetic demo).** YOLO11n, 100 epochs on 16 frames, CPU: 346 s. Edge package:
**22 ms/frame (45 FPS)** on a 13th Gen Intel Core i7-13650HX in an offline run; it finds the same 2 zone entries as
the annotation-based tracks.

### Results on real clips
Model: YOLO11n trained by the ML engineer agent's own script on dataset v2 of the real project (72 keyframes from
`forklift_train.mp4`: 67 Claude proposals → human review: 63 accepted unchanged, 4 corrected, 5 missed boxes added by hand (72 in total); the
label auditor flagged 3 missed forklifts and proposed 3 box fixes before the review). Evaluation zone: normalised
rectangle x 0.68–1.00, y 0.55–0.95, anchor bottom_center, rule: 2 frames outside → 2 frames inside, 5 s cooldown.
Command: `scripts/eval_clips.py prj_<id> --zone 0.68,0.55,1.0,0.95 <clips>`; event frames and contact sheets were
checked by eye.

| clip | role | events found | expected (visual) | false positives | misses |
|---|---|---|---|---|---|
| `3_te1` (10 s) | held-out, same camera | 1 (t = 2.56 s, loaded forklift drives in) | 1 | 0 | 0 |
| `7_te1` (7 s) | held-out, same camera | 0 (forklift tracked, drives away from the zone) | 0 | 0 | 0 |
| `0_te1` (15 s) | other camera, no forklift | 0 (no detections at all) | 0 | 0 | 0 |
| `4_te1` (7 s) | other camera, no forklift | 0 (no detections at all) | 0 | 0 | 0 |

Speed (ONNX Runtime, CPUExecutionProvider, 640 px input, 13th Gen Intel Core i7-13650HX): **20.8 ms/frame mean,
22.4–22.8 ms p95 (~48 FPS)** on these clips; the package benchmark on 150 frames of the training video gave
20.74 ms mean / 22.33 ms p95 / 48.2 FPS. Four short clips is a small test: this shows the pipeline works end to end,
not a measured accuracy.

**Extended run on 20 more clips** of the same public dataset (downloaded from the Hugging Face mirror, never used for
labeling or training), same model, zone and rule:

| group | clips | events found | checked by eye | false positives | misses seen |
|---|---|---|---|---|---|
| forklift, same camera | `3_te2`–`3_te8`, `7_te2`–`7_te8` (14) | 3: `7_te4` 3.81 s, `7_te6` 3.12 s, `7_te8` 2.49 s | all 3 event frames show the box bottom crossing into the zone at its left edge (x = 0.68) | 0 | none seen on 1-s contact sheets; in `7_te5` the forklift starts inside the zone and drives out, so no entry by rule |
| other cameras, no forklift | `0_te2`, `1_te1`, `2_te1`, `4_te2`, `5_te1`, `6_te1` (6) | 0 | no detections at all | 0 | — |

Speed on these 20 clips: 20.7–22.3 ms/frame mean on the same CPU. Caveats: the "expected" column is a visual check
by Claude Code of one frame per second plus the event frames, not frame-accurate ground truth; the forklift clips are
from the same camera as training; three of the entries are right at the zone boundary.

## Architecture
```
web/ (Vite + React + TS)  --/api-->  backend/cognitix (FastAPI)
  service.py      pipeline stages; every edit stored as a revision (before/after) -> undo, history, provenance
  agents.py       Claude structured-output roles: planner, labeler (VLM), training plan, copilot
  harness.py      agent loop: tools, human gate, budgets, key failover, persisted steps, resume
  agent_audit.py  label auditor agent + findings
  agent_ml.py     ML engineer agent: write / static check / smoke test / approval / full training job
  llm.py          role -> key slot (1..3), spend from API usage, per-key / shared-pool / per-project limits, cache
  jobs.py         background jobs with progress in SQLite; "interrupted" after a crash, resumable
  video.py        probe, H.264 preview, diverse keyframe selection
  tracking.py     tracks from verified boxes (OpenCV MIL), cached per run
  events.py       zone-entry rule, pure Python, shipped inside the edge package too
  export.py       YOLO / COCO / manifest
  ml/             YOLO training, ONNX runtime (numpy + cv2 + onnxruntime only), package builder
data/ (git-ignored): SQLite, frames, datasets, runs, agent runs, packages, downloaded clips
```
Environment variables: see `.env.example`. Keys stay on the server; the UI only sees slot numbers and spend.

## Limitations
- **Single-user local app, no auth.** The server binds to 127.0.0.1; it rejects foreign `Host` headers (DNS
  rebinding) and cross-origin writes, but there are no accounts or roles.
- **Agent-written code is not sandboxed.** Separate process, timeout, static check and a key-free environment reduce
  risk; they do not isolate it. Human approval before full training is the real control.
- **Detection only, CPU only.** Training is YOLO11n detection; the edge package runs on a CPU via ONNX Runtime.
  No segmentation/classification models, no Jetson / Raspberry Pi builds.
- **Test clips come from the same cameras as the training clips.** The real-clip results therefore overestimate how
  well the model generalises to a new site or camera.
- **The demo video is synthetic** (a rendered scene) and is marked as demo data in the UI; real footage is harder.
- **Tiny datasets give inflated metrics.** mAP on a handful of validation frames says little; the UI warns about it,
  and event counts from the edge run are the more honest check.
- **Claude labels must be reviewed by a human.** The VLM proposals are a starting point; the Validate stage exists
  because they contain wrong and missed boxes. The auditor reduces, not removes, that work.
- **One video per project.** Several clips are glued into one file and the cut points are entered in Describe, so
  tracks never cross a cut and validation takes whole clips.
- **Language.** The UI is English by default with a Russian toggle. Claude writes spec, notes and Copilot answers in
  the language of the user's request.
- **Ports.** Dev UI 5173 → API 8000 by default; other ports via `COGNITIX_API` (Vite proxy target) and
  `COGNITIX_ALLOWED_ORIGINS`. ultralytics installs `opencv-python` next to `opencv-python-headless`; both are the
  same version and work, but it is a fragile setup.
- **Harness tests use a scripted fake model** (`backend/tests/test_harness.py`: batched tool results, errors, human gate, step limit); the real-model behaviour was verified by the measured runs above, not by automated tests.

## Data source
Safe and Unsafe Behaviours dataset, O. Önal and E. Dandıl, CC BY 4.0, https://doi.org/10.17632/xjmtb22pff.1

Clips are downloaded from the Voxel51 mirror on Hugging Face by `scripts/fetch_demo_data.ps1` and are not stored in git.

## How Claude Code was used (real cases from this build)
1. **VLM boxes had the wrong Y axis.** The labeler first returned boxes in 0..1000 normalised coordinates. Comparing
   the first real response with the demo's ground-truth boxes showed X within 1% but every Y scaled by ~0.57.
   Fix: ask for pixels of the image as sent, state its size in the prompt, normalise on the server, bump the prompt
   version so stale cache entries are not reused. Boxes now match ground truth within ~1%.
   Landed in [3964b35](https://github.com/Alem-AI-Hackathon/hack-f34f511c-cognitix/commit/3964b35).
2. **Under-training caught by measuring, not by metrics.** A 30-epoch model reported mAP50 = 1.0 on 3 val frames, but
   the packaged runtime produced 38 events instead of 2. Checking the ONNX decoder against ultralytics' own prediction
   proved the decoder right and the model wrong (it boxed the wall racks): 30 epochs on 13 images is only 30 optimiser
   steps. At 100 epochs the edge run finds exactly the 2 real entries; the UI now defaults to 100 epochs and warns
   about tiny datasets. Landed in [3964b35](https://github.com/Alem-AI-Hackathon/hack-f34f511c-cognitix/commit/3964b35).
3. **Independent security review found a code-execution path.** A reviewer agent showed that a class name with a
   newline could add a `download:` key to `data.yaml`, which ultralytics executes. Class ids are now restricted to
   `[a-z0-9_]{1,40}`, `names` is written as JSON, and Host/Origin checks close DNS rebinding against localhost.
   Landed in [3964b35](https://github.com/Alem-AI-Hackathon/hack-f34f511c-cognitix/commit/3964b35).

Agent harness and both agents: [03cab84](https://github.com/Alem-AI-Hackathon/hack-f34f511c-cognitix/commit/03cab84);
Agents screen, human gate, findings in Validate: [d6be106](https://github.com/Alem-AI-Hackathon/hack-f34f511c-cognitix/commit/d6be106);
held-out clip evaluation script: [cc3c6a9](https://github.com/Alem-AI-Hackathon/hack-f34f511c-cognitix/commit/cc3c6a9).
