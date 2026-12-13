# Cognitix — Zero-Shot to Edge

[![CI](https://github.com/NuraliKuzhagaliev/Cognitix/actions/workflows/ci.yml/badge.svg)](https://github.com/NuraliKuzhagaliev/Cognitix/actions/workflows/ci.yml)

**Track: Ambitious AI-agent solution.** No-code computer vision for fixed cameras: describe what the camera should
notice in one sentence, review the boxes Claude proposes on real frames, and get a locally trained detector plus an
edge package that runs on a CPU without Claude. Claude agents audit the labels, write and smoke-test the training
code, and investigate wrong events, with a human approving every risky step.

![Cognitix start screen](docs/screenshot-home.jpg)

**Demo video on YouTube: https://youtu.be/w1khWQ2KBJA** (file in the repo, 1:52: [video/cognitix-demo.mp4](video/cognitix-demo.mp4)). Footage: Safe and Unsafe Behaviours dataset (O. Onal, E. Dandil, CC BY 4.0); music and swooshes: Mixkit; voice: ElevenLabs.

## Run with Docker (one command)
Needs [Docker Desktop](https://www.docker.com/products/docker-desktop/) and an Anthropic API key.
```powershell
git clone https://github.com/NuraliKuzhagaliev/Cognitix cognitix; cd cognitix
Copy-Item .env.example .env   # then put your key after ANTHROPIC_API_KEY=
docker compose up --build
```
Open **http://localhost:8000**. The first build downloads CPU PyTorch and takes several minutes; later starts take
seconds. Projects live in the Docker volume `cognitix-data`, so they survive restarts. The app is published on this
computer only (127.0.0.1).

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
git clone https://github.com/NuraliKuzhagaliev/Cognitix cognitix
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

## What Cognitix does
| Stage | What the user can do in the UI | Status |
|---|---|---|
| Describe | Type the task; Claude (planner) returns an editable spec: objects, event interpretation, exclusions; asks one question that is answered by **drawing the zone on a frame** | done |
| Discover | Diverse keyframes, **frame count and cost estimate before labeling**, project spend limit, Claude VLM labeling (cached per frame + spec version + model + prompt version) | done |
| Validate | Accept / fix (drag box or handles) / reject / add; disputed frames first; keyboard (A, R, B, N, ←/→, Tab, Enter, Ctrl+Z); Claude's original box and the user edit side by side; per-frame history; **auditor findings** with apply / dismiss | done |
| Dataset | Versioned export: YOLO + COCO JSON + `manifest.json` (source, frame, timecode, original and corrected box); train/val split by contiguous time blocks | done |
| Improve | Zone + rule list editors; tracks from verified boxes (OpenCV MIL); events with thumbnail and timecode; clip −3 s…+3 s; "false positive" (detection vs rule error); "missed event". Changing zone/rule re-checks events on cached tracks **without retraining** | done |
| Train | Local YOLO11n fine-tune (ultralytics), real validation metrics. Trains until the validation score stops improving (epoch ceiling 300, early stop after 25 epochs without gain), not for a fixed time; uses an NVIDIA GPU automatically (~25x faster than the laptop CPU); a run interrupted by a restart continues from its last checkpoint | done |
| Deploy | Versioned zip: ONNX model, preprocessing, classes, zone + rule, runtime, `run.py`; **measured** latency/FPS on this CPU and an offline run on the project video | done |
| Agents | Agents screen: live step feed (thinking summaries, tool calls, results, cost per step), human gate, cancel / resume; label auditor; ML engineer | done; agent-written full training: see Results |
| Real-data project | Same pipeline on real forklift clips from the Safe and Unsafe Behaviours dataset; 4 test clips are not part of the training video | results below |
| Any object from your words | the planner takes the classes from the request, not from what the frame shows ("flag safe walkway" → `person`); labeler notes follow the request language; verified end to end with a people project on another camera: spec `person`, 79 Claude boxes on 16 frames, zone, YOLO/COCO export | done |
| Event investigator agent | looks at frames around wrong/missed events, tests zone and rule changes on cached tracks (`whatif_events`, nothing saved), files the smallest fix for a human; verified on the demo project (3 turns, $0.042, no verdicts → no fix proposed) | done |
| Free local pre-labeling | An open-vocabulary detector (YOLOE-26L, runs on the CPU) searches for the object by words the planner picks (e.g. forklift → *forklift, truck, pallet truck*; editable in Describe). Frames it is sure about get its boxes for review for free; only the rest go to Claude. On the real forklift project (72 human-reviewed frames) it labeled **34 frames for free and all 34 matched the reviewed boxes exactly**; on a new project from the same clips the whole labeling cost **$0.11 instead of $0.24**. A **Claude trust check** guards the free path: Claude labels a few of the detector's frames (a quarter, 3–6) and the detector is trusted only if they match; otherwise Claude labels its frames too, and the worst-case cost is shown before you approve. On independent Construction-PPE images (CC BY 4.0, 200 validation images) the same detector found people with 95% precision / 95% recall and hard hats with 93% / 87% | done |
| One-click pipeline | **Run pipeline** button in every project: runs the automatic steps in order (spec → labeling → dataset → tracks and events → training → edge package) and stops only for a human decision: upload the video, draw the zone, approve the labeling cost, review the proposals. Verified on a real people project: tracks, 64 training epochs in 186 s (3-minute limit, mAP50 0.81) and package v1.0.0 in one run, no manual stage switching | done |
| Photo projects and dataset import | Upload photos or a .zip dataset in YOLO, COCO or Pascal VOC format (up to 2000 images) instead of a video; imported labels count as reviewed or wait for review; video-only steps are skipped and the edge package runs on images (`run.py --images`). Verified on Construction-PPE (CC BY 4.0): 1000 photos and 14 863 boxes in 12 classes imported in ~75 s, $0 Claude; trained on the GPU in ~17 min to **mAP50 0.77, mAP50-95 0.56, precision 0.87, recall 0.72** on its 200 validation images (with the 300-epoch ceiling it stops by itself at epoch 180, best 156, same quality: mAP50 0.765); package v1.0.0 runs at 27 ms per image on the laptop CPU | done |
| Several videos per project | Upload several clips at once, or add more to an existing video project later. The server converts them to the first clip's frame size and rate (letterboxed, near-lossless H.264) and joins them into one timeline. The joins become cut points: tracks never cross them and validation takes whole clips. Every clip gets its own keyframes (at least 4); frames and events are shown as *clip · time in the clip*. Adding clips keeps every labeled frame and box. Verified on the six real forklift training clips: one upload, joined in 27 s into 1381 frames (the same count as the hand-glued `forklift_train.mp4`), 24 keyframes over all six clips; one more clip added in 14 s with 16 new keyframes, the earlier frames untouched | done |
| Small objects: tiles | When most labeled objects would shrink below ~12 px in the model's 640-px view (a far camera, a 4K frame), training is switched to full frames **plus** overlapping tiles at native resolution (tile size from the labels, 20% overlap), and the edge package runs the full frame plus the tiles and merges the boxes. Automatic, or forced on / off on the Train screen. Measured with `scripts/eval_tiling.py` on far-camera 4K frames built from Construction-PPE photos (4×4 real photos per frame; person + hard hat; 40 validation frames, 2438 objects, 1501 of them tiny): model trained on frames only — **precision 0.85, recall 0.61, tiny-object recall 0.41**; trained on tiles and run tiled — **precision 0.90, recall 0.88, tiny-object recall 0.82**. Both stop by early stopping (epochs 184 / 148). Tiling only at inference does not do it (precision 0.52), so both steps use it. Cost: 0.52 s instead of 27 ms per 4K frame on the laptop CPU (18 tiles). **Labeling** uses tiles too: on large frames (long side ≥ 2048 px) Claude and the free detector look at the whole frame plus 1536-px tiles, and the boxes are merged. Automatic when the boxes found so far (free detector, imports) are mostly tiny for Claude, or forced on / off in Discover with the cost shown first. Measured with Claude on 6 of those 4K frames (419 objects, 282 tiny): whole frame — **precision 0.97, recall 0.45, tiny-object recall 0.22**; whole frame + 6 tiles — **precision 0.98, recall 0.77, tiny-object recall 0.66**, at $0.22 instead of $0.03 per frame. The free detector found 100 boxes instead of 32 on one such frame | done |
| Frame classification | When the question is about the whole frame or a zone ("is the floor zone occupied?"), the planner picks **classification** instead of detection (switchable in Describe) and asks for the zone. Claude sees the zone's crop with everything outside the polygon greyed out and picks one class per keyframe; review is one key per frame (1–9). A ResNet18 (torchvision, ImageNet weights) is fine-tuned on the GPU until balanced accuracy on validation stops improving and exported to ONNX; the same grey mask is applied in the dataset and in the edge package, which turns a video into a **state timeline** (10 checks per second, a new state counts after 3 in a row) or gives one class per photo. Measured on the six same-camera forklift clips (1381 frames, a central floor zone, 116 keyframes; reference labels from one reviewer, Claude Code, checking every crop and zooming into edge cases): Claude's proposals matched the reference on **110 of 116** frames with the outside greyed, **99 of 116** when it saw the plain rectangle crop (every miss: a forklift only partly inside the zone); labeling $0.68. Training: 22 s on the GPU, early stop at epoch 31 (best 16), **24 of 24** validation frames correct (the last two clips, held out whole; a small set). Package: 41.5 MB, 23 ms per frame (43 FPS) on the laptop CPU; its timeline gives the reference state at all 116 keyframes, 6 state changes (92 of those keyframes were training frames, so this is mostly a check on training data; the reference labels came from Claude Code, a Claude model, not from an independent human) | done |
| Masks from boxes | In Validate, **M** (or the button) turns the selected box into a mask; one button does every box of the frame, another runs a background job over every reviewed box. A local segmenter on the CPU does it, no Claude cost: **SAM 2.1 tiny** by default, MobileSAM as an option (`COGNITIX_SAM_MODEL`); both Apache-2.0. The mask is drawn over the frame, stored as polygons next to the box, dropped when the box is moved (undo brings it back; a mask finished after the box was moved is not stored) and exported as COCO `segmentation` (boxes still without a mask have no `segmentation` key: make masks for every box before training a segmentation model). Weights go to `data/weights` on first use; a frame that cannot be read is skipped by the job and listed. Measured with `scripts/eval_masks.py` on 100 random COCO val2017 images (306 objects of 32 px and more, the ground-truth box as the prompt, laptop CPU i7-13650HX): SAM 2.1 tiny — **mask IoU 0.80** (0.81 after the polygon simplification Cognitix stores; median 0.86; 76% of masks at IoU ≥ 0.75), **1.2 s per image**; MobileSAM — IoU 0.78, 0.65 s. In the app: 1.1 s per frame once the model is loaded (3 s on the first call), 32 masks for 16 frames in 18 s | done |
| Mask editor | **E** (or *Edit mask*) opens the selected box's mask over the frame at full resolution: brush, eraser, polygon and cut polygon (1–4), size with [ and ], its own undo/redo (Ctrl+Z / Ctrl+Shift+Z), Enter saves, Esc twice discards. Painting works inside the box only; an empty mask removes it. A saved edit is one step of the project's Ctrl+Z, and so is a mask made again by the segmenter over it. A hand edit is stored as traced (open-and-save leaves it pixel for pixel the same, checked in the app); small parts and holes drawn on purpose are kept. An edit is refused if the box or the mask changed meanwhile (another tab, a segmenter run), and a segmenter run never overwrites a hand edit made while it was working. Masks keep their holes (rings read with the even-odd rule). Export: COCO polygons, or uncompressed COCO RLE for a mask with a hole (polygons cannot cut one; both read back by pycocotools, checked), and class-index PNGs in `masks/<split>/` (0 = background, k = class k−1) for every image whose boxes all have masks, for segmentation training. Checked in the app at 1440, 768 and 390 px | done |
| Segmentation and area | For shapeless things whose extent matters (a spill, a puddle, smoke, rust) the planner picks **segmentation** (switchable in Describe). The pipeline adds a *masks* step (SAM 2.1 over every reviewed box) before the dataset; COCO imports with polygons or RLE bring their masks along. A U-Net with a ResNet18 encoder (torchvision, ImageNet weights; our own decoder of ~45 lines, because segmentation_models_pytorch would pull in timm and huggingface_hub and fetch weights from the Hub) is trained at 512 px with cross-entropy + Dice until validation mean IoU stops improving, and exported to ONNX. The edge package returns, per photo or frame, the outlined regions and the **share of the frame** (or of a drawn zone) each class covers — a share, not square metres: there is no camera calibration. On video it gives an area chart and *appeared* / *cleared* events (2 checks per second, area ≥ 1% for 3 checks in a row). Measured on "Spill det" v2 (Roboflow Universe, CC BY 4.0; 1667 photos, imported as COCO Segmentation: 3225 masks; split 1334 / 333): the planner chose segmentation from a Russian request. The first model (laptop GPU RTX 4060, 162 min, early stop at epoch 151, best 126) scored mean IoU 0.70 on validation, but the dataset health check (below) later showed that 170 of the 333 validation photos had a near-copy in training (the source set repeats photos): scored on the 159 validation photos without a copy in training it gets **mean IoU 0.63** (0.87 on the others). Retrained on dataset v3, whose split keeps copies together (1334 / 333; copies are found by comparing photos as they are, and an audit on 2026-12-11 found 54 of the 333 validation photos to be mirrored or rotated copies of training photos, so 0.56 is still optimistic): 76 min, early stop at epoch 85 (best 60), validation **mean IoU 0.56** for the spill (background 0.97, pixel accuracy 0.97); it marks 26% fewer spill pixels than the reference masks. The two honest numbers are on different validation photos, so they are not a ranking. Package: 53.6 MB, **146.5 ms per frame** (p95 155 ms, 6.8 FPS) on the laptop CPU; its offline run over the project photos (training ones included) found a spill on 1280 of 1667, mean 3.9% of the frame, and the outlines in Deploy follow the spills. The video path is covered by tests on synthetic clips only, not yet on a real spill video | done |
| Training plan: the model for the data | Before training, **Claude's ML engineer** proposes the model, input size, tiling and stopping settings for the project's task and data, and a human approves or edits the plan in Train; only an approved plan trains (the pipeline stops at this step; *Train without a plan* keeps the default model). It chooses only from what Cognitix can train and package — detection: yolo11n / yolo11s, 640 / 960 px; classification: ResNet18 / MobileNetV3 small; segmentation: U-Net with a ResNet18 / ResNet34 encoder, 384 / 512 / 640 px — through a schema that allows nothing else, and reasons from measured facts about the dataset (box sizes and the share of boxes under 12 px at each input size, boxes per class, how much of the frame masks cover, the GPU). Approving while a training runs, approving twice, or approving a plan made for an older dataset is refused; if Claude cannot answer, the default plan is proposed and still waits for approval. Each run shows the plan it ran with and what the human changed. Measured: for the 116-frame floor-zone project the engineer chose **MobileNetV3** ($0.015): 55 s on the GPU, 24 of 24 validation frames correct, a **5.7 MB** package at **19.6 ms** per frame on the laptop CPU (ResNet18 on the same data: 41.5 MB, 23 ms). For the spill photos it kept U-Net/ResNet18 at 512 px ($0.023), noting that 45% of the masks cover under 1% of the frame; for the 1000-photo construction PPE set it proposed yolo11s at 960 px ($0.024; a quarter of the boxes fall under 12 px at 640, 15% at 960); for the 72-frame forklift clips, large boxes, it chose yolo11n at 640 ($0.017–0.018). Overriding that last plan to yolo11s at 960 px trained (162 epochs, 6.5 min on the GPU, mAP50 0.955) to a package of **137 ms** per frame on the CPU, against 20.7 ms for the earlier yolo11n run on that project (dataset v2, not the same validation frames) | done |
| Model comparison and package choice | Train lists the project's models side by side: model and input size, the validation score the task is ranked by (detection mAP50-95, classification balanced accuracy, segmentation mean IoU), dataset version, how it was trained (plan, default, ML engineer's script), training time and the CPU latency and size of its latest package. The best model of the current dataset is marked; a tie goes to the faster package. Models trained on another dataset version were scored on other validation frames, so they are listed but never ranked. Deploy packages the best model by default and lets the user pick any model of the project's task (a warning says when it comes from an older dataset); each package names the model it was built from. Checked on the floor-zone project: ResNet18 and MobileNetV3 both score 100% balanced accuracy, MobileNetV3 is marked best for its faster package (19.6 vs 24.3 ms); on the forklift clips the yolo11n of dataset v2 (mAP50-95 0.923) is listed but not ranked against the yolo11s of v3 (0.736), and packaging it on purpose gave 25.8 ms per frame | done |
| Dataset health check | Before training, Train shows a check of the dataset version training will use: images per split; objects (images, for classification) per class in training and validation; classes missing from validation, rare classes and imbalance; no empty images or mostly empty ones; objects or regions under 12 px at the training input size (tiling noted); unreadable files; and copies of one photo — a 64-bit difference hash per image and per mirrored or rotated version of it (exports add such copies), at most 4 different bits counts as a copy, compared without listing pairs so 6000 identical frames take 0.74 s. A validation photo with a copy in training is a warning on photo projects and a note on video (neighbouring frames are alike anyway). The augmentations training applies are listed with their values. New dataset versions of photo projects keep each group of copies in one split and refill validation from the latest training photos up to its size; a group is left on both sides rather than taking a class out of validation or emptying a split, and the card says so. Claude's ML engineer receives the findings with the data facts. Measured: "Spill det" (1667 photos) is checked in 1.2 s and its first version had 170 of 333 validation photos with a copy in training, which made the reported mean IoU too high (see Segmentation); PPE (detection, tiled) in 4.1 s: no empty images, 24.9% of boxes under 12 px. Findings are computed once per version and cached | done |
| Live cameras | The edge package's `run.py --stream` reads RTSP / HTTP streams, USB cameras (`--stream 0`) or files; repeat it for several cameras (`--stream dock=rtsp://…`). One model is shared by all cameras, each camera has its own reader and worker thread, and the reader keeps only the newest frame, so a slow model drops frames instead of falling behind. A detection package runs at the rate stored in it (`rules.json` `inference.per_second`, 5 samples a second since 2026-12-13: the rate the event benchmark measures; packages built earlier run as fast as they can); `--max-fps` can lower it. A file is sampled at that rate from its own frames and timed by them, so a camera fed a file and `run.py --video` give the same events (unless `--max-fps` is set below the package's rate; a file then is sampled at `--max-fps`, which also changes how packages built before 2026-12-13 run a file with `--max-fps`). Camera events number samples (`sample`), `run.py --video` events number video frames (`frame`). The zone-entry rule counts processed samples (`min_inside_frames`), so at 5 samples a second "2 frames" are 0.4 s on any video; a live frame is timed by its arrival, and a reconnect, a file loop or a stall (5 s and four times the camera's usual pace) drops tracks and dwell time instead of counting the outage. Stats flag a live camera that processes below 80% of its rate (`slow`, `slow_s`; files and intervals with a reconnect are not flagged). A camera that drops or cannot be opened is retried with a growing pause (1 s up to 60 s; open timeout 5 s, read timeout 10 s) while the others keep running. Events and per-minute stats (FPS, latency, dropped frames, reconnects, memory) go to the console and to JSONL files; the password in a camera URL is hidden in all output; Ctrl+C stops within ~3 s, a second Ctrl+C at once; the run exits with code 1 if no camera delivered a frame. FFmpeg decodes with 2 threads per camera (~50 MB per 1080p stream instead of ~140 MB with its default). Deploy shows the commands. Measured on the laptop CPU (i7-13650HX), 2 × 1080p25 RTSP streams from a local server looping a real 55 s warehouse clip, YOLO11s at 960 px, `--max-fps 2`, **3 hours**: memory 741 MB at minute 5 (peak), 700–716 MB over the first 1.5 h, 610–630 MB over the last hour — no growth; 1.97 FPS per camera, median latency 126 ms; 392 + 387 zone events, 0 errors; one stream was cut for 90 s and came back by itself (1 reconnect). That run used the runtime before the review fixes; package 5.0.0 with the final code ran 150 s with 2 live cameras and 1 that does not exist: the live ones kept 1.97 FPS, a 30 s cut reconnected, the run stopped on time, and the password appeared in no output. A USB webcam ran next to 2 RTSP streams (349 frames in 4 min). Not tried on a real IP camera. Known limit: OpenCV opens FFmpeg streams one at a time, so a camera that does not answer can delay another camera's reconnect by up to 5 s | done |
| Alerts and event clips | `run.py --stream … --alerts alerts.json` sends every camera event with its frame (the zone outlined in yellow, the object's box in red) to **Telegram** (Bot API sendPhoto), a **webhook** (JSON with the frame, signed with HMAC-SHA256 over timestamp + body when a key is set) and/or **e-mail** (SMTP with STARTTLS or SSL, the frame attached). With `clip` on, each camera keeps a rolling buffer of small JPEG frames and saves 5 s before to 5 s after the event as an .mp4 (written at the rate the frames came in, so it plays at real speed; an event inside a running clip extends it; only the newest 200 `cognitix_*.mp4` files are kept and nothing else in the folder is touched); Telegram and e-mail can send the clip as a second message, the webhook gets its file name. Every channel has its own queue and thread: a channel that is down is retried with back-off (2, 5, 10, 30, 60 s) for up to 15 minutes, permanent errors (bad token, 4xx) are not retried, a full queue drops the oldest alert, and the cameras never wait. Telegram is paced as a token bucket (3 at once, then 1 per second) and honours 429 `retry_after`. Secrets (bot token, SMTP password, webhook key) are read only from environment variables named in the config; a secret written into the file is refused, and secrets are masked in every error, log line and stats record. `run.py --test-alerts alerts.json` sends one test message per channel; `--alerts-log` writes every delivery with its latency. Deploy has a form that builds alerts.json (no secrets typed in the browser) and shows the commands. Measured with the real package (YOLO11s 960, 2 × 1080p RTSP streams, laptop CPU) against local stand-ins for the Telegram API, a webhook and an SMTP server, **1 hour**: 262 events, every one delivered to every channel; **Telegram with the frame: median 0.24 s, max 0.37 s** from the frame reaching the reader; the webhook was made to fail for 20 s and its alerts arrived after retries; 262 clips of 10 s, the folder kept at 200; memory flat at 858–867 MB per 10-minute window (about 140 MB more than without alerts), 9 threads throughout; no secret in any output. **Real Telegram** (a real bot, 1 camera, 150 s): 5 events with the frame arrived in 0.79–1.14 s (median 0.86 s), their 10 s clips in 1.4–4.7 s, photos and clips open in the Telegram app, the token in no output | done |
| Camera health and lost alerts | Every camera of the edge package checks its own picture about once a second (`ml/health.py`, about 10 ms on a laptop CPU for 1080p): **no frames** for 30 s (live cameras), a **frozen** picture (no change at all for 60 s), a **blind** camera (covered, out of focus or too dark, 30 s), a **moved** camera (the background, i.e. the median of the last 9 looks, matched to the view the run started with: ORB points, RANSAC, a move of 1.5% of the frame width or more for 30 s; zone and lines no longer fit) and **slow** processing (below 80% of the package rate for 60 s). Each problem sends one alert when it starts and one when it ends (Telegram, webhook, e-mail; a channel can opt out with `"health": false`), is written to events.jsonl as `camera_health`, and rule events found meanwhile carry `"health": [...]`. Stats and the run summary give each camera's problems and their seconds; alerts that were not delivered are counted per channel (queue full, too old, failed, cut by the stop). The device sends both to Cognitix and the Deploy page shows them. Thresholds can be changed in rules.json `health`. Measured (`scripts/bench_health.py`; faults put into the video from its middle on): thresholds chosen on the NVIDIA training buildings (41 cameras, 3.4 h): no false alarm; caught: freeze 41/41, lens covered 41/41, defocus 37/41, moved 3% 38/41, turned 5° 37/41, zoom ×1.25 31/41 (the misses are views whose background points cannot be matched: then the check says nothing). **Closed test, MEVA** (8 real cameras, 48 five-minute clips, 4 h, measured once): **no false alarm; every fault caught in all 48 clips** — frozen after 60 s, covered or defocused after 34 s, moved, turned or zoomed after 19 s. A strong defocus also counts as a frozen picture (19 of 48 clips), so it sends two alerts. Not measured on real camera failures, only on faults made from real video; slow processing and no frames are checked by tests, not on video. UA-DETRAC was not used for the move check: its cameras drift during a clip (one view moves 63 px in 60 s) | done |
| Event rules | A project has a list of up to 20 rules that run together on the same tracks, in Improve, in the edge package and on live cameras: **enters the zone**; **stays in the zone** at least N s (once per visit); **crosses a line** drawn on a frame (either way or one way, with totals per direction); **too many at once** (N or more of a class in the zone or the frame for N s); **something missing** (a person with no helmet on the top part of the box for N s); **too close** (a person's floor point within N % of the frame of a forklift's box for N s). Waiting is in seconds, so a rule behaves the same on ~6 FPS server tracks and on a camera at any rate. Improve has an editor: add, remove, rename a rule, change its kind and numbers, draw the line on a frame (the arrow shows "forward"); every rule is explained in a sentence; saving re-checks events on cached tracks with no retraining, and each event shows which rule fired and its numbers (seconds, direction, how many, what is missing or near). Alerts name the rule and draw its line and the other object. The planner can start a project with any of the six kinds. Old projects and packages with one zone rule keep working. Measured: the rule engine takes 0.12 ms a frame for 6 rules and 30 objects, next to 25.4–26.1 ms for the detector and tracker: the PPE detector (YOLO11, 12 classes, 640) packaged with 6 rules ran through the packaged runner on 3 real safety clips (1808 frames) on the laptop CPU. A person who gets a new track id in the same place does not raise "no helmet" again within the cooldown (on the longest clip 22 alerts became 8). On those clips the "no helmet" rule fired on small far-away people, where the detector does not see helmets at all: the events are as good as the detector; they were not checked against hand labels | done |
| Landing page | start screen with the real model output as hero video (`scripts/make_hero_video.py`), pipeline, agents, measured results, use cases, footer; EN/RU | done |

The synthetic demo video is a rendered scene, marked as demo data in the UI.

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
| **ML engineer** (effort `xhigh`) | `inspect_dataset`, `read_interface` (script contract + reference trainer), `write_code`, `run_smoke_test` (≤4: 1 epoch, imgsz 320, 8+4 images, ONNX loaded by the Cognitix runtime), `read_log`, `request_approval`, `start_full_training`, `finish` | The code and the full-run plan (epoch ceiling, early-stopping patience, imgsz, safety time limit) before full training. `start_full_training` refuses without an `APPROVED` decision. |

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
| Adaptive thinking + explicit effort | Agents: `thinking: adaptive` with summarized display, effort `high` (auditor) / `xhigh` (ML engineer); thinking summaries appear in the step feed. Structured roles: planner and training plan `medium`, labeler / copilot `low` |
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
   git clone https://github.com/NuraliKuzhagaliev/Cognitix cognitix; cd cognitix
   python -m venv .venv
   ```
2. Install the backend (the ML file pulls CPU torch + ultralytics for the Train stage and the ML engineer agent;
   without it everything except training works and the UI says so):
   ```powershell
   .\.venv\Scripts\pip install -r backend/requirements.txt -r backend/requirements-ml.txt
   ```
   With an NVIDIA GPU, also install the CUDA build of torch (~2 GB). Training then runs on the GPU automatically:
   on 1000 photos an epoch takes 7.5 s instead of ~190 s on the laptop CPU.
   ```powershell
   .\.venv\Scripts\pip install --index-url https://download.pytorch.org/whl/cu132 torch==2.15.0+cu132 torchvision==0.29.1+cu132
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
8. Train → **Train locally** (runs until validation stops improving, a few minutes on CPU for this project); Deploy → **Build package and measure** → latency measured
   on this CPU and an offline run of the package on the demo video.

### B. Real clips (after step 5 of the run section)
1. Create a new project with the task: *«Отмечай моменты, когда погрузчик въезжает в зону. Стоящий в зоне погрузчик
   повторным событием не считай.»* and upload `data/external/safety-clips/forklift_train.mp4`.
2. Describe → video card: enter the clip boundaries (field **Clip cuts, s**) `13.0, 23.1, 34.1, 41.2, 51.2` and the
   source line, press **Save**. Tracks never run across cuts; validation takes whole clips (41.2–55.2 s).
3. Draw the zone on a frame when Claude asks for it (or in Improve → **Zone**).
4. Discover: set the frame count to 72 → **Pick again**, check the frame count and cost estimate, set a
   spend limit, run Claude labeling.
5. Validate the proposals (accept / fix / reject / add), build the dataset, Train (runs until validation stops improving),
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
14 min budget"*. 6 model turns, $0.319 up to the gate.

**ML engineer on the real clips** (run `run_27a46a3dec97`, project on `forklift_train.mp4`): again the first
`write_code` was rejected by the static check, the rewrite (195 lines) passed smoke test 1/4, and the agent asked for
*"60 epochs max, imgsz 640, 14.5 min budget"*. The user read the code and approved it in the UI; the agent then
started the full run. Ultralytics timed the first epoch and fitted 88 epochs into the budget: **880 s on CPU**,
validation on the 17 frames of the last two clips (41.2–55.2 s): mAP50 1.000, mAP50-95 0.923, precision 0.996,
recall 1.000.

**Claude VLM labeling.** Synthetic demo: boxes within ~1% of ground truth after switching to pixel coordinates;
~$0.0095 per 1024-px frame. Real clip project (72 keyframes from `forklift_train.mp4`): $0.61 for 72 frames
(≈$0.0085/frame), 67 boxes proposed, 11 frames disputed.

**Built-in training and edge package (synthetic demo).** YOLO11n, 100 epochs on 16 frames, CPU: 346 s. Edge package:
**22 ms/frame (45 FPS)** on a 13th Gen Intel Core i7-13650HX in an offline run; it finds the same 2 zone entries as
the annotation-based tracks.

### Results on real clips
Model: YOLO11n trained by the ML engineer agent's own script on the real project (Safe and Unsafe Behaviours
forklift clips, 72 human-reviewed keyframes), zone x 0.68–1.00 / y 0.55–0.95, rule "2 frames outside → 2 frames
inside". 24 clips never used for labeling or training; every event frame was checked by eye.

| What we measured | Result |
|---|---|
| Forklift entries into the zone on held-out clips (16 clips, 110 s in all, the same two cameras, site and forklift as the training clips) | **4 entries found**, each confirmed on the frame; misses were looked for by eye, there is no labeled list of entries. With 4 events the true recall can be anywhere from 0.40 to 1.00 (95% interval) |
| Clips from other cameras with no forklift (8 clips, 74 s, people only) | **0 false alarms**, no detections at all. These scenes hold nothing like a forklift, and 74 s is too short to bound the false-alarm rate: it is consistent with up to ~146 false alarms per camera-hour (95%) |
| Speed of the edge package on a laptop CPU (13th Gen Intel Core i7-13650HX, ONNX Runtime) | **~21 ms per frame, ~48 FPS**, fully offline |
| Training by the agent-written script | 88 epochs in 880 s on CPU; mAP50 1.00, mAP50-95 0.92 on the validation clips |

Reproduce: `scripts/eval_clips.py <project_id> --zone 0.68,0.55,1.0,0.95 <clips>` writes the event frames and a
contact sheet per clip to `data/eval/`.


### How far these numbers go (audit, 2026-12-11)
An independent review checked every accuracy claim in this README against the stored runs. The numbers are real (they
match the database), but most were measured on small samples from the cameras the model was trained on:
- **False alarms per camera-hour and missed events on unseen cameras** were not measured at the time of the audit.
  They are now (next section). They are far from a deployable level.
- **Forklift model:** 72 training frames from one site; validation on 17 neighbouring frames (mAP50 1.00 there says
  little).
- **Not reproducible from this repository:** the zero-shot cascade (34 of 72 frames matched) and the YOLOE
  precision / recall on Construction-PPE, and Claude's tiled labeling recall: the scripts and outputs were not kept.
- **Retraining loop:** the device frames came from the clips used as the held-out set above, so that set is no longer
  held out.
- `scripts/eval_clips.py` takes the project's latest model, which is no longer the one in the table above.

### Events on cameras the model never saw: false alarms per hour and misses (2026-12-12)
The reference events come from the datasets' own per-frame boxes and track ids, run through the same rules at the same
5 samples per second. Neither our model nor Claude produces them. The pipeline is what a camera runs: the packaged
ONNX detector on the CPU → tracker → rules. Every camera is judged by a model trained elsewhere with the app's own
trainer (YOLO11n, 640). The oracle rows feed the dataset's boxes to the same tracker and rules: a perfect detector.
Method, splits, per-rule numbers and limitations: [docs/BENCHMARK_EVENTS.md](docs/BENCHMARK_EVENTS.md).
Since 2026-12-13 the cause matrix splits every false alarm and miss by cause (detector, id switch, duplicate, rule)
and runs the app-built package itself on the warehouse videos: it gives the same counts as the benchmark (651
false alarms against 652). On fold A, 173 of the model's 256 false alarms are box jitter on correctly
tracked objects (at the line and the zone edge), not detector errors.
"Person next to a forklift" now alarms once per situation: a new person or vehicle id at the spot of a recent
alarm joins it, and the situation reminds once per cooldown. With perfect boxes this cut the rule's false alarms on
the closed test from 789 to 219. Misses counted per reminder rose from 144 to 258 (the reference itself has fewer
events under the new rule, 2538 to 1194); misses with no alarm of the rule close by went from 13 to 14. The radius was
chosen on the validation building. An option alarms only while the vehicle moves; its threshold is not tuned yet.

The first run used the IoU tracker. What it showed led to a motion-predicting tracker, now the default on cameras.
Both are listed:

| Test set | Cameras | Hours | Reference events | False alarms / camera-hour, IoU → motion tracker (95%, bootstrap over cameras) | Missed, IoU → motion (95%) |
|---|---|---|---|---|---|
| UA-DETRAC roads (real), model | 51 | 1.55 | 6273 | 687 → **445** (365–527) | 52% → **14%** (10–19%) |
| UA-DETRAC fold A (19 places), oracle | 19 | 0.63 | 1584 | 89 → **10** (3–19) | 9.4% → **1.1%** |
| UA-DETRAC fold B (32 places, faster roads), oracle | 32 | 0.93 | 4689 | 709 → **99** (45–168) | 62% → **10%** |
| Warehouse, new building (synthetic), model | 38 | 3.17 | 3539 | 195 → 206 (123–308) | 92% → 90% |
| Warehouse, new building, oracle | 38 | 3.17 | 3539 | 298 → 253 (153–363) | 19% → **7.8%** |

- **The tracker was the first problem.** At 5 samples/s a fast vehicle's box barely overlaps its previous one, so
  the IoU tracker started a new track on almost every sample. A lost track's stale box also took over the next
  vehicle at the line, giving a false "backward" crossing. `MotionTracker` matches each detection to where a track
  should be now, not where it was last seen. Lost tracks coast on and may only take a box that overlaps their
  predicted place. Its parameters were set once before its first run and
  not swept, but its design came from these test sets; on real calm cameras (MEVA, below) it keeps people longer, a gain in direction from a small sample. At 25 samples/s even
  the IoU tracker makes almost no errors (1 per hour, 0%).
- **The detector is now the larger share.** On fold A the model gives 409 false alarms per hour against 10 with the
  oracle; 15% of the pipeline's events on unseen roads are wrong (10% on fold B). Sampled false alarms are genuine:
  box jitter at the line, objects cut by the frame edge, false "vehicles" on a fence with pedestrians.
- **Two optional line settings exist** (`band`, `skip_cut`), off by default. They do not help overall:
  - Skipping boxes cut by the frame edge cut false crossings from 257 to 42 per hour on fold A. But it missed 18% of
    real crossings instead of 5%, because vehicles entering at the sides cross a full-width line while still cut.
  - A band around the line did not help on fast roads.
- **The warehouse model does not carry over to a new building.** Validation mAP50 was 0.956, but on the test building
  it finds 15% of people, 14% of forklifts and no pallet trucks. The training buildings hold only 6 people,
  5 forklifts and 3 pallet trucks. Validation on the same objects says nothing about a new site. With perfect boxes,
  most warehouse false alarms come from "person next to a forklift" firing again after an id switch.
- **Distance to the target.** The target of 2–3 false alarms per camera per day is about 0.1 per hour. These roads
  carry 2500–5000 events per hour, so the share of wrong events (10–15%) is the fairer figure. The next steps:
  - verify an event (its frame or clip) before alerting;
  - a stronger detector;
  - more varied training data;
  - measure on a calm scene: done on MEVA, below.

**Real calm cameras, MEVA (2026-12-14).** 8 fixed cameras (school, admin building, hospital, bus stop), 48 five-minute
clips, 4 h, the closed test, measured once. The stock YOLO11n with COCO weights, rules fixed before the run (a person
enters the zone, stays 20 s, 3+ people in view, a vehicle enters). MEVA annotates only scripted actors, so false
alarms come from a random sample of 34 events judged on their frames by Claude, not a human:
- **17.5 events per camera-hour, about 1.1 false (95%: 0.2–5.6; 1.9 if the one unclear event is false).** The
  target is ~0.1. Every false one seen is a walker grazing the bottom edge of the zone on one camera; events are
  uneven (one camera gives 17 of the 39 entries, 4 cameras none).
- **Long stays: 0 of 5 found, by either tracker.** The detector sees these far, standing people on only 1–35% of the
  frames, so no track lasts 20 s: the misses are the detector's.
- **Tracker:** they differ on 10 of ~70 events. The motion tracker's own 9: 6 true (mostly 20-s stays the IoU tracker
  splits) and 3 false re-entries; the IoU tracker's own 1 is true.
Not measured: misses of entries and vehicles, thermal cameras, a human review. Details:
[docs/BENCHMARK_EVENTS.md](docs/BENCHMARK_EVENTS.md#meva-false-alarms-per-hour-on-real-cameras-stock-yolo11n-2026-12-14).

### Edge package: INT8 and devices
Every detection package now carries the FP32 model and an INT8 copy (ONNX Runtime static quantization, QDQ,
per-channel 7-bit weights, 128 training frames for calibration; the detection head's decoding stays in float). The
weights use 7 bits because on x86 CPUs without VNNI (older Intel and AMD) ONNX Runtime's uint8 x int8 kernel saturates:
with 8-bit weights a test model's INT8 output was off by 12% on GitHub's runners and by 2.7% here (i7-13650HX,
with VNNI), so a device could run a worse model than the build measured. 7-bit weights cost a little everywhere
(4.7% on the same test model here) but cannot saturate. On the retraining-loop model (17 validation
frames) 7-bit weights score mAP50 0.997 / precision 0.944 vs 0.994 / 0.895 with 8 bits. When the
package is built, both models are checked on the validation frames of the dataset they were trained on and timed on
this CPU; INT8 becomes the default only if it loses at most 1 point of mAP50 and is at least 1.1x faster, otherwise
FP32 stays the default. The Deploy page shows both rows. `run.py --device cpu | openvino | openvino:GPU | cuda |
tensorrt` picks the device and `--model fp32 | int8` the model; a device that cannot be used stops the runner with the
reason instead of falling back to the CPU.

Measured on the Construction PPE project (YOLO11n, 640 px, 12 classes), package 2.0.0, one laptop: Intel Core
i7-13650HX, its integrated Intel graphics, RTX 4060 Laptop. mAP50 on the 200 validation photos (3004 objects); latency per frame
is preprocessing + model + NMS, mean of 150 photos.

| Device (`--device`) | FP32: ms / FPS / mAP50 | INT8: ms / FPS / mAP50 |
|---|---|---|
| CPU, ONNX Runtime (`cpu`) | 28.9 / 34.7 / 0.755 | 23.8 / 42.0 / 0.743 |
| CPU, OpenVINO (`openvino`) | 24.3 / 41.2 / 0.755 | **18.3 / 54.7** / 0.746 |
| Intel iGPU, OpenVINO (`openvino:GPU.0`) | 25.9 / 38.6 / 0.753 | 29.8 / 33.6 / 0.744 |
| RTX 4060, OpenVINO (`openvino:GPU.1`) | 25.4 / 39.4 / 0.755 | 22.9 / 43.7 / 0.745 |
| RTX 4060, ONNX Runtime CUDA (`cuda`) | **10.2 / 97.9** / 0.754 | 18.2 / 55.0 / 0.745 |
| RTX 4060, TensorRT FP16 (`tensorrt`) | 10.4 / 96.1 / 0.753 | not supported (see below) |
| NVIDIA Jetson, Raspberry Pi 5 | not measured: no device | not measured |

- INT8 lost 1.2 points of mAP50 on this model, so the package kept FP32 as the default on the CPU; on the forklift
  project INT8 kept mAP50 1.00 on its 17 validation frames and ran 22.9 ms instead of 28.7 ms.
- INT8 helps on CPUs only. On GPUs the runner takes the FP32 model unless `--model int8` is given; TensorRT refuses the
  INT8 copy (its asymmetric 8-bit activations are made for CPUs) and builds FP16 from FP32. The first TensorRT start
  builds the engine (197 s here) and caches it next to the model (or in the user cache folder when the package
  folder is read-only); later starts take about a second.
- On the GPU, CPU-side preprocessing and NMS take most of the 10 ms, so TensorRT and CUDA end up equal here.
- Detections on every device match the CPU (tests compare boxes on CPU, OpenVINO, CUDA and TensorRT); on the 200
  photos the class counts matched exactly on CUDA and OpenVINO and differed by one box in 3 classes on TensorRT FP16.
- Jetson and Raspberry Pi were not tested. The package needs only Python, NumPy, OpenCV and ONNX Runtime, which
  have ARM64 wheels, but nothing was run there.

### Retraining loop: devices send hard frames back and update themselves
A device runs the package through `device.py` (in every package; Python standard library only):

1. Frames where the model is unsure (a detection with confidence 0.25-0.5) go back to Cognitix, at most one per camera
   every 30 s and 60 an hour.
2. They wait in the device's `outbox/` while the server is unreachable.
3. In Cognitix they appear in Validate with the model's boxes, marked "from device". Once reviewed they go to training
   only, never to validation, so every model version is scored on the same frames of the project's own video.
4. Each new package is downloaded, checked against its SHA-256, self-checked (the model loads and runs) and switched
   to.
5. If the new version exits, or processes no camera frame within 2 minutes, the device goes back to the previous one
   and Cognitix shows "rolled back" with the reason.
6. Deploy → Devices adds a device (the token is shown once and stored as a hash), shows each device's state, version
   and frames sent, and pins all devices to an older version (a roll back by hand).

Devices talk to a separate gateway, `python -m cognitix.device_api` (port 8010). It has only the device routes, each
behind the device's token, and it listens on this computer only unless `COGNITIX_DEVICE_HOST=0.0.0.0`.

Uncertain frames work with detection packages only; the agent runs classification and segmentation packages without
them. The agent also survives a restart in the middle of an update: the version on trial is checked again and rolled
back if it fails.

Measured: one full loop on 2026-12-11, on a copy of the forklift project.
- **Camera:** an RTSP stream (mediamtx, 1080p 25 fps) playing 16 held-out warehouse clips in a loop (109 s). This was
  not an IP camera.
- **Device:** this laptop, `--max-fps 2`, CPU, INT8 model. Inference took 65 ms a frame and the runner used about
  250 MB of memory.
- **Frames back:** 26 uncertain frames arrived in the first 11 minutes, 70 over the 75 minutes of the run.
- **Review:** 2 boxes accepted, 24 corrected, 8 rejected. The model often boxed only the load or only the cab, while
  the project's labels put one box around the forklift with its load.
- **Retraining:** the dataset grew from 55 to 81 training frames, with the same 17 validation frames. YOLO11s at 960 px
  trained in 410 s (123 epochs) on the RTX 4060.
- **Updates:** a package built in Cognitix was running on the device 5 s after it was saved; the device checks every
  60 s in this test (every 5 minutes by default). A pin to 1.0.0 in the UI switched the device in 1 s at its next
  check; unpinning brought it back to 3.0.0.
- **Score, same 17 validation frames:**

  | | mAP50 at training | mAP50-95 at training | precision | recall | mAP50 at packaging (FP32 / INT8) |
  |---|---|---|---|---|---|
  | before (v1 model) | 0.955 | 0.736 | 0.990 | 0.882 | 0.969 / 0.968 |
  | after (+26 device frames) | 0.958 | 0.706 | 0.870 | 0.882 | 0.994 / 0.994 |

  The result is mixed: mAP50 went up, mAP50-95 and precision went down.
- **What this does not show:** whether the device's own camera got better. The stream loops the same clips the
  reviewed frames came from, so there is no independent test from that camera. A real camera needs a held-out day of
  its frames for that.
- **Rollback:** roll back after a crash and after a restart mid-update is covered by tests (`tests/test_devices.py`,
  `tests/test_devices_robust.py`), not by this run.

On a network you do not control, put the gateway behind HTTPS: the agent warns when it reaches a non-local gateway
over plain HTTP, because packages carry code.

### Model versions and drift: how often the model is unsure on the devices
Deploy → Model versions lists every package built in the project:
- the model inside (architecture, image size, INT8 or FP32), the dataset version and the training score;
- ms per frame on this computer's CPU;
- the devices that run it now, and the devices where it failed (a failure clears once that device runs the version);
- the share of frames on the devices where the model was unsure.

Below the table, a chart shows that share per day and per version for the last 30 days, with a table view.

**Unsure frame:** a processed frame with at least one detection of confidence 0.25-0.5, the same band as the frames
sent back for review (`run.py --uncertain` changes it). A share that rises over the days means the scene has changed
and it is time to review frames and retrain.

How it is counted:
- `run.py` counts every unsure frame, before the send limits, and prints the share in its stats line. The agent
  sends the running totals of each run.py run with its report. Only detection projects are counted.
- The gateway adds only what is new since that run's last report, in the same transaction that stores the report.
  - A repeated, late or empty report adds nothing.
  - Two boxes sharing one token are counted apart.
  - A version that is not one of the project's packages is dropped.
  - Totals above what the run's uptime allows (60 frames a second per camera) are dropped.
  - Status reports are limited to 240 an hour per device.
- A run's last frames are not lost: run.py writes a final stats line when it stops, and the agent reports before a
  crash restart and before a roll back.
- Days follow this computer's clock. A device that could not reach the server sends what it counted with its next
  report; that lands on the day of its stats line if it is at most 2 days old, else on the day it arrives.

Measured on 2026-12-11, on the copy of the forklift project from the loop above. Same RTSP stream, same device:
- **Setup:** the same 16 held-out clips looped at 1080p, `--max-fps 2`, CPU, INT8. Each model ran for 20 minutes:
  package 6.0.0 (the v1 model), then the device was unpinned and switched itself to 7.0.0 (the model retrained with
  26 reviewed device frames).

  | | frames | with a detection | unsure | unsure share | inference | runner memory |
  |---|---|---|---|---|---|---|
  | 6.0.0, v1 model | 2,498 | 1,996 | 233 | **9.3%** | 64.6 ms | 204-267 MB |
  | 7.0.0, after the loop | 2,370 | 2,297 | 94 | **4.0%** | 59.2 ms | 245-263 MB |

- **Accuracy of the counts:** the server's totals matched the device's own stats files frame for frame, the
  switch included (the old run's final line added its last 134 frames to 6.0.0).
- **What this does not show:**
  - The drop from 9.3% to 4.0% is on the clips the 26 reviewed frames came from, so it shows the model is surer on
    footage it was trained on, not that it is more accurate.
  - All data is from one day, so the chart has one point per version. A drift over days was not observed.
- **Tests:** counting, races, odd reports, the registry and the chart's states are covered by
  `tests/test_drift.py` and `tests/test_drift_qa.py`.

### Quality gate: a worse model does not reach the devices on its own
Every new package is compared with the version the devices run now, on the same validation frames, before devices
that follow the newest version may get it:
- **Detection:** both packages' default models (FP32 or INT8, the files devices actually run) are run on the new
  package's validation frames, exactly as the package runs them (with its tiling, if it has one). The new package is held if its mAP50 is more than
  1 point lower, or its precision or recall at confidence 0.25 more than 5 points lower.
- **Classification and segmentation:** the training scores (balanced accuracy, mean IoU) are compared, but only
  when both models were trained on the same dataset version. Otherwise the package is held as not comparable.
- **Also held:** a package whose classes changed, whose dataset is gone, or whose check failed with an error (the
  build itself never fails because of the gate).

A held package is marked in Deploy → Model versions with the numbers it was compared on. "Send to the devices"
releases it, and a pin still puts any version on the devices by hand. A pin does not change what later packages are
compared with: always the newest package the gate let out. Packages built before the gate go out as before. Tests: `tests/test_gate.py` and `tests/test_gate_qa.py` run real ONNX models on real frames, including through the
package job. The check takes about 15 s per build on 200 validation frames (CPU), about 90 s with tiling.

On the retraining-loop project the gate passes 7.0.0 against 6.0.0 on its 17 validation frames:
- mAP50 0.994 vs 0.968, recall 1.00 vs 0.94;
- precision 0.895 vs 0.941, one more false box, within the 5-point margin.

On 17 frames one box moves precision or recall by about 6 points, so the gate cannot tell a small gain from noise
there. It needs a validation set of hundreds of frames, which is the next step (an event benchmark on new datasets).

## Architecture
```
web/ (Vite + React + TS)  --/api-->  backend/cognitix (FastAPI)
  service.py      pipeline stages; every edit stored as a revision (before/after) -> undo, history, provenance
  agents.py       Claude structured-output roles: planner, labeler (VLM), training plan, copilot
  harness.py      agent loop: tools, human gate, budgets, key failover, persisted steps, resume
  agent_audit.py  label auditor agent + findings
  agent_ml.py     ML engineer agent: write / static check / smoke test / approval / full training job
  train_plan.py   training plan: model catalog per task, data facts, Claude's proposal, human approval -> training
  llm.py          role -> key slot (1..3), spend from API usage, per-key / shared-pool / per-project limits, cache
  jobs.py         background jobs with progress in SQLite; "interrupted" after a crash, resumable
  video.py        probe, H.264 preview, diverse keyframe selection
  media_import.py photos and YOLO / COCO .zip datasets: read in memory, never extracted by name; size, count and ratio caps
  zeroshot.py     free local open-vocabulary detector (YOLOE) for pre-labeling
  tracking.py     tracks from verified boxes (OpenCV MIL), cached per run
  events.py       event rules (zone entry, dwell, line, count, missing, proximity), pure Python, shipped inside the edge package too
  export.py       YOLO / COCO / manifest
  ml/             YOLO training, ONNX runtime (numpy + cv2 + onnxruntime only), package builder;
                  ml/stream.py: live RTSP / HTTP / USB cameras for the package (newest frame, reconnects, bounded state)
                  ml/alerts.py: event alerts for the package (Telegram, webhook, e-mail with the frame; event clips)
                  ml/feedback.py: uncertain frames to the device outbox and on to Cognitix
                  ml/health.py: camera health (no frames, frozen, blind, moved, slow), shipped inside the package
                  ml/device.py: device agent (updates, health window, roll back), shipped as device.py
  devices.py      device tokens (hashed), frames back from devices, the version devices run, their reports,
                  unsure-frame counts per run and per day (drift)
  device_api.py   device gateway (port 8010): /device/v1 routes only, each behind the device's token
data/ (git-ignored): SQLite, frames, datasets, runs, agent runs, packages, downloaded clips
```
Environment variables: see `.env.example`. Keys stay on the server; the UI only sees slot numbers and spend.

## Data source
Safe and Unsafe Behaviours dataset, O. Önal and E. Dandıl, CC BY 4.0, https://doi.org/10.17632/xjmtb22pff.1

Clips are downloaded from the Voxel51 mirror on Hugging Face by `scripts/fetch_demo_data.ps1` and are not stored in git.

Segmentation example: "Spill det" v2 by Rahul, Roboflow Universe, CC BY 4.0,
https://universe.roboflow.com/rahul-mlibg/spill-det-ygyq1 — downloaded by hand into `data/external/`, not stored in
git. Other datasets and model licences: [docs/THIRD_PARTY_LICENSES.md](docs/THIRD_PARTY_LICENSES.md).

## How Claude Code was used (real cases from this build)
1. **VLM boxes had the wrong Y axis.** The labeler first returned boxes in 0..1000 normalised coordinates. Comparing
   the first real response with the demo's ground-truth boxes showed X within 1% but every Y scaled by ~0.57.
   Fix: ask for pixels of the image as sent, state its size in the prompt, normalise on the server, bump the prompt
   version so stale cache entries are not reused. Boxes now match ground truth within ~1%.
   Landed in [3964b35](https://github.com/NuraliKuzhagaliev/Cognitix/commit/3964b35).
2. **Under-training caught by measuring, not by metrics.** A 30-epoch model reported mAP50 = 1.0 on 3 val frames, but
   the packaged runtime produced 38 events instead of 2. Checking the ONNX decoder against ultralytics' own prediction
   proved the decoder right and the model wrong (it boxed the wall racks): 30 epochs on 13 images is only 30 optimiser
   steps. At 100 epochs the edge run finds exactly the 2 real entries; the UI now defaults to 100 epochs and warns
   about tiny datasets. Landed in [3964b35](https://github.com/NuraliKuzhagaliev/Cognitix/commit/3964b35).
3. **Independent security review found a code-execution path.** A reviewer agent showed that a class name with a
   newline could add a `download:` key to `data.yaml`, which ultralytics executes. Class ids are now restricted to
   `[a-z0-9_]{1,40}`, `names` is written as JSON, and Host/Origin checks close DNS rebinding against localhost.
   Landed in [3964b35](https://github.com/NuraliKuzhagaliev/Cognitix/commit/3964b35).

Agent harness and both agents: [03cab84](https://github.com/NuraliKuzhagaliev/Cognitix/commit/03cab84);
Agents screen, human gate, findings in Validate: [d6be106](https://github.com/NuraliKuzhagaliev/Cognitix/commit/d6be106);
held-out clip evaluation script: [cc3c6a9](https://github.com/NuraliKuzhagaliev/Cognitix/commit/cc3c6a9).
