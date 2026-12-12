# Event benchmark: false alarms and missed events on cameras the model never saw

Measured 2026-12-12. Code: `backend/cognitix/event_bench.py` (pure computation; tests in
`backend/tests/test_event_bench.py` and `test_event_bench_qa.py`) and `scripts/bench_events.py` (data, training,
detection, evaluation, summary). Rules and zones: `benchmarks/events/*.json`, fixed before any result was seen and the
same for every camera of a set.

## What is compared
- **Reference events** come from the dataset's own per-frame boxes and track ids, run through the same rules
  (`events.RuleSet`) at the same sampled frames as the pipeline. Neither our model nor Claude produces them.
- **Pipeline events** are what a camera reports: the packaged ONNX detector (`runtime.Detector`, conf 0.25, run on
  the CPU) → `runtime.IouTracker` → the rules, with the rule state of lost tracks dropped, as in `stream.RulesMonitor`.
- **Oracle run**: the dataset's boxes (without their ids) through the same tracker and rules. It shows the errors the
  tracker and the rules add on their own, with a perfect detector.
- Both sides forget an object the rules have not seen for more than 15 samples (3 s at 5 samples/s; the tracker's
  `max_age`). The dataset keeps ids through long occlusions; no camera can know that a person invisible for 18 s stayed
  in the zone.
- Boxes lower than 2% of the frame height, and boxes centred in areas the dataset left unannotated (UA-DETRAC
  ignored regions), are left out of the rules on both sides. The tracker still sees every box, as on a camera.
- A pipeline event matches a reference event of the same rule within 2 s, with anchors within 0.1 of the frame
  (when both have one; a count event has none), and for a line crossing in the same direction. The matching is
  one-to-one with as many pairs as possible. Unmatched pipeline events are **false alarms**, unmatched reference events
  are **misses**. One badly tracked event (anchor too far, wrong direction) counts as one of each.
- 95% intervals: exact Poisson (false alarms per hour), Wilson (miss share), and a bootstrap over cameras (whole
  cameras resampled 2000 times). The bootstrap interval also covers cameras being unlike each other and is the one to
  quote.

## Data and splits
| Set | Video | Model trained on | Tested on |
|---|---|---|---|
| UA-DETRAC, fold A | real road cameras, 25 fps, 960×540 | official train split (60 sequences) | official test split (40 sequences, 19 places) |
| UA-DETRAC, fold B | same | official test split | official train split (60 sequences, 32 places) |
| NVIDIA warehouse | synthetic, 30 fps, 1080p | scenes 017/018/019 (9 videos, two buildings) | scenes 000/006/020 (38 videos, a third building) |

- Every camera is judged by a model that never saw it. The eight most similar train/test pairs of UA-DETRAC sequences
  (median background, correlation 0.55–0.69) were checked by eye: all are different places.
- A "camera" in the bootstrap is a place: sequences sharing the first four digits, plus three places found under two
  prefixes (MVI_3980/3981/3982, 4073/4075, 3950/3951).
- Frames the UA-DETRAC XML leaves out inside a sequence are empty road (all 26 such gaps checked).
- Scenes 000, 006 and 020 of the NVIDIA set share one map (one building), so all three are test data.
- Validation (early stopping only) is not as clean: in both UA-DETRAC folds one validation place is also a training
  place under another prefix, and warehouse validation camera 018/Camera_0002 has the pose of training camera
  017/Camera_0002. The test sets are not affected.
- Samples: 5 per second (UA-DETRAC every 5th frame, warehouse every 6th), as an edge device running about that rate.
- Models: YOLO11n, 640 px, the app's own trainer on the GPU until convergence (UA-DETRAC A: 60 epochs, mAP50 0.935 on
  validation; B: 94 epochs, 0.920; warehouse: 64 epochs, 0.956).

## Results (5 samples per second)
| Run | Cameras | Hours | Reference events | False alarms / h (95%: Poisson; cameras) | Missed (95%: Wilson; cameras) |
|---|---|---|---|---|---|
| UA-DETRAC A, model | 19 | 0.63 | 1584 | 435 (384–489; 322–557) | 15.3% (13.6–17.1%; 10.6–20.8%) |
| UA-DETRAC A, oracle | 19 | 0.63 | 1584 | 89 (68–116; 42–162) | 9.4% (8.1–10.9%; 5.7–13.5%) |
| UA-DETRAC B, model | 32 | 0.93 | 4689 | 858 (799–919; 569–1132) | 64.5% (63.1–65.9%; 50.8–74.6%) |
| UA-DETRAC B, oracle | 32 | 0.93 | 4689 | 709 (656–765; 413–1001) | 62.3% (60.9–63.6%; 47.6–73.1%) |
| **UA-DETRAC A+B, model** | **51** | **1.55** | **6273** | **687 (647–730; 507–888)** | **52.1% (50.8–53.3%; 37.6–63.1%)** |
| Warehouse, model | 38 | 3.17 | 3539 | 195 (179–211; 113–294) | 91.8% (90.9–92.7%; 88.4–94.0%) |
| Warehouse, oracle | 38 | 3.17 | 3539 | 298 (279–318; 178–435) | 19.1% (17.8–20.4%; 14.7–24.8%) |

The oracle on UA-DETRAC B at a higher sampling rate: 12.5/s — 12 false alarms per hour (1–27), 1.2% missed;
25/s — 1 per hour (0–3), 0.0% missed.

Per rule (UA-DETRAC A, model): line crossing 249 false alarms per hour, 12% missed; zone entry 142 per hour, 20%;
"in the zone 20 s" 40 per hour, 19%. Warehouse oracle: "person next to a forklift" 288 per hour of the 298.

## What the numbers say
1. **The tracker is the first thing to fix, not the model.** With perfect boxes the IoU tracker at 5 samples/s gives
   709 false alarms per hour and misses 62% of events on the faster roads (fold B). There a vehicle's box overlaps its
   own previous box by less than 0.3 in 74–91% of steps, so every sample starts a new track. At 25 samples/s the same
   tracker and rules make almost no errors (1 per hour, 0%). Two further mechanisms were seen on the frames:
   - A lost track keeps its old box for 3 s, and the next vehicle arriving at the line takes it over. This gives a
     "backward" crossing and silences the real crossing through the cooldown.
   - In crowds of people, an id switch makes a new person–forklift pair, and the pair alarms again.
2. **The detector adds the rest on unseen roads.** It adds 346 false alarms per hour on fold A (435 against 89 with
   the oracle). Eight sampled false alarms were all genuine pipeline errors: box jitter at the line or zone edge,
   objects cut by the frame edge, late events after a broken track. The dataset's labels were complete on those frames.
3. **The warehouse detector does not carry over to a new building.** Validation mAP50 was 0.956, yet on the test
   building it finds 15% of people, 14% of forklifts and no pallet trucks (box recall at IoU 0.5). The training
   buildings hold only 4–5 distinct objects (2–3 people, 1–2 forklifts, one pallet truck). The model learned those
   objects, not the classes. Validation on frames of the same objects says nothing about a new site: its mAP50
   was already 0.95 after the first epoch (one validation camera has the pose of a training camera), so early stopping
   could not see the overfitting. Recall in the test building: people taller than 15% of the frame 54%, 5–15% only
   6%; pallet trucks are found as another class.
4. **Against the target of ≤ 2–3 false alarms per camera per day (~0.1/h), the pipeline is 3–4 orders of magnitude
   off on these scenes.** These roads carry about 2500–5000 reference events per hour, far busier than a warehouse
   aisle. False alarms per hour scale with traffic, so the share of pipeline events that are wrong (17% on fold A,
   32% on fold B) is the fairer comparison between scenes.

## Limitations
- One sampling rate (5/s) for the model runs. The detection cache holds only those frames.
- The warehouse set is synthetic. No real warehouse video with per-frame tracks is publicly available (see
  `docs/DATASETS.md`).
- MOT17 (people, static cameras) was downloaded, but only 72 s of it is static-camera video, so it is not used here.
- Matching tolerances (2 s, 0.1 of the frame) are a choice. A late event beyond 2 s counts as one false alarm and one
  miss.
- UA-DETRAC is for non-commercial research. It is used here for internal evaluation only (see
  `docs/THIRD_PARTY_LICENSES.md`).

## Reproduce
```
python scripts/bench_events.py prepare-detrac --fold A      # and --fold B, prepare-warehouse
python scripts/bench_events.py train --data data/bench/detrac_A --run data/bench/runs/detrac_A
python scripts/bench_events.py detect --set detrac-A --model data/bench/runs/detrac_A/train/weights/best.onnx --out data/bench/dets/detrac-A
python scripts/bench_events.py evaluate --set detrac-A --dets data/bench/dets/detrac-A --out data/bench/reports/detrac-A-model.json
python scripts/bench_events.py evaluate --set detrac-A --out data/bench/reports/detrac-A-oracle.json   # oracle
python scripts/bench_events.py summary data/bench/reports/*.json
```
Times on the laptop: training 50–90 min per model on an RTX 4060 Laptop GPU. Detection is 28–38 ms per frame on the
CPU (one process; several processes in parallel were ten times slower per frame). Evaluation takes about a minute
per set.
