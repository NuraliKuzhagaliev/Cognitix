# Event benchmark: false alarms and missed events on cameras the model never saw

Measured 2026-12-12. Code: `backend/cognitix/event_bench.py` (pure computation; tests in
`backend/tests/test_event_bench.py` and `test_event_bench_qa.py`) and `scripts/bench_events.py` (data, training,
detection, evaluation, summary). Rules and zones: `benchmarks/events/*.json`, fixed before any result was seen and the
same for every camera of a set.

## What is compared
- **Reference events** come from the dataset's own per-frame boxes and track ids, run through the same rules
  (`events.RuleSet`) at the same sampled frames as the pipeline. Neither our model nor Claude produces them.
- **Pipeline events** are what a camera reports: the packaged ONNX detector (`runtime.Detector`, conf 0.25, run on
  the CPU) → the tracker → the rules, with the rule state of lost tracks dropped, as in `stream.RulesMonitor`. The
  tracker is `runtime.MotionTracker` (the camera default since this benchmark) or `runtime.IouTracker` (the earlier
  one), chosen with `--tracker`.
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
| NVIDIA warehouse | synthetic, 30 fps, 1080p | scenes 017/018/019 (9 videos, one building) | scenes 000/006/020 (38 videos, another building; the cameras are pinned in `bench_events.py`) |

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
First run, IoU tracker:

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

Same detections, `MotionTracker`. Its parameters (gate 0.5, new_gate 1.0, max_ratio 1.6, smooth 0.5) were set once
before its first run and not swept. Its design, though, came from looking at these test sets (the IoU overlaps of fold
B). MEVA (real calm cameras, below) supports the gain in direction, on a small sample:

| Run | Cameras | Hours | Reference events | False alarms / h (95%: Poisson; cameras) | Missed (95%: Wilson; cameras) |
|---|---|---|---|---|---|
| UA-DETRAC A, model | 19 | 0.63 | 1584 | 409 (360–462; 294–536) | 9.0% (7.7–10.5%; 5.5–12.9%) |
| UA-DETRAC A, oracle | 19 | 0.63 | 1584 | 10 (4–21; 3–19) | 1.1% (0.7–1.8%; 0.4–2.3%) |
| UA-DETRAC B, model | 32 | 0.93 | 4689 | 469 (426–515; 361–577) | 15.6% (14.6–16.6%; 9.9–21.4%) |
| UA-DETRAC B, oracle | 32 | 0.93 | 4689 | 99 (80–122; 45–168) | 10.1% (9.3–11.0%; 5.2–14.6%) |
| **UA-DETRAC A+B, model** | **51** | **1.55** | **6273** | **445 (412–479; 365–527)** | **13.9% (13.1–14.8%; 9.5–18.7%)** |
| Warehouse, model | 38 | 3.17 | 3539 | 206 (190–222; 123–308) | 90.1% (89.0–91.0%; 85.9–92.6%) |
| Warehouse, oracle | 38 | 3.17 | 3539 | 253 (236–271; 153–363) | 7.8% (7.0–8.7%; 5.7–10.6%) |

Per rule, UA-DETRAC A, model, motion tracker:

| Rule | False alarms per hour | Missed |
|---|---|---|
| line crossing | 257 | 5% |
| zone entry | 131 | 14% |
| "in the zone 20 s" | 18 | 23% |

Warehouse oracle, motion tracker: "person next to a forklift" gives 249 of the 253 false alarms per hour.

### Optional line settings (`band`, `skip_cut`; off by default)
Measured on the line rule with the motion tracker against a fixed truth (the rule without them over the dataset's
tracks), since with them the reference itself changes:

| Setting | Fold A: false / h | Fold A: missed | Fold B: false / h | Fold B: missed |
|---|---|---|---|---|
| none | 257 | 4.8% | 266 | 8.9% |
| band 0.02 | 160 | 9.7% | 317 | 16.7% |
| skip boxes cut by the frame | 42 | 17.8% | 50 | 23.4% |
| both | 32 | 23.1% | 165 | 31.2% |

- Skipping cut boxes removes most false crossings. They come from vehicles at the left and right frame edges: only
  boxes cut at the sides matter, skipping bottom-cut boxes alone changes nothing. But with a full-width line it also
  drops real crossings by vehicles still entering the view.
- A line that ends away from the frame edges should lose less; this is not measured.

## What the numbers say
1. **The tracker is the first thing to fix, not the model.** With perfect boxes the IoU tracker at 5 samples/s gives
   709 false alarms per hour and misses 62% of events on the faster roads (fold B). There a vehicle's box overlaps its
   own previous box by less than 0.3 in 74–91% of steps, so every sample starts a new track. At 25 samples/s the same
   tracker and rules make almost no errors (1 per hour, 0%). Two further mechanisms were seen on the frames:
   - A lost track keeps its old box for 3 s, and the next vehicle arriving at the line takes it over. This gives a
     "backward" crossing and silences the real crossing through the cooldown.
   - In crowds of people, an id switch makes a new person–forklift pair, and the pair alarms again.

   `MotionTracker` (constant-velocity prediction; centre-distance matching for tracks seen in the previous sample;
   lost tracks coast on and match only by overlap with their predicted box, after the active ones) brings the oracle
   to 10 false alarms per hour and 1.1% missed on fold A, 99 and 10% on fold B. On the warehouse it reaches 7.8% missed,
   but the proximity re-alarms stay. It is now the default on cameras.
2. **The detector is the larger share now.** With the motion tracker it gives 409 false alarms per hour on fold A,
   against 10 with the oracle (with the IoU tracker: 435 against 89). Eight sampled false alarms were all genuine pipeline errors: box jitter at the line or zone edge,
   objects cut by the frame edge, late events after a broken track. The dataset's labels were complete on those frames.
3. **The warehouse detector does not carry over to a new building.** Validation mAP50 was 0.956, yet on the test
   building it finds 15% of people, 14% of forklifts and no pallet trucks (box recall at IoU 0.5). The training
   buildings hold only 6 people, 5 forklifts and 3 pallet trucks (distinct ids). The model learned those
   objects, not the classes. Validation on frames of the same objects says nothing about a new site: its mAP50
   was already 0.95 after the first epoch (one validation camera has the pose of a training camera), so early stopping
   could not see the overfitting. Recall in the test building: people taller than 15% of the frame 54%, 5–15% only
   6%; pallet trucks are found as another class.
4. **Against the target of ≤ 2–3 false alarms per camera per day (~0.1/h), the pipeline is 3–4 orders of magnitude
   off on these scenes.** These roads carry about 2500–5000 reference events per hour, far busier than a warehouse
   aisle. False alarms per hour scale with traffic, so the share of pipeline events that are wrong is the fairer
   comparison between scenes. With the IoU tracker it was 17% on fold A and 32% on fold B; with the motion tracker it
   is 15% and 10%.

## Where the errors come from: the cause matrix (2026-12-13)
`causes` judges the same reference events at four levels and gives every false alarm and miss one likely cause.
Report: JSON with `reference_kind: rule_on_gt`, a hash of the settings that decide a match (`config_key`), the
detection cache key, the package's SHA-256, counts per level and rule, and the list of errors with clip, frame and
cause. Two runs give the same report (test).

Levels:
1. Reference tracks + rules. This is the reference itself, so it has 0 errors by construction while the reference is
   the rules on the dataset's tracks. With a human reference this row would show the rules' own errors.
2. Reference boxes without ids + tracker + rules: what the tracker adds.
3. The model's cached boxes + tracker + rules: what the detector adds.
4. The deploy package, built by the app's `build_package` and unpacked, run on the video files with its own copy of
   the runtime at its stored rate: decoding, preprocessing and the runtime as shipped. Video sets only.

Causes (heuristic, on IoU ≥ 0.5 between tracked and reference boxes; it says where to look, not a verdict):
- **detector**: a box on nothing or misplaced; a real object not found, or found in fewer than half of the samples
  before the event.
- **id_switch**: found, but the tracker gave the object (or the other object of a pair) a new id. For a false alarm the
  new id must be younger than the rule's wait plus 2 s, and the object must already have had the event; for a miss the
  object was followed under two ids in that window and no track of it fired the rule near that time.
- **duplicate**: one event more than the reference has at that place and time. Either the same object has two tracks
  at once, or the events of several close objects (a crowd) could be paired either way.
- **rule**: the same objects under the same ids, and the rule still decides otherwise than on the reference. Usually a
  box a little off at a zone edge or line, or a timer one sample apart. Against a human reference this would be a rule
  error proper.
- **unjudged**: an object the reference leaves out (smaller than `min_h`, in an unannotated area). Possible only at
  level 4: at levels 2–3 the rules see only the boxes the reference judges.

Objects are paired one to one per frame (best overlap first), so one pipeline box cannot stand for two reference
objects. A count rule over the zone compares the boxes inside the zone only. The settings that decide a match, the
tracker, its `max_age` and the pairing IoU are hashed into `config_key`.

| Set, level | False alarms / h | FA: detector / id switch / duplicate / rule | Missed | Miss: detector / id switch / rule |
|---|---|---|---|---|
| UA-DETRAC A, reference boxes | 9.6 | 0 / 0 / 1 / 5 | 1.1% | 0 / 16 / 2 |
| UA-DETRAC A, model | 409 | 55 / 2 / 26 / 173 | 9.0% | 20 / 18 / 105 |
| UA-DETRAC B, reference boxes | 99 | 0 / 10 / 6 / 76 | 10.1% | 0 / 435 / 40 |
| UA-DETRAC B, model | 469 | 65 / 8 / 66 / 296 | 15.6% | 142 / 373 / 215 |
| Warehouse, reference boxes | 253 | 0 / 655 / 109 / 38 | 7.8% | 0 / 193 / 83 |
| Warehouse, model | 206 | 563 / 22 / 5 / 62 | 90.1% | 3121 / 24 / 42 |
| Warehouse, package | 206 | 562 / 22 / 5 / 62 | 90.1% | 3121 / 24 / 42 |

What it shows:
- **The shipped package reproduces the benchmark.** 651 false alarms against 652, the same misses. The one event of
  difference is in "person next to a forklift". The cached boxes were kept at confidence ≥ 0.1 and filtered at 0.25;
  the package runs NMS at 0.25 (not checked further). The detection cache predates the model hash, so that levels 3
  and 4 used the same ONNX file is taken on its path; the report says so (`same_model_as_level_3`). New caches carry
  the hash, and `causes` refuses a package whose model differs from it.
- **On the roads the model's false alarms are mostly not the detector's.** On fold A, 173 of 256 come from objects
  found under one id, where the rule still decides otherwise than on the reference: box jitter at the line (104) and at
  the zone edge (65), as the eight frames checked by eye had suggested. Missed events on fold B are mostly id switches
  (373 of 730). So a
  steadier box (smoothing, a band, a crossing confirmed over two samples) and the tracker matter as much as a stronger
  model.
- **In the warehouse the detector is the whole story** (3121 of 3187 misses). With perfect boxes, id switches make
  655 of the 802 false alarms (650 of them in "person next to a forklift"). These are the pair re-alarms of "person next to a forklift": the forklift or the person
  gets a new id, so the pair is new.

## "Person next to a forklift": one alarm per situation, not per pair of ids (2026-12-13)
The cause matrix showed that, with perfect boxes, 650 of the 789 false alarms of this rule were id switches: the
tracker renamed the person or the vehicle, the pair was new, and the rule alarmed again. Now the alarms belong to a
situation. A new pair whose person stands within `dedupe_radius` (default 0.08 of the frame, as in the "missing
helmet" and zone-entry rules) of a situation alarmed in the last `cooldown_s` joins it. The situation's place follows
its people, and it reminds once per `cooldown_s` whichever of its pairs is there. The cost: a second person at the very
same spot, or one person between two vehicles, gets no alarm of their own. `dedupe_radius: 0` restores per-pair alarms.
After a gap (reconnect, file played again) the situations are dropped, because time may start over.

Chosen on the validation building B (scenes 010, 011, 21 cameras, 1.75 h, 177 reference events of the rule, perfect
boxes):

| Radius | False alarms | Missed (per reminder) | Missed with no alarm of the rule within 10 s and 0.1 |
|---|---|---|---|
| 0 (per pair) | 56 | 13 | 1 |
| 0.04 | 26 | 11 | 1 |
| 0.08 | 12 | 18 | 1 |
| 0.12 | 18 | 30 | 4 |

0.08 was kept. The sample is small: one uncovered miss decides between settings. Then the closed test. It was
measured twice: once with a first version, in which a joined pair still sent its own reminders (QA found it; 287
false alarms, 15 uncovered misses), and once after that fix. The radius was not changed between the two.

| Closed test, rule "near" | Reference events | False alarms (id switch) | Missed | Uncovered misses | Uncovered false alarms |
|---|---|---|---|---|---|
| perfect boxes, per pair (before) | 2538 | 789 (650) | 144 (5.7%) | 13 | 22 |
| perfect boxes, per situation (after) | 1194 | 219 (52) | 258 (21.6%) | 14 | 25 |
| model, per pair (before) | 2538 | 382 (10) | 2511 | 2430 | 356 |
| model, per situation (after) | 1194 | 335 (7) | 1175 | 1141 | 319 |

- False alarms of the rule fell by 72% with perfect boxes (789 → 219). All rules together: 253 → 73 per hour.
- Both sides follow the same rule, so the reference has fewer events too (2538 → 1194): part of the drop comes from
  the new definition of an event, not only from fewer errors.
- Counted per reminder, misses rose (144 → 258). Uncovered misses barely moved (13 → 14): the extra misses are
  reminders that came at another moment than on the reference, inside a situation that was alarmed.
- With the model's boxes the detector still dominates: it finds too few forklifts (see above).
- Every cause report now has `uncovered`: misses with no event of their rule on the pipeline side within the rule's
  cooldown (at least the 2 s window) and 0.1 of the frame, and false alarms with no reference event so close. It
  counts events, not situations: a situation missed for 30 s with a 10 s reminder counts 3, and an event of another
  person close by can cover a miss. It matters only for rules that repeat while a situation lasts.
- The tables above this section were measured with the per-pair rule.

**"Only while the vehicle moves"** (`other_min_speed`, share of the frame per second in normalised x and y; off by
default; a checkbox in the rules editor sets 0.02). The speed is measured over about 1 s (one older position, up to
2 s back, when frames are sampled more rarely); an object followed for less than 0.5 s counts as not moving yet. It
could not be chosen on the validation building: its 18 vehicle tracks are parked props that never move. In the
training buildings' ground truth 60% of one-second vehicle speeds are exactly 0 and moving vehicles spread from 0.005
to 0.09. Detector jitter on a parked vehicle is not measured yet, so 0.02 is a starting value, not a tuned one, and
the option was not measured on the closed test.

**Saved projects:** a rule saved before this change has no `dedupe_radius`, so the next event check gives it 0.08:
the same rule version then gives fewer events, and verdicts on events that are no longer produced go with them.

## MEVA: false alarms per hour on real cameras, stock YOLO11n (2026-12-14)
MEVA (CC BY 4.0) is the closed test of real fixed cameras: 8 cameras at a school, an admin building, a hospital and a
bus stop, 6 five-minute clips each, 4.0 h at 30 fps, measured once. Nothing was tuned on it. Detector: stock YOLO11n
with COCO weights (640, conf 0.25; car, truck, bus and motorcycle count as "vehicle"), so this is the baseline before
detectors are compared. Rules (`benchmarks/events/meva.json`, fixed before the run, with the same zone, thresholds and
sampling step of 5/s as the other sets): a person enters the zone, a person stays 20 s, 3 or more people in view for
3 s, a vehicle enters the zone.

MEVA boxes exist only for actors of 37 scripted activities while the activity lasts, so they cannot be the reference
for every event. Instead (`scripts/bench_meva.py`):
- events per hour are counted exactly; intervals resample whole cameras and add the count's Poisson spread;
- false alarms come from a random sample of 10 events per rule (seed 0), judged on 2–4 frames each by Claude, not a
  human (`benchmarks/meva_review.json`): per rule, events per hour x the false share; the interval draws cameras and
  the share (Jeffreys beta) together;
- the trackers are compared on the events only one of them reports (all of them reviewed);
- misses are measured only where the annotation is complete: an actor in the zone for at least 22 s during a long
  activity (talking, texting, reading) must get the 20 s event within 24 s of the stay's start.

| Rule | Events / h, motion (95%, cameras) | IoU tracker | Reviewed: false / judged | False alarms / h (95%) |
|---|---|---|---|---|
| person enters the zone | 9.7 (1.4–19.7) | 8.7 | 1 / 9 (1 unclear) | 1.1 (0.1–5.1) |
| person in the zone 20 s | 1.5 (0.0–5.2) | 0.5 | 0 / 6 | 0 (0–0.8) |
| 3+ people in view 3 s | 2.2 (0.6–4.9) | 2.2 | 0 / 9 | 0 (0–0.6) |
| vehicle enters the zone | 4.0 (0.6–9.2) | 4.0 | 0 / 10 | 0 (0–1.0) |
| **all** | **17.5** | 15.5 | 1 / 34 | **1.1 (0.2–5.6)**; 1.9 (0.4–7.1) if "unclear" is false |

- **About 1 false alarm per camera-hour** on these calm scenes with the stock model, against the target of ~0.1. Every
  false one seen is the same thing: a person walking along the bottom edge of the zone on one camera (G328), whose
  foot point grazes the edge. The number depends on where the generic zone happens to cut each scene, and the events
  are far from even: 17 of the 39 entries come from one camera, 4 cameras give none.
- **Long stays are all missed, by both trackers: 0 of 5 activities (10 actors), all on one camera (G328).** The
  detector finds these people on only 1–35% of the frames of their stay (far, standing, close together; boxes 3–11%
  of the frame high), so no track lasts 20 s: the longest one-id run is 12 s. This is the detector, not the tracker.
  Two dwell events did come, 62 s and 176 s into stays of 64 s and 180 s: too late to count.
- **Tracker:** the two differ on 10 of about 70 events. The motion tracker's own 9: 6 true (5 of them 20-s stays the
  IoU tracker splits), 3 false (a walker on the zone edge entering again); the IoU tracker's own 1: true. So on real
  calm cameras the motion tracker keeps people longer (6 against 2 stay events, all checked true) at the cost of a few
  re-entries. A small sample: it supports the gain measured on the roads, it does not size it.
- **Not measured here:** misses of entries and vehicles (no complete reference), the thermal cameras, a human review.
  The review was not blind (the pictures were named by set when judged; they have neutral, shuffled names since).
  COCO's car, truck and bus are kept apart in the detector's per-class NMS, so one vehicle can carry two "vehicle"
  boxes (2,862 such pairs in 72,039 frames); no extra vehicle event came from it.

## Warehouse detector trained on the merged set: validation building B (2026-12-14)
The first warehouse model learned 6 people and 5 forklifts. Retrained on the merged set `warehouse_v2`
(`docs/DATASETS.md`: NVIDIA training buildings, LOCO and Construction-PPE; 5 classes with robots apart),
YOLO11n at 640, the same recipe (stopped at epoch 67, best 43, 60 min on the GPU; validation mAP50 0.60,
mAP50-95 0.47). Both models were run on validation building B: 21 cameras, 31,500 frames. Neither model was
trained on it. Its frames are in the new set's validation split, which picks the best epoch, so the new model's
numbers are slightly optimistic. The closed-test building A is kept for the final choice.

| Building B | Old model (6 people) | New model (`warehouse_v2`) | Dataset boxes (oracle) |
|---|---|---|---|
| People found (box recall, IoU 0.5) | 24% (taller than 15% of the frame: 51%, 5–15%: 8%, under 5%: 1%) | **78%** (98%, 74%, 26%) | — |
| Forklifts found | 12% (21%, 2%, 0%) | **52%** (75%, 32%, 0%) | — |
| Share of person / forklift boxes that are right | 58% / 12% | **87% / 80%** | — |
| False alarms per hour (95%: Poisson; camera bootstrap) | 347 (320–376; 211–515) | **67** (56–81; 29–130) | 8 |
| Missed events | 65% (62–69%) | **21%** (18–24%; 10–34%) | 4% |

Per rule (new model): entering the zone 400 of 417 found with 9 false alarms; dwell 33 of 39 with 11; "person next
to a forklift" 61 of 144 with 70; crowd 27 of 57 with 28. The rules that pair or count objects are now the weak
part: each depends on two detections at once. Building B has no pallet trucks, so that class is not measured here.

Where the new model's errors come from (`causes`): of 118 false alarms, 74 come from the detector, 30 from the rules
and 14 from the tracker (id switches, duplicates); of 136 missed events, 90 are the detector's, 40 the rules' and 6 id
switches. QA looked at the false alarms: 31 of the 70 "person next to a forklift" alarms come from two static
"person" boxes on a rack and a wall edge next to parked forklifts, re-firing after each 10 s cooldown; 23 are real
people with a jittering forklift box or distance. Crowd false alarms are re-triggers when the count flickers
because small people are missed (26% found). None were caused by robots; the old model put 4258 person and 5559
forklift boxes on robots, the new one 830 person boxes. Building B frames also sit in the new set's validation
split (every 150th frame, 4% of the frames scored), used only to pick the best epoch: about 0.01 mAP of selection.
Reports: `benchmarks/boxes/warehouse-val-v{1,2}.json` (`bench_events.py boxes`).

## Detector comparison on validation building B (stage V, 2026-12-18)
Eight detectors were trained on the same set (`warehouse_v2`, 5 classes) and run on the same 21 cameras of
building B (31,500 frames, 5/s). The rules, tracker and zone are unchanged. All numbers below are on validation
building B; the closed test (building A, MEVA) is still untouched and will be run once for the final pick.

How each was trained:

| Candidate | Where | Recipe | Epochs (best) | Time |
|---|---|---|---|---|
| YOLO11n / s, 640 | RTX 4060 Laptop | Ultralytics, COCO weights, early stop 25 | 67 (43) / 63 (39) | 1.0 h / 2.3 h |
| YOLO11m, 640 | laptop, then Modal A100 40 GB | same; 32 epochs on the laptop, resumed from its checkpoint on Modal (validation mAP50 0.646, mAP50-95 0.528) | 60 (36) | 4.9 h + 0.4 h |
| YOLO11l, 640 | Modal A100 | same | 63 (39) | 1.4 h |
| YOLOE-26L fine-tuned, 640 | Modal A100 | Ultralytics YOLOEPETrainer, all layers | 92 (67) | 2.4 h |
| RF-DETR Medium, 576 | Kaggle T4 | `rfdetr` 1.13.2, early stop 8 | 13 | 3.6 h |
| D-FINE Medium, 640 | Kaggle T4 | transformers Trainer, our augmentation, stop on eval loss | 14 (10) | 3.7 h |
| DEIMv2-M, 640 | Modal A100 | official code (commit `bb23760`), the README fine-tuning recipe (20 + 12 epochs) | 32 (21) | 2.3 h |

Every candidate reaches the tracker the same way: DETR-style heads (RF-DETR, D-FINE, DEIMv2) have no NMS of their own
and can put two queries on one object, so their boxes get the class-wise NMS at IoU 0.45 that the package's ONNX path
applies to YOLO, and are clipped to the frame (`detect_native.py postprocess`; clipping comes before NMS there and
after it on the ONNX path, which differs only for boxes crossing the frame edge; the first table, before the
independent review, lacked it and counted DEIMv2's duplicates as separate tracks). DEIMv2 started from the official
COCO weights: 756 of its 767 tensors load with matching shapes (the class heads differ) and the trained backbone is
at cosine 0.99 to them. YOLO11m's boxes were made on a Modal GPU (`scripts/modal_bench.py`); the same run of YOLO11l
there gave the laptop's events exactly (58 false alarms, 121 missed of 657); the number of boxes at confidence 0.25 or
more differs in 78 of 31,500 frames (float rounding of another GPU).

Boxes (IoU 0.5) and events at the configured threshold (0.25):

| Candidate | People found (under 5% of the frame) | Person boxes right | Forklifts found | Forklift boxes right | False alarms / h (camera bootstrap) | Missed (camera bootstrap) | ms per frame GPU / CPU (engine) |
|---|---|---|---|---|---|---|---|
| YOLO11n | 78% (26%) | 87% | 52% | 80% | 67.4 (29–130) | 21% (10–34%) | 9.3 / 27.9 (ORT fp32) |
| YOLO11s | 81% (32%) | 93% | 57% | 100% | **28.6** (11–57) | 18% (9–32%) | 11.2 / 57.7 (ORT fp32) |
| YOLO11m | 82% (37%) | 90% | 55% | 97% | 38.9 (22–58) | 19% (9–32%) | 16.1 / 164.3 (ORT fp32) |
| YOLO11l | 83% (41%) | 86% | **64%** | 99% | 33.1 (14–65) | 18% (9–32%) | 19.8 / 199.0 (ORT fp32) |
| YOLOE-26L fine-tuned | 83% (42%) | 90% | 56% | 97% | 44.0 (21–78) | 18% (9–32%) | 15.5 / 201.5 (PyTorch fp16 / fp32) |
| RF-DETR M | 85% (42%) | 80% | 60% | 95% | 56.6 (13–114) | **17%** (7–31%) | 31.3 / — (PyTorch fp32) |
| D-FINE M | 76% (25%) | 87% | 61% | 18% | 1054.3 (794–1314) | 22% (12–35%) | 81.5 / — (PyTorch fp16) |
| DEIMv2-M | **87% (53%)** | 69% | 56% | 92% | 81.1 (32–143) | 19% (9–34%) | 35.5 / 302.2 (ORT fp32) |

Detectors spread their confidence differently (a DETR's 0.3 is not a YOLO's 0.3), so each was also run at thresholds
0.25–0.7 (`compare_detectors.py sweep`) and placed at its own best one for a false-alarm budget: the fewest missed
events within the budget, then the fewest false alarms. The threshold is chosen on building B and stored in the
report, so the closed test runs at the same one. Within 30 false alarms per hour:

| Candidate | Threshold | False alarms / h (camera CI) | Missed (camera CI) | Missed vs best, paired by camera (95% CI) | False alarms / h vs best, paired (95% CI) |
|---|---|---|---|---|---|
| DEIMv2-M | 0.6 | 29.7 (16–47) | 18% (8–32%) | best | — |
| RF-DETR M | 0.45 | 26.3 (10–50) | 18% (8–32%) | +0.3 pt (−1.6 to +2.3) | −3.4 (−17.7 to +10.3) |
| YOLO11s | 0.25 | 28.6 (11–57) | 18% (9–32%) | +0.8 pt (−1.7 to +2.9) | −1.1 (−13.7 to +14.3) |
| YOLO11n, YOLO11m, YOLO11l, YOLOE-26L, D-FINE | never within 30 | — | — | lowest: 41.1, 32.6, 33.1, 39.4, 181.7 | — |

No candidate reaches 15 false alarms per hour at any threshold (the lowest is RF-DETR's 23.4).

What the numbers say:
- On this building the event results do not separate DEIMv2, RF-DETR and YOLO11s: at their own thresholds they miss
  the same 18%, and the paired differences (both candidates resampled over the same cameras) include zero.
- The detectors differ more than the events do. DEIMv2 finds the most people (53% of small ones, against 25–42%) but
  puts more person boxes on nothing (69% right), which feeds "person next to a forklift" (111 false alarms at 0.25).
  The rest of the event errors are the tracker and the rules: with the dataset boxes (oracle) the same pipeline gives
  8 per hour, the best detector 23–30.
- For YOLO11s and YOLO11l a higher threshold gives *more* false alarms (28.6 → 44.6 and 33.1 → 50.3 at 0.7): dropped
  boxes break tracks and one situation fires again. Tracker smoothing, not the threshold, is the lever there.
- YOLO11m does not beat YOLO11s here: more small people found (37% against 32%), the same missed share, more false
  alarms (lowest 32.6 against 28.6), at 1.4× the GPU time and 2.8× the CPU time.
- D-FINE puts tens of thousands of forklift boxes on nothing (18% of its forklift boxes are right). fp16 and colour
  order were checked. It was trained with our own transformers recipe, not the official one; DEIMv2, which builds on
  D-FINE and was trained with the authors' recipe, does not show it. The D-FINE result is the recipe's, not the
  architecture's.
- Speed: batch 1, RTX 4060 Laptop and i7-13650HX, median of 294 frames, NMS included. The engine is given with each
  number: ONNX Runtime fp32 (the package runtime) for YOLO11 and DEIMv2; YOLOE (fp16 on the GPU, fp32 on the CPU),
  RF-DETR and D-FINE run in PyTorch (not exported yet), so their milliseconds are not comparable with the rest.
- DEIMv2's 29.7 false alarms per hour sit at the edge of the 30 budget, with the threshold chosen on the same
  building: the closed test decides.
- Licences (settled separately, owner's rule): Ultralytics models AGPL-3.0; RF-DETR N–L Apache-2.0; DEIMv2
  non-commercial (its weights and code), see `docs/THIRD_PARTY_LICENSES.md`.

Reports: `benchmarks/detectors/warehouse-val.json` (`compare_detectors.py table`, `sweep`, `speed`).
Training: `scripts/kaggle_job.py` (Kaggle, resumes across sessions), `scripts/modal_train.py` (Modal; also resumes a
run started elsewhere) and `scripts/modal_deimv2.py` (the DEIMv2 code runs only in the cloud container, the local
machine runs its ONNX). Boxes on a Modal GPU: `scripts/modal_bench.py`.

## After the comparison: where the errors are, and what did not help (2026-12-18)
Per-error causes (`bench_events.py causes`) of YOLO11s at 0.25 on building B: of 50 false alarms, 9 are the detector's,
9 the tracker's (new ids, duplicates) and 32 come from right boxes whose events differ from the reference in timing or
geometry; counted by situation, 18 are reminders a few seconds off a real event and 32 are invented situations (crowd
11, zone entry 8, dwell 7, near 6). Of 121 missed events, 89 are the detector's, 69 of them "person next to a forklift"
and 19 crowd; 97 situations are missed whole (near 58, crowd 24, entry 10). With the dataset boxes the same tracker and
rules give 14 false alarms and 27 misses (8 per hour). So the misses are mostly the detector: a "near" event needs both
the person and the forklift, and forklifts are found 57% of the time (medium-size ones 24%).

The event rules are not changed to win points: the reference events are the same rules run over the dataset's tracks,
so changing a rule changes the exam, not the quality. Only what comes before the rules is varied.

Tracker options, each candidate at its chosen threshold, paired over the same cameras against the current tracker
(false alarms per hour / missed):

| Option | Oracle boxes | YOLO11s | RF-DETR M | DEIMv2-M |
|---|---|---|---|---|
| current motion tracker | 8.0 / 4.1% | 28.6 / 18.4% | 26.3 / 18.0% | 29.7 / 17.7% |
| reported boxes smoothed (0.3 of the prediction) | 17.1 / 4.6% | 34.9 / 18.6% | 30.9 / 18.1% | 34.9 / 17.8% |
| smoothed (0.5) | 17.7 / 5.2% | 34.3 / 18.9% | 32.6 / 18.9% | 36.0 / 18.1% |
| boxes from 0.1 continue tracks (ByteTrack's second association) | — | 33.1 / 19.3% | 53.7 / 17.8% | 57.7 / 17.2% |
| both (0.3) | — | 39.4 / 19.5% | 60.6 / 17.8% | 64.0 / 16.9% |

Neither helps: a smoothed box overshoots at the zone edge and enters it again, and weak boxes (above all a DETR's)
are often phantoms that pull a track onto nothing. The options were removed from the code.

Tiles (the package's tiled detection: the full frame plus overlapping 640-pixel tiles at native resolution, merged),
YOLO11s on a Modal L4: people found 88% (small ones 57%) against 81% (32%), but person boxes right 81% against 93% and
forklift boxes right 54% against 99.6% (not broken down by cause; boxes cut at tile seams are a likely one), so 145.1
false alarms per hour (lowest over the thresholds 45.7) and 20% missed; 70–75 ms per frame on the L4 against 10.8 for
an untiled YOLO11s at 640 (the runs' logs: Modal speeds are not in the table). Not usable as it is.

The training set has 2139 forklift boxes against 31,438 people and 24,406 humanoid robots. The medium forklifts YOLO11s
misses on building B are mostly seen through racks; one is a stand-up reach truck found at 0.23.

Two retrainings of YOLO11s on Kaggle's two T4s (`scripts/train_yolo.py`, jobs `yolo11s_960` and `yolo11s_640_rfs` of
`scripts/kaggle_job.py`), run over building B on a Modal L4, at 0.25, paired over the cameras against YOLO11s at 640.
The settings are the 640 model's (COCO weights, batch 16, early stop 25, seed 0), but it was trained on one laptop GPU
with 1 data worker and these on two GPUs (DDP: 8 images per GPU for batch norm) with 4, so each difference below mixes
the change named with the change of hardware; no 640 control was trained on Kaggle.

| Model | Validation mAP50 / 50-95 | People found (small) | Forklifts found (medium) | False alarms per hour | Missed | Missed vs 640 | False alarms vs 640 |
|---|---|---|---|---|---|---|---|
| YOLO11s, 640 | 0.648 / 0.515 | 81% (32%) | 57% (24%) | 28.6 | 18% | — | — |
| YOLO11s, input 960 (best of 55 epochs: 30; 2.7 h) | 0.683 / 0.551 | 84% (40%) | 54% (18%) | 33.7 | 17% | -1.5 pt (-3.4 to +0.5) | +5.1 (-3.4 to +13.7) |
| YOLO11s, 640, rare classes repeated (best of 74: 49; 2.8 h) | 0.649 / 0.519 | 81% (33%) | 45% (14%) | 49.7 | 22% | +3.7 pt (+1.3 to +6.4) | +21.1 (+5.7 to +42.9) |

Repeat-factor sampling (LVIS, threshold 0.3) repeated forklift images 1.34 times and pallet truck images 1.41 times
(8848 images listed as 9657); 924 of the 1473 forklift images are NVIDIA's, the rest real photos (LOCO 348,
Construction-PPE 201). The model is clearly worse on building B; why (the repeats, the real photos weighing more,
the two-GPU training, or chance between runs) was not measured. The input of 960 is not separable from 640 and costs about 1.6 times the time per frame (the
detection loop on the L4: 17–18 ms per frame against 10.8 for a YOLO11s at 640). Neither replaces YOLO11s at 640.

## Limitations
- A detection cache records the device ("cuda"), not the GPU model or ONNX Runtime version: a half-made cache finished
  on another GPU would mix the two (they differ by float rounding, see the YOLO11l check above). Each cache here was
  made in one run on one GPU.
- `MotionTracker` has known weak spots (QA, pinned by tests):
  - A person turning back at about half a box width per sample gets a new id (the IoU tracker keeps it).
  - A track seen once may take a similar object next to it if its own detection drops on the next sample.
- `band` is in normalised units, so on 16:9 video the same value is wider in pixels across than up and down.
- One sampling rate (5/s) for the model runs. The detection cache holds only those frames. A cache folder is tied to the model that made it (SHA-256 of the ONNX, classes, input size, thresholds, sampling step): `detect` refuses a folder made by another model or settings, `evaluate` refuses boxes cached at another step or class list and records the cache key in the report (null for folders made before 2026-12-13).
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
python scripts/bench_events.py causes --set warehouse --dets data/bench/dets/warehouse --package --out data/bench/reports/warehouse-causes.json
python scripts/bench_events.py detect --set meva --model data/bench/models/yolo11n-coco.onnx --out data/bench/dets/meva-yolo11n-coco   # --device cuda: the GPU
python scripts/bench_meva.py sample --dets data/bench/dets/meva-yolo11n-coco   # counts + review pictures
python scripts/bench_meva.py report --dets data/bench/dets/meva-yolo11n-coco   # with benchmarks/meva_review.json
python scripts/build_warehouse_data.py calibrate && python scripts/build_warehouse_data.py build   # warehouse_v2
python scripts/bench_events.py train --data data/bench/warehouse_v2 --run data/bench/runs/warehouse_v2
python scripts/bench_events.py detect --set warehouse-val --model data/bench/runs/warehouse_v2/train/weights/best.onnx --out data/bench/dets/warehouse-val-v2-cuda --device cuda
python scripts/bench_events.py boxes --set warehouse-val --dets data/bench/dets/warehouse-val-v2-cuda --out benchmarks/boxes/warehouse-val-v2.json
```
Times on the laptop: training 50–90 min per model on an RTX 4060 Laptop GPU. Detection is 28–38 ms per frame on the
CPU (one process; several processes in parallel were ten times slower per frame). `detect --device cuda` runs the
model on the GPU (needs `onnxruntime-gpu`, see `backend/requirements-ml.txt`): on MEVA's 1080p video 13–15 ms per
frame against about 170 ms on the CPU (two processes), and the same 70 events (motion) and 62 (IoU) on all 48 clips;
0.36% of the boxes differ, almost all below a confidence of 0.30. A cache folder belongs to one device. Evaluation takes about a minute
per set.
