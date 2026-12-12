# Datasets

Rules: official sources only (authors' page, Zenodo, Mendeley Data, official GitHub releases); licence checked and
recorded before download; files live in `data/external/<name>/` (git-ignored), each in its own folder; downloaded
files are data only — no scripts from them are run. NC / no-licence sets are for internal evaluation only and never
appear in public demos or the README results.

## In use
| Dataset | Licence | Where | Used for |
|---|---|---|---|
| Safe and Unsafe Behaviours (O. Onal, E. Dandil), 10 forklift clips | CC BY 4.0 | `scripts/fetch_demo_data.ps1` | real-clip project, results in README |
| Ultralytics Construction-PPE (1000 images, 12 classes; part of the images are generated, per its README) | CC BY 4.0 (LICENSE.txt in the archive checked) | `data/external/construction-ppe/`, official GitHub release asset, 648 MB | evaluation of the free detector on person / helmet / vest / forklift; real run of photo import → GPU training → package (mAP50 0.77 on its val split); far-camera 4K frames glued from its photos for the tiling measurement (`scripts/eval_tiling.py`) |

## Event benchmark (downloaded 2026-12-11/12, in `data/external/benchmark/`, not in git)
Used by `scripts/bench_events.py` (see `docs/BENCHMARK_EVENTS.md`); licences in `docs/THIRD_PARTY_LICENSES.md`.
| Dataset | Files | Size | Used for |
|---|---|---|---|
| UA-DETRAC | `DETRAC-{Train,Test}-Annotations-XML.zip` (official site), `DETRAC-Images.zip` (official Google Drive link, downloaded by the user: the link's quota blocked automated downloads; unpacked to `detrac/images/DETRAC-Images`, the zip deleted 2026-12-13) | 25 MB + 9.5 GB unpacked | real road cameras, internal evaluation only; the benchmark models trained on it are not shipped |
| NVIDIA PhysicalAI-SmartSpaces MTMC_Tracking_2026 | scenes 000, 002–006, 008–020, 022: videos, `ground_truth.json`, calibration, map (000, 006, 017–020 since 2026-12-11, the rest since 2026-12-13), **without depth maps** (2.4 TB). Not downloaded: 001, 007, 021 (re-renders of the test scenes 000, 006, 020) and the test split 023–027 (no ground truth) | 37.9 GB | synthetic warehouse; split by building below |
| MOT17 | `MOT17.zip`, `MOT17Labels.zip` | 5.86 GB | deleted 2026-12-13: only 72 s of static-camera video, non-commercial licence |
| MEVA (Kitware / IARPA) | 48 clips `drops-123-r13/2018-03-11/16/*.r13.avi` (8 fixed cameras: hospital G301/G436, school G328/G638/G421, bus G505/G340, admin G329; 16:15–16:45) from the public S3 bucket `mevadata-public-01`, and their `geom/activities/types.yml` (KPF) from meva-data-repo `annotation/DIVA-phase-2/MEVA/kitware` | 6.71 GB | real cameras, closed test only. Boxes exist only for actors of 37 annotated activities while the activity lasts: false alarms per hour with manual review, misses only for door passages and long stays (`docs/research/meva_subset.md`) |

**Split by place** (`benchmarks/splits.json`, checked by `scripts/dataset_manifest.py`, saved to `benchmarks/manifest.json`). Warehouse scenes of one building share the map frame in `calibration.json` (confirmed by QA: identical `map.png`, shared camera poses). Scenes 002–005 turned out to be the building of the test scenes 000, 006 and 020, so building A is the closed test: 000, 002, 004, 006, 020 — 25 min a camera, 60 people, 9 forklifts, 10 pallet trucks (distinct object ids per building; the same objects recur across its scenes). 003 and 005 are re-renders of 002 and 004 (same 3D tracks, other lighting) and are excluded. Validation is building B (010, 011: 43 people, 6 forklifts); training is 008–009, 012–016, 017–019 and 022 (101 people, 7 forklifts, 2 pallet trucks), so forklifts and pallet trucks for training come mostly from LOCO. The dataset page's "901 people" counts all scenes and re-renders; the downloaded scenes hold 204 distinct people. Distinct objects per place are in `benchmarks/manifest.json` (`places`). MEVA videos: 1920×1072 or 1920×1080, 30 FPS, 4.0 h in all. `bench_events.py` trains only on training buildings and tests only on the test building; re-renders are refused. Its YOLO validation cameras (018/019 Camera_0002) are still from a training building, not from building B: stage Г moves them. Humanoid robots (AgilityDigit, FourierGR1T2) and mobile robots are separate classes in the ground truth: the class taxonomy (stage Г) must keep them from being learned as people.

## Shortlist (checked 2026-12-06, not downloaded yet)
| Purpose (roadmap) | Dataset | Official page | Licence | Login | Notes |
|---|---|---|---|---|---|
| PPE, larger | SHEL5K | data.mendeley.com/datasets/9rcv8mm682/4 | CC BY 4.0 | no | 5000 images, annotation format to check |
| Forklift, other domain | LOCO (TUM) | github.com/tum-fml/loco | CC0-1.0 | no | 5593 warehouse images, COCO; no person class |
| Segmentation, U-Net (stage 2) | Özgenel Concrete Crack Segmentation | data.mendeley.com/datasets/jwsn7tfbrp/1 | CC BY 4.0 | no | 458 high-res images with binary masks |
| Classification, ResNet (stage 2) | Özgenel Concrete Crack Images for Classification | data.mendeley.com/datasets/5y9wdsg2zt/2 | CC BY 4.0 | no | 40 000 images, crack / no crack |
| Classification, harder | SDNET2018 | digitalcommons.usu.edu/all_datasets/48 | CC BY 4.0 | no | 56 000 images, 504 MB |
| Zone / dwell rules (stage 3) | PKLot (UFPR) | web.inf.ufpr.br/vri/databases/parking-lot-database | CC BY 4.0 | no | 4.6 GB; take a subset |

Internal evaluation only (NC or no licence): MOT16 (CC BY-NC-SA 3.0), SH17 (CC BY-NC-SA 4.0), KolektorSDD2
(CC BY-NC-SA 4.0), DeepCrack / CrackForest (non-commercial research), WILDTRACK (no licence stated), Magnetic Tile
Defect (no licence).
