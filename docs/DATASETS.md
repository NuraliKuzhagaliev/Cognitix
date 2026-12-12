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
| UA-DETRAC | `DETRAC-{Train,Test}-Annotations-XML.zip` (official site), `DETRAC-Images.zip` (official Google Drive link, downloaded by the user: the link's quota blocked automated downloads) | 25 MB + 9.85 GB | real road cameras, internal evaluation only; the benchmark models trained on it are not shipped |
| NVIDIA PhysicalAI-SmartSpaces MTMC_Tracking_2026 | scenes Warehouse_000 (4 cameras), 006, 017, 018, 019, 020: videos, `ground_truth.json`, calibration, map | 8.21 GB | synthetic warehouse; train on 017/018/019, test on the 000/006/020 building |
| MOT17 | `MOT17.zip`, `MOT17Labels.zip` | 5.86 GB | not used yet: only 72 s of static-camera video |

## Shortlist (checked 2026-12-06, not downloaded yet)
| Purpose (roadmap) | Dataset | Official page | Licence | Login | Notes |
|---|---|---|---|---|---|
| PPE, larger | SHEL5K | data.mendeley.com/datasets/9rcv8mm682/4 | CC BY 4.0 | no | 5000 images, annotation format to check |
| Person on fixed cameras (stage 1) | MEVA (Kitware / IARPA) | mevadata.org, public S3 `mevadata-public-01` | CC BY 4.0 | no | take 2–3 clips only; annotation format (KPF/YAML) to check |
| Forklift, other domain | LOCO (TUM) | github.com/tum-fml/loco | CC0-1.0 | no | 5593 warehouse images, COCO; no person class |
| Segmentation, U-Net (stage 2) | Özgenel Concrete Crack Segmentation | data.mendeley.com/datasets/jwsn7tfbrp/1 | CC BY 4.0 | no | 458 high-res images with binary masks |
| Classification, ResNet (stage 2) | Özgenel Concrete Crack Images for Classification | data.mendeley.com/datasets/5y9wdsg2zt/2 | CC BY 4.0 | no | 40 000 images, crack / no crack |
| Classification, harder | SDNET2018 | digitalcommons.usu.edu/all_datasets/48 | CC BY 4.0 | no | 56 000 images, 504 MB |
| Zone / dwell rules (stage 3) | PKLot (UFPR) | web.inf.ufpr.br/vri/databases/parking-lot-database | CC BY 4.0 | no | 4.6 GB; take a subset |

Internal evaluation only (NC or no licence): MOT16 (CC BY-NC-SA 3.0), SH17 (CC BY-NC-SA 4.0), KolektorSDD2
(CC BY-NC-SA 4.0), DeepCrack / CrackForest (non-commercial research), WILDTRACK (no licence stated), Magnetic Tile
Defect (no licence).
