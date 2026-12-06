# Datasets

Rules: official sources only (authors' page, Zenodo, Mendeley Data, official GitHub releases); licence checked and
recorded before download; files live in `data/external/<name>/` (git-ignored), each in its own folder; downloaded
files are data only — no scripts from them are run. NC / no-licence sets are for internal evaluation only and never
appear in public demos or the README results.

## In use
| Dataset | Licence | Where | Used for |
|---|---|---|---|
| Safe and Unsafe Behaviours (O. Onal, E. Dandil), 10 forklift clips | CC BY 4.0 | `scripts/fetch_demo_data.ps1` | real-clip project, results in README |

## Shortlist (checked 2026-12-06, not downloaded yet)
| Purpose (roadmap) | Dataset | Official page | Licence | Login | Notes |
|---|---|---|---|---|---|
| PPE, other domain (stage 1) | Ultralytics Construction-PPE | docs.ultralytics.com/datasets/detect/construction-ppe | CC BY 4.0 (re-check LICENSE in the zip) | no | 1000 images, YOLO, helmet / vest / person / forklift |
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
