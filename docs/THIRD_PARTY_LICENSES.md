# Third-party licences

Updated with every new dependency. Decision (see [ROADMAP.md](ROADMAP.md)): while Cognitix is an open repository and
is not sold, we use the strongest tools, including AGPL ones. **Before the first sale, closed SaaS or delivery to a
client, go through the "Action before sale" column.**

| Component | Used for | Licence | Action before sale |
|---|---|---|---|
| `ultralytics` 8.4 (YOLO11 code) | training, ONNX export, the ML engineer's scripts | AGPL-3.0; per ultralytics.com/license it also covers models trained with it | buy Ultralytics Enterprise **or** replace with an Apache-2.0 detector (RF-DETR N–L, D-FINE, RT-DETR) |
| YOLO11n / YOLO11s weights (`yolo11n.pt`, `yolo11s.pt`; Ultralytics downloads them on first use, the second only when a training plan picks it) | base weights for fine-tuning | AGPL-3.0 | same as above |
| YOLOE-26L weights (`yoloe-26l-seg.pt`) | free local pre-labeling | AGPL-3.0 (Ultralytics) | same as ultralytics |
| SAM 2.1 tiny weights (`sam2.1_t.pt`, default) / MobileSAM (`mobile_sam.pt`, option) | masks from boxes (`masks.py`), run through `ultralytics` | SAM 2 / 2.1: code and checkpoints Apache-2.0 (facebookresearch/sam2 README); MobileSAM: repository Apache-2.0, no separate weights licence stated (ChaoningZhang/MobileSAM). Files fetched from the ultralytics assets release on first use | Apache-2.0 permits commercial use with the notice kept; the `ultralytics` wrapper that runs them is AGPL (row above): replace with the sam2 / MobileSAM reference code if ultralytics goes |
| MobileCLIP2-B text encoder (`mobileclip2_b.ts`) | turns detector words into embeddings | Apple sample-code licence (apple/ml-mobileclip) — check terms | read the licence before sale; replaceable by a CLIP encoder |
| `clip` (ultralytics/CLIP fork), `ftfy`, `regex` | text tokenizer for YOLOE | MIT / Apache-2.0 / Apache-2.0 | none |
| `torch`, `torchvision` | training backend | BSD-3-Clause (code); torchvision weights may carry dataset terms; the CUDA builds bundle NVIDIA CUDA libraries under NVIDIA's licence | check the terms of each pretrained weight file used; the Docker image and edge package ship no CUDA (CPU wheels / onnxruntime), the CUDA build is a local install only |
| ResNet18 ImageNet weights (`torchvision` `ResNet18_Weights.IMAGENET1K_V1`, downloaded from download.pytorch.org on first classification or segmentation training) | base weights for frame classification and the encoder of the segmentation U-Net (`ml/segment.py`, our own code) | torchvision code is BSD-3-Clause; torchvision states that pretrained weights may carry the training dataset's terms, and ImageNet's terms of access are for non-commercial research | before sale: get legal advice on fine-tuned ImageNet weights **or** start from weights with commercial terms (or from scratch) |
| MobileNetV3 small and ResNet34 ImageNet weights (`torchvision` `MobileNet_V3_Small_Weights.IMAGENET1K_V1`, `ResNet34_Weights.IMAGENET1K_V1`, downloaded from download.pytorch.org only when an approved training plan picks them) | classifier option; deeper encoder option of the segmentation U-Net | same terms as the ResNet18 weights above | same as above |
| `rfdetr` 1.13.2 and RF-DETR Medium weights | detector comparison (stage V), separate venv | Apache-2.0 (sizes N–L; XL/2XL are under the PML 1.0 licence and are not used) | keep the notice |
| `transformers` 5.27 + D-FINE Medium weights (`ustc-community/dfine-medium-obj2coco`) | detector comparison (stage V), separate venv | transformers Apache-2.0; D-FINE code Apache-2.0; the weights were pretrained on Objects365, whose terms may carry over | check the Objects365 terms before shipping a D-FINE model |
| DEIMv2 (github.com/Intellindust-AI-Lab/DEIMv2, commit `bb23760`) and DEIMv2-M COCO weights (Hugging Face `Intellindust/DEIMv2_DINOv3_M_COCO`) | detector comparison (stage V); the code runs only in a Modal cloud container, locally only its exported ONNX | DEIMv2 licence: non-commercial; commercial licence on request from the authors | do not ship without a commercial licence from the authors |
| `modal` client, `kaggle` CLI | running training in the cloud (Modal, Kaggle) | Apache-2.0 | none (not shipped) |
| `onnx` | model export | Apache-2.0 | none |
| `onnxruntime` | edge runtime (shipped in the package) | MIT | keep the notice in the package |
| `opencv-python-headless` | video, tracking | Apache-2.0 (OpenCV), MIT (wheel packaging) | none |
| `numpy` | arrays | BSD-3-Clause | none |
| `anthropic` | Claude API client | MIT | none (API use is under Anthropic's commercial terms) |
| `fastapi`, `pydantic`, `python-dotenv`, `python-multipart`, `uvicorn` | server | MIT / MIT / BSD-3 / Apache-2.0 / BSD-3 | none |
| ffmpeg (external binary, not bundled) | browser previews of clips | LGPL-2.1+ or GPL, depends on the build | if we ever bundle it: ship an LGPL build and its notice |
| React, Vite | web UI | MIT | none |
| `lucide-react` | icons | ISC | none |
| Manrope, JetBrains Mono (`@fontsource`) | fonts | SIL OFL-1.1 | none |

Planned (roadmap stages 1–2), add a row when the dependency lands: SAM 3 (weights under Meta's SAM License),
Grounding DINO / OWLv2 (Apache-2.0), `timm` (Apache-2.0 code, per-model weight terms).
`segmentation_models_pytorch` (MIT) was considered for the U-Net and not taken: it pulls in `timm` and
`huggingface_hub` and downloads its encoder weights from the Hugging Face Hub, while our U-Net (a decoder of ~45 lines) reuses
the torchvision ResNet weights already in use.

## Datasets used for examples and measurements

Downloaded by hand into `data/external/` (gitignored); nothing of them is committed or shipped in a package.
Listed from the segmentation example on; the datasets of earlier measurements are named in the README.

| Dataset | Used for | Licence | Attribution |
|---|---|---|---|
| "Spill det" v2 by Rahul, Roboflow Universe, https://universe.roboflow.com/rahul-mlibg/spill-det-ygyq1 (1667 images, COCO Segmentation export) | the "spill on the floor" segmentation example | CC BY 4.0 | credit the author and link the dataset when its images, the model trained on it or results from it are shown or shared |
| UA-DETRAC (L. Wen, D. Du et al., https://sites.google.com/view/daweidu/projects/ua-detrac; 100 fixed traffic-camera sequences from 24 locations, 960x540, 25 fps, every frame boxed with track ids and ignored regions; train and test sequences come from different locations) | event benchmark on cameras the model never saw: vehicles entering a zone, counting | **no licence stated** on the official page, only a request to cite the paper (arXiv:1511.04136) | **internal evaluation only**: never used to train a model we ship and never redistributed; cite the paper in any published result |
| NVIDIA PhysicalAI-SmartSpaces, MTMC_Tracking_2026 (https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces; synthetic warehouses rendered with Omniverse, 1080p, 30 fps, every frame boxed per camera with track ids; we use scenes 000, 002, 004, 006, 008–020, 022 without depth maps (003 and 005 are downloaded but excluded as re-renders); split by building in `benchmarks/splits.json`) | event benchmark and detector training for forklifts, pallet trucks and people — **synthetic**, reported separately from real footage | CC BY 4.0 | credit NVIDIA and link the dataset |
| MEVA — Multiview Extended Video with Activities (Kitware Inc. and IARPA, https://mevadata.org; 8 fixed cameras at 4 sites, 2018-03-11 16:15–16:45, 48 five-minute clips with KPF annotations from meva-data-repo) | independent false-alarm measurement on real cameras; **never trained on** | CC BY 4.0 (mevadata.org: "All MEVA data is available for use under a CC BY-4.0 license") | attribution: "MEVA dataset by Kitware Inc. and the Intelligence Advanced Research Projects Activity (IARPA), licensed under CC BY 4.0"; cite Corona et al., MEVA, WACV 2021. The actors signed consent forms (paper); the licence gives no rights to their likeness beyond the data use |
| MOT17 (A. Milan, L. Leal-Taixé et al., https://motchallenge.net/data/MOT17/) | was downloaded for an event benchmark for people; **not used and deleted 2026-12-13** (only 72 s of fixed-camera video) | CC BY-NC-SA 3.0 | nothing of it is in Cognitix |
