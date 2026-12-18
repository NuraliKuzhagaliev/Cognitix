"""Fine-tune DEIMv2 (official code, github.com/Intellindust-AI-Lab/DEIMv2) on the warehouse set: shared helpers.

DEIMv2 trains from a YAML config and reads COCO-format annotations. These helpers
- write a config that includes the official COCO config of the chosen size and overrides only the dataset (5 classes,
  no COCO id remapping, our folders) and the epoch schedule: the repository's own fine-tuning recipe (README 3.4:
  20 epochs with augmentation + 12 without, the augmentation policy and matcher switch moved with them);
- turn the official COCO weights published on Hugging Face (model.safetensors) into the {"model": state_dict} file
  that train.py -t loads; the 80-class heads do not match our 5 classes and are left freshly initialised by DEIMv2's
  own loader.
"""

from __future__ import annotations

from pathlib import Path

NAMES = ["person", "forklift", "pallet_truck", "humanoid_robot", "mobile_robot"]
HF_WEIGHTS = {"m": "Intellindust/DEIMv2_DINOv3_M_COCO", "s": "Intellindust/DEIMv2_DINOv3_S_COCO",
              "l": "Intellindust/DEIMv2_DINOv3_L_COCO"}

# README 3.4 fine-tuning schedule: train 20 epochs, then 12 without strong augmentation (EMA restart)
SCHEDULE = {"epoches": 32, "flat_epoch": 14, "no_aug_epoch": 12, "policy": [4, 14, 20], "mixup": [4, 14],
            "stop": 20, "copyblend": [4, 20], "matcher_change": 18}


def write_config(src: Path, size: str, images: Path, coco: Path, out: Path, batch: int = 32, workers: int = 8) -> Path:
    """The fine-tuning config, written next to the official ones so their relative includes resolve."""
    s = SCHEDULE
    text = f"""__include__: ['./deimv2_dinov3_{size}_coco.yml']

output_dir: {out.as_posix()}
num_classes: {len(NAMES)}
remap_mscoco_category: False

epoches: {s['epoches']}
flat_epoch: {s['flat_epoch']}
no_aug_epoch: {s['no_aug_epoch']}

train_dataloader:
  total_batch_size: {batch}
  num_workers: {workers}
  dataset:
    img_folder: {(images / 'train').as_posix()}
    ann_file: {(coco / 'instances_train.json').as_posix()}
    transforms:
      policy:
        epoch: {s['policy']}
  collate_fn:
    mixup_epochs: {s['mixup']}
    stop_epoch: {s['stop']}
    copyblend_epochs: {s['copyblend']}

val_dataloader:
  num_workers: {workers}
  dataset:
    img_folder: {(images / 'val').as_posix()}
    ann_file: {(coco / 'instances_val.json').as_posix()}

DEIMCriterion:
  matcher:
    matcher_change_epoch: {s['matcher_change']}
"""
    path = src / "configs" / "deimv2" / f"cognitix_deimv2_{size}.yml"
    path.write_text(text)
    return path


def tuning_checkpoint(safetensors: Path, out: Path) -> Path:
    """{"model": state_dict} from the Hugging Face weights; the keys (backbone./encoder./decoder.) are the DEIM
    model's own, as the repository's hf_models example builds the same three modules."""
    import torch
    from safetensors.torch import load_file

    torch.save({"model": load_file(str(safetensors))}, out)
    return out
