

import os
import random
import shutil
import zipfile
from pathlib import Path
from typing import Tuple, List, Optional

import numpy as np
from PIL import Image, ImageEnhance
from sklearn.model_selection import train_test_split

import torch
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import datasets, transforms


# ─── Constants ────────────────────────────────────────────────────────────────
IMG_EXTS = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp'}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]




def get_transforms(img_size: int = 112, augment: bool = True) -> transforms.Compose:
    """
    Returns torchvision transform pipeline.

    Training (augment=True):
        Heavy augmentation designed for small histopathology datasets.
        - Spatial: random crop, flips, rotation, affine, perspective
        - Colour:  brightness/contrast/saturation jitter (mimics staining variation)
        - Erasing: randomly masks small patches (regularisation)

    Validation (augment=False):
        Deterministic resize + normalise only.
    """
    if augment:
        return transforms.Compose([
            transforms.Resize((img_size + 16, img_size + 16)),
            transforms.RandomCrop(img_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(30),
            transforms.ColorJitter(
                brightness=0.25, contrast=0.25,
                saturation=0.2,  hue=0.05,
            ),
            transforms.RandomAffine(
                degrees=0,
                translate=(0.08, 0.08),
                scale=(0.92, 1.08),
                shear=8,
            ),
            transforms.RandomPerspective(distortion_scale=0.15, p=0.3),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            transforms.RandomErasing(p=0.15, scale=(0.02, 0.08)),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])


# ─── Offline Augmentation ─────────────────────────────────────────────────────

def augment_single_image(img: Image.Image) -> List[Image.Image]:
    """
    Generate a set of augmented variants for a single PIL image.
    Intended for offline expansion of a very small CE dataset.

    Returns ~20 variants per image.
    """
    variants: List[Image.Image] = []
    w, h = img.size

    for angle in [0, 90, 180, 270]:
        rot = img.rotate(angle)
        # Base + flips
        for flip_fn in [
            lambda x: x,
            lambda x: x.transpose(Image.FLIP_LEFT_RIGHT),
            lambda x: x.transpose(Image.FLIP_TOP_BOTTOM),
        ]:
            v = flip_fn(rot)
            variants.append(v)
            # Colour jitter variant
            br  = ImageEnhance.Brightness(v).enhance(random.uniform(0.75, 1.30))
            ct  = ImageEnhance.Contrast(br).enhance(random.uniform(0.80, 1.20))
            sat = ImageEnhance.Color(ct).enhance(random.uniform(0.85, 1.15))
            variants.append(sat)
        # Random crop variant
        margin = min(w, h) // 6
        l = random.randint(0, margin); t = random.randint(0, margin)
        r = w - random.randint(0, margin); b = h - random.randint(0, margin)
        variants.append(rot.crop((l, t, r, b)).resize((w, h), Image.LANCZOS))

    return variants


def expand_ce_images(
    src_dir: Path,
    dst_dir: Path,
    target_size: Tuple[int, int] = (224, 224),
    seed: int = 42,
) -> int:
    """
    Copy CE images to dst_dir and generate offline augmentation variants.
    Tall images (likely two-panel composites) are split into top/bottom halves.

    Returns:
        Total number of CE images in dst_dir after augmentation.
    """
    random.seed(seed)
    dst_dir.mkdir(parents=True, exist_ok=True)
    count = 0

    for src in sorted(src_dir.glob('*')):
        if src.suffix.lower() not in IMG_EXTS:
            continue
        try:
            img = Image.open(src).convert('RGB')
            w, h = img.size

            # Split tall composite images
            base_images = []
            if h > w * 1.3:
                base_images.append(img.crop((0, 0, w, h // 2)))
                base_images.append(img.crop((0, h // 2, w, h)))
            else:
                base_images.append(img)

            for i, base in enumerate(base_images):
                resized = base.resize(target_size, Image.LANCZOS)
                resized.save(dst_dir / f'{src.stem}_base{i}.jpg', quality=95)
                count += 1
                for j, aug in enumerate(augment_single_image(resized)):
                    aug.resize(target_size, Image.LANCZOS).save(
                        dst_dir / f'{src.stem}_base{i}_aug{j:03d}.jpg', quality=92
                    )
                    count += 1
        except Exception as e:
            print(f'  Skipping {src.name}: {e}')

    return count


def collect_non_ce(
    et_dir: Path,
    dst_dir: Path,
    n_target: int,
    target_size: Tuple[int, int] = (224, 224),
    seed: int = 42,
) -> int:
    """
    Collect non-CE images from the ET dataset subfolders (EA, EH, EP, NE)
    with stratified undersampling to match n_target.

    EH and NE may have sub-subfolders (Complex/Simple, Follicular/Luteal/Menstrual).
    """
    random.seed(seed)
    dst_dir.mkdir(parents=True, exist_ok=True)

    # Discover all leaf folders
    def find_images(folder: Path) -> List[Path]:
        return [p for p in folder.rglob('*') if p.suffix.lower() in IMG_EXTS]

    subclass_pools = {}
    for sub in ['EA', 'EH', 'EP', 'NE']:
        folder = et_dir / sub
        if folder.exists():
            imgs = find_images(folder)
            if imgs:
                subclass_pools[sub] = imgs

    per_class = max(n_target // len(subclass_pools), 10)
    total = 0

    for sub, pool in subclass_pools.items():
        selected = random.sample(pool, min(per_class, len(pool)))
        for i, src in enumerate(selected):
            try:
                img = Image.open(src).convert('RGB').resize(target_size, Image.LANCZOS)
                img.save(dst_dir / f'{sub}_{i:04d}.jpg', quality=92)
                total += 1
            except Exception:
                pass

    return total


def prepare_dataset(
    ce_src: Path,
    et_zip: Path,
    out_dir: Path,
    target_size: Tuple[int, int] = (224, 224),
    seed: int = 42,
) -> dict:
    """
    Full pipeline: extract ET zip, augment CE images, balance classes.

    Args:
        ce_src:      Folder containing CE images.
        et_zip:      Path to the ET dataset zip file.
        out_dir:     Output directory; will create out_dir/CE/ and out_dir/non_CE/.
        target_size: (W, H) to resize all images to.
        seed:        Random seed.

    Returns:
        dict with keys 'ce_count', 'nce_count', 'ratio'.
    """
    import tempfile

    ce_dst  = out_dir / 'CE'
    nce_dst = out_dir / 'non_CE'

    print("─" * 50)
    print("CE Diagnostic — Dataset Preparation")
    print("─" * 50)

    # 1. Augment CE
    print(f"\n[1] Augmenting CE images from: {ce_src}")
    ce_count = expand_ce_images(ce_src, ce_dst, target_size=target_size, seed=seed)
    print(f"    → {ce_count} CE images created")

    # 2. Extract ET dataset
    print(f"\n[2] Extracting ET dataset: {et_zip}")
    tmpdir = Path(tempfile.mkdtemp())
    with zipfile.ZipFile(et_zip, 'r') as zf:
        zf.extractall(tmpdir)

    # Locate root folder (may be nested)
    et_root = tmpdir
    for p in tmpdir.rglob('EA'):
        et_root = p.parent
        break

    print(f"    ET root: {et_root}")
    print(f"\n[3] Collecting non-CE images (target: {ce_count})")
    nce_count = collect_non_ce(et_root, nce_dst, n_target=ce_count,
                               target_size=target_size, seed=seed)
    shutil.rmtree(tmpdir, ignore_errors=True)
    print(f"    → {nce_count} non-CE images selected")

    ratio = nce_count / max(ce_count, 1)
    print(f"\n{'─'*50}")
    print(f"  CE     : {ce_count:>5}  →  {ce_dst}")
    print(f"  non_CE : {nce_count:>5}  →  {nce_dst}")
    print(f"  Ratio  : 1 : {ratio:.2f}")
    print(f"{'─'*50}\n")

    return {'ce_count': ce_count, 'nce_count': nce_count, 'ratio': ratio}


# ─── DataLoaders ──────────────────────────────────────────────────────────────

def get_dataloaders(
    data_dir: Path,
    img_size: int = 112,
    batch_size: int = 16,
    val_split: float = 0.2,
    num_workers: int = 4,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, int, dict]:
    """
    Build train and validation DataLoaders with:
        - Stratified 80/20 split
        - WeightedRandomSampler for class balance in training
        - Heavy augmentation for training, clean resize for validation

    Returns:
        train_loader, val_loader, ce_class_idx, class_info_dict
    """
    # Full dataset (training transforms — will be overridden for val)
    full_ds = datasets.ImageFolder(data_dir, transform=get_transforms(img_size, augment=True))
    val_ds  = datasets.ImageFolder(data_dir, transform=get_transforms(img_size, augment=False))

    targets = np.array([s[1] for s in full_ds.samples])
    indices = np.arange(len(targets))

    train_idx, val_idx = train_test_split(
        indices, test_size=val_split, stratify=targets, random_state=seed
    )

    train_subset = Subset(full_ds, train_idx)
    val_subset   = Subset(val_ds,  val_idx)

    # Weighted sampler for class imbalance
    sub_targets  = targets[train_idx]
    class_counts = np.bincount(sub_targets)
    sample_weights = 1.0 / class_counts[sub_targets]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    ce_idx   = full_ds.class_to_idx['CE']
    nce_idx  = full_ds.class_to_idx['non_CE']
    pos_weight = class_counts[nce_idx] / max(class_counts[ce_idx], 1)

    class_info = {
        'class_to_idx'  : full_ds.class_to_idx,
        'class_counts'  : {k: int(class_counts[v]) for k, v in full_ds.class_to_idx.items()},
        'ce_idx'        : ce_idx,
        'pos_weight'    : float(pos_weight),
        'train_size'    : len(train_idx),
        'val_size'      : len(val_idx),
    }

    print(f"Dataset loaded from: {data_dir}")
    print(f"  Classes     : {full_ds.class_to_idx}")
    print(f"  Train / Val : {len(train_idx)} / {len(val_idx)}")
    print(f"  Counts      : {class_info['class_counts']}")
    print(f"  pos_weight  : {pos_weight:.3f}")

    return train_loader, val_loader, ce_idx, class_info


if __name__ == '__main__':
    # Quick smoke test
    import tempfile, os

    tmp = Path(tempfile.mkdtemp())
    for cls in ['CE', 'non_CE']:
        (tmp / cls).mkdir()
        for i in range(5):
            img = Image.new('RGB', (224, 224), color=(i * 40, 100, 150))
            img.save(tmp / cls / f'test_{i}.jpg')

    train_loader, val_loader, ce_idx, info = get_dataloaders(tmp, num_workers=0)
    print('\nSample batch shapes:')
    for imgs, labels in train_loader:
        print(f'  images: {imgs.shape}  labels: {labels.shape}')
        break
    shutil.rmtree(tmp)
