#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os, time, argparse, csv, json
import numpy as np
import cv2, h5py, openslide, torch
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely.affinity import scale as shp_scale
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


# =========================
# Path normalization: handle Windows paths and messy CSV formatting
# =========================
def normalize_path(p: str) -> str:
    if p is None:
        return ""
    p = str(p).strip().strip('"').strip("'")
    if not p:
        return ""

    # Common case in CSV files: \\mnt\\... style paths
    p = p.replace("\\\\", "/")
    p = p.replace("\\", "/")

    while "//" in p:
        p = p.replace("//", "/")

    if p.startswith("mnt/"):
        p = "/" + p

    return os.path.normpath(p)


# =========================
# Safe segmentation level selection
# =========================
def pick_safe_seg_level(wsi, max_pixels=16_000_000, base_downsample=64):
    target = wsi.get_best_level_for_downsample(base_downsample)
    W, H = wsi.level_dimensions[target]
    if W * H <= max_pixels:
        return target
    for lv in sorted(range(wsi.level_count),
                     key=lambda l: wsi.level_dimensions[l][0] * wsi.level_dimensions[l][1]):
        w, h = wsi.level_dimensions[lv]
        if w * h <= max_pixels:
            return lv
    return wsi.level_count - 1


# =========================
# Tissue segmentation utilities
# =========================
def segment_tissue(img_rgb):
    if img_rgb.ndim == 3 and img_rgb.shape[-1] == 4:
        img_rgb = img_rgb[:, :, :3]
    img_hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    img_med = cv2.medianBlur(img_hsv[:, :, 1], 7)
    _, img_bin = cv2.threshold(img_med, 0, 255, cv2.THRESH_OTSU + cv2.THRESH_BINARY)
    img_bin = cv2.morphologyEx(img_bin, cv2.MORPH_CLOSE, np.ones((4, 4), np.uint8))
    cnts, hierarchy = cv2.findContours(img_bin, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None or len(cnts) == 0:
        return [], None
    return cnts, hierarchy


def detect_foreground(contours, hierarchy):
    if hierarchy is None or len(contours) == 0:
        return [], []
    h = np.squeeze(hierarchy, axis=0)[:, 2:]
    parents = np.flatnonzero(h[:, 1] == -1)
    fg = [contours[i] for i in parents]
    holes_group = []
    for p in parents:
        hole_ids = np.flatnonzero(h[:, 1] == p)
        holes_group.append([contours[idx] for idx in hole_ids])
    return fg, holes_group


def construct_polygon(foreground_contours, hole_contours, min_area):
    polys = []
    for fg, holes in zip(foreground_contours, hole_contours):
        if len(fg) < 3:
            continue
        poly = Polygon(np.squeeze(fg))
        if poly.area < min_area:
            continue
        if not poly.is_valid:
            poly = poly.buffer(0)
        for hc in holes:
            if len(hc) < 3:
                continue
            hole = Polygon(np.squeeze(hc))
            if not hole.is_valid or hole.area < min_area:
                continue
            poly = poly.difference(hole)
        if poly.area > 0:
            polys.append(poly)

    if not polys:
        raise RuntimeError("No tissue polygons found.")

    try:
        if len(polys) > 2000:
            polys = [p.buffer(0).simplify(2.0, preserve_topology=True) for p in polys]
        return unary_union(polys)
    except Exception:
        merged = polys[0]
        for p in polys[1:]:
            merged = merged.union(p)
        return merged


def create_tissue_mask(wsi, seg_level, min_area_div=500, max_thumb_pixels=4_000_000):
    w0, h0 = wsi.level_dimensions[0]
    area0 = w0 * h0

    if area0 <= max_thumb_pixels:
        scale = 1.0
    else:
        scale = (max_thumb_pixels / float(area0)) ** 0.5

    tw, th = max(1, int(w0 * scale)), max(1, int(h0 * scale))
    thumb = wsi.get_thumbnail((tw, th)).convert("RGB")
    img_rgb = np.array(thumb)

    level_area = tw * th
    min_area = level_area / float(min_area_div)

    cnts, hierarchy = segment_tissue(img_rgb)
    fg, holes = detect_foreground(cnts, hierarchy)
    mask_thumb = construct_polygon(fg, holes, min_area)

    scale_factor_x = w0 / float(tw)
    scale_factor_y = h0 / float(th)

    mask_scaled = shp_scale(
        mask_thumb,
        xfact=scale_factor_x,
        yfact=scale_factor_y,
        origin=(0, 0)
    )
    return mask_scaled


# =========================
# MPP retrieval with fallback for missing metadata
# =========================
def get_mpp(wsi, default_mpp=0.5):
    """
    Return mpp (microns per pixel).
    Priority 1: openslide mpp-x/y metadata.
    Priority 2: infer from objective power (20x -> 0.5, 40x -> 0.25).
    Fallback: default_mpp.
    """
    mpp_x = wsi.properties.get(openslide.PROPERTY_NAME_MPP_X, None)
    mpp_y = wsi.properties.get(openslide.PROPERTY_NAME_MPP_Y, None)
    if mpp_x is not None and mpp_y is not None:
        try:
            mpp = min(float(mpp_x), float(mpp_y))
            if np.isfinite(mpp) and mpp > 0:
                return mpp, "metadata(mpp-x/y)"
        except Exception:
            pass

    obj = wsi.properties.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER, None)
    if obj is not None:
        try:
            obj = float(obj)
            if obj >= 39:
                return 0.25, "objective(>=40x->0.25)"
            if obj >= 19:
                return 0.5, "objective(>=20x->0.5)"
        except Exception:
            pass

    return float(default_mpp), "default_mpp"


# =========================
# Tiling
# =========================
def generate_tiles(tile_w, tile_h, x_max, y_max, offsets):
    rects = []
    range_stop_w = int(np.ceil(x_max + tile_w))
    range_stop_h = int(np.ceil(y_max + tile_h))
    for offx, offy in offsets:
        cols = range(int(np.floor(offx)), range_stop_w, tile_w)
        rows = range(int(np.floor(offy)), range_stop_h, tile_h)
        for x in cols:
            for y in rows:
                rects.append(Polygon([(x, y), (x + tile_w, y), (x + tile_w, y + tile_h), (x, y + tile_h)]))
    return rects


def create_tissue_tiles(wsi, mask_scaled, tile_um, default_mpp=0.5, offsets_micron=None):
    mpp, mpp_src = get_mpp(wsi, default_mpp=default_mpp)
    tile_px = int(round(tile_um / mpp))
    tile_px = max(tile_px, 16)  # Defensive guard against unusual values that could make tile_px=0

    margin = tile_px * 2
    minx, miny, maxx, maxy = mask_scaled.bounds
    base_off = (minx - margin, miny - margin)
    offsets = [base_off]
    if offsets_micron:
        offs_px = [int(round(o / mpp)) for o in offsets_micron]
        offsets = [(base_off[0] + d, base_off[1] + d) for d in offs_px]

    all_tiles = generate_tiles(tile_px, tile_px, maxx + margin, maxy + margin, offsets)
    filtered = [r for r in all_tiles if mask_scaled.intersects(r)]
    return filtered, tile_px, mpp, mpp_src


def crop_rect_from_slide(slide, rect):
    x0, y0, x1, y1 = rect.bounds
    w, h = int(x1 - x0), int(y1 - y0)
    top_left = (int(x0), int(y0))
    return slide.read_region(top_left, 0, (w, h)).convert("RGB")


# =========================
# Histogram-based non-empty tile filtering
# =========================
def tile_is_not_empty_hist(pil_img, threshold_white=20):
    histogram = pil_img.histogram()
    whiteness_check = [0, 0, 0]
    for channel_id in (0, 1, 2):
        hist_slice = histogram[256 * channel_id: 256 * (channel_id + 1)][100:200]
        whiteness_check[channel_id] = np.median(hist_slice)
    if all(c <= threshold_white for c in whiteness_check):
        return False
    return True


# =========================
# QC figure: draw non-empty tiles only
# =========================
def make_tile_QC_fig(nonempty_tiles, slide, level, line_width_pix=2, draw_max=8000):
    img = slide.read_region((0, 0), level, slide.level_dimensions[level]).convert("RGB")
    down = 1.0 / slide.level_downsamples[level]
    draw = ImageDraw.Draw(img, "RGBA")
    tiles_draw = nonempty_tiles[:draw_max]
    for t in tiles_draw:
        bbox = tuple(np.array(t.bounds) * down)
        draw.rectangle(bbox, outline=(144, 238, 144, 220), width=line_width_pix)
    return img


# =========================
# Dataset & collate
# =========================
class BagOfTiles(Dataset):
    def __init__(self, wsi, tiles, resize_to=224):
        self.wsi = wsi
        self.tiles = tiles
        self.tf = transforms.Compose([
            transforms.Resize(resize_to),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, idx):
        rect = self.tiles[idx]
        img = crop_rect_from_slide(self.wsi, rect).convert("RGB")
        x = self.tf(img)
        return x, rect.bounds


def collate_features(batch):
    img = torch.stack([b[0] for b in batch], dim=0)   # (B,3,H,W)
    coords = np.vstack([b[1] for b in batch])         # (B,4)
    return img, coords


# =========================
# Encoder
# =========================
def load_encoder(backbone, checkpoint_file, use_imagenet, device):
    import torch.nn as nn
    import torchvision.models as models

    def build_with_pretrained(model_fn, pretrained_flag):
        """Build torchvision models while remaining compatible with older versions."""
        try:
            return model_fn(pretrained=pretrained_flag)
        except TypeError:
            # Newer torchvision versions prefer weights instead of pretrained.
            return model_fn(weights="DEFAULT" if pretrained_flag else None)

    def strip_checkpoint_prefixes(state_dict):
        """Remove common wrappers used in DDP, MoCo, and backbone checkpoints."""
        cleaned = {}
        prefixes = ["module.", "encoder_q.", "encoder.", "backbone.", "net.", "model."]
        for key, value in state_dict.items():
            new_key = key
            changed = True
            while changed:
                changed = False
                for prefix in prefixes:
                    if new_key.startswith(prefix):
                        new_key = new_key[len(prefix):]
                        changed = True
            if new_key.startswith(("fc.", "classifier.")):
                continue
            cleaned[new_key] = value
        return cleaned

    def load_backbone_checkpoint(model, checkpoint_path, label):
        if not checkpoint_path:
            raise ValueError(f"backbone={label} requires --checkpoint")
        state = torch.load(checkpoint_path, map_location="cpu")
        state_dict = state.get("state_dict", state)
        msg = model.load_state_dict(strip_checkpoint_prefixes(state_dict), strict=False)
        print(f"[INFO] Loaded checkpoint for {label}: {checkpoint_path}")
        print("[INFO] Missing keys:", msg.missing_keys)
        print("[INFO] Unexpected keys:", msg.unexpected_keys)
        return model

    def build_resnet(depth, imagenet):
        ctors = {
            18: models.resnet18,
            34: models.resnet34,
            50: models.resnet50,
            101: models.resnet101,
        }
        if depth not in ctors:
            raise ValueError(f"Unsupported ResNet depth: {depth}")
        model = build_with_pretrained(ctors[depth], imagenet)
        model.fc = nn.Identity()
        return model

    def build_resnext50(imagenet):
        model = build_with_pretrained(models.resnext50_32x4d, imagenet)
        model.fc = nn.Identity()
        return model

    class DecapVGG16(nn.Module):
        def __init__(self, imagenet=False):
            super().__init__()
            base = build_with_pretrained(models.vgg16_bn, imagenet)
            self.features = base.features
            self.gap = nn.AdaptiveAvgPool2d((1, 1))

        def forward(self, x):
            x = self.features(x)
            x = self.gap(x)
            return torch.flatten(x, 1)

    class DecapViTB16(nn.Module):
        def __init__(self, imagenet=False):
            super().__init__()
            vit = build_with_pretrained(models.vit_b_16, imagenet)
            vit.heads = nn.Identity()
            self.encoder = vit

        def forward(self, x):
            return self.encoder(x)

    def build_efficientnet(version, imagenet):
        ctors = {
            "b0": models.efficientnet_b0,
            "b1": models.efficientnet_b1,
            "b2": models.efficientnet_b2,
            "b3": models.efficientnet_b3,
        }
        if version not in ctors:
            raise ValueError(f"Unsupported EfficientNet version: {version}")
        model = build_with_pretrained(ctors[version], imagenet)
        if hasattr(model, "classifier") and isinstance(model.classifier, nn.Sequential):
            if isinstance(model.classifier[-1], nn.Linear):
                model.classifier[-1] = nn.Identity()
        return model

    def build_convnext(size, imagenet):
        ctors = {
            "tiny": models.convnext_tiny,
            "small": models.convnext_small,
        }
        if size not in ctors:
            raise ValueError(f"Unsupported ConvNeXt size: {size}")
        model = build_with_pretrained(ctors[size], imagenet)
        if hasattr(model, "classifier") and isinstance(model.classifier, nn.Sequential):
            if isinstance(model.classifier[-1], nn.Linear):
                model.classifier[-1] = nn.Identity()
        return model

    if backbone in ["resnet18", "resnet34", "resnet50", "resnet101"]:
        depth = int(backbone.replace("resnet", ""))
        model = build_resnet(depth, imagenet=use_imagenet)
    elif backbone == "resnet50_path":
        model = build_resnet(50, imagenet=False)
        model = load_backbone_checkpoint(model, checkpoint_file, "resnet50_path")
    elif backbone == "resnext50":
        model = build_resnext50(imagenet=use_imagenet)
    elif backbone == "resnext50_moco":
        model = build_resnext50(imagenet=False)
        model = load_backbone_checkpoint(model, checkpoint_file, "resnext50_moco")
    elif backbone == "vgg16":
        model = DecapVGG16(imagenet=use_imagenet)
    elif backbone == "vit_b_16":
        model = DecapViTB16(imagenet=use_imagenet)
    elif backbone == "efficientnet_b0":
        model = build_efficientnet("b0", imagenet=use_imagenet)
    elif backbone == "efficientnet_b1":
        model = build_efficientnet("b1", imagenet=use_imagenet)
    elif backbone == "efficientnet_b2":
        model = build_efficientnet("b2", imagenet=use_imagenet)
    elif backbone == "efficientnet_b3":
        model = build_efficientnet("b3", imagenet=use_imagenet)
    elif backbone == "convnext_tiny":
        model = build_convnext("tiny", imagenet=use_imagenet)
    elif backbone == "convnext_small":
        model = build_convnext("small", imagenet=use_imagenet)
    else:
        raise ValueError(f"Unknown backbone: {backbone}")

    model = model.to(device).eval()

    with torch.no_grad():
        dummy = torch.zeros(1, 3, 224, 224, device=device)
        feat = model(dummy)
        if isinstance(feat, (list, tuple)):
            feat = feat[0]
        feat_dim = int(feat.shape[1])

    print(f"[INFO] Backbone={backbone}, feature_dim={feat_dim}")

    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    return model, feat_dim


# =========================
# Feature extraction
# =========================
def extract_features(model, device, wsi, tiles, out_size, batch, workers):
    kwargs = {"num_workers": workers, "pin_memory": True} if device.type == "cuda" else {}
    loader = DataLoader(
        dataset=BagOfTiles(wsi, tiles, resize_to=out_size),
        batch_size=batch,
        collate_fn=collate_features,
        **kwargs
    )
    with torch.no_grad():
        for imgs, coords in loader:
            imgs = imgs.to(device, non_blocking=True)
            feats = model(imgs).detach().cpu().numpy()
            yield feats, coords


def write_to_h5_append(h5, name: str, arr: np.ndarray, dtype=None):
    arr = np.asarray(arr)
    if dtype is None:
        dtype = arr.dtype
    if name not in h5:
        maxshape = (None,) + arr.shape[1:]
        h5.create_dataset(name, data=arr, maxshape=maxshape, dtype=dtype, chunks=True)
    else:
        dset = h5[name]
        old = dset.shape[0]
        dset.resize(old + arr.shape[0], axis=0)
        dset[old:old + arr.shape[0]] = arr


# =========================
# CSV reading and grouping multiple rows with the same slide_id
# =========================
def read_csv_grouped(csv_path):
    alias_path = ["path", "svs_path", "address", "filepath", "file"]
    need_base = {"slide_id", "label"}

    rows = []
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        rdr = csv.DictReader(f)
        if not rdr.fieldnames:
            raise ValueError("CSV has no header.")

        fieldnames = [fn.lstrip("\ufeff").strip() for fn in rdr.fieldnames]
        colset = set(fieldnames)
        if not need_base.issubset(colset):
            raise ValueError(f"CSV is missing required columns {need_base}; actual columns: {fieldnames}")

        path_col = next((c for c in alias_path if c in colset), None)
        if path_col is None:
            raise ValueError(f"CSV path column not found. Expected one of {alias_path}; actual columns: {fieldnames}")

        f.seek(0)
        rdr = csv.DictReader(f)
        rdr.fieldnames = fieldnames

        for r in rdr:
            sid = (r.get("slide_id") or "").strip()
            lab = (r.get("label") or "").strip()
            pval = normalize_path(r.get(path_col))

            if not sid or not pval:
                continue
            low = {sid.lower(), lab.lower(), pval.lower()}
            if "slide_id" in low or "path" in low or "svs_path" in low:
                continue

            rows.append({"slide_id": sid, "label": lab, "path": pval})

    if not rows:
        raise ValueError("CSV is empty after reading. Please check content, column names, and encoding.")

    grouped = {}
    for r in rows:
        sid = r["slide_id"]
        grouped.setdefault(sid, {"slide_id": sid, "label": r["label"], "paths": []})
        grouped[sid]["paths"].append(r["path"])

    for sid in list(grouped.keys()):
        seen = set()
        uniq = []
        for p in grouped[sid]["paths"]:
            if p not in seen:
                uniq.append(p)
                seen.add(p)
        grouped[sid]["paths"] = uniq

    return list(grouped.values())


# =========================
# One case may correspond to multiple SVS files; concatenate them into one H5
# =========================
def process_one_case(case, args, model, feat_dim, device):
    slide_id = case["slide_id"]
    label = case["label"]
    paths = case["paths"]

    ok_paths = [p for p in paths if os.path.exists(p)]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        print(f"[WARN] {slide_id}: missing {len(missing)} paths, e.g. {missing[0]}")
    if len(ok_paths) == 0:
        print(f"[ERROR] {slide_id}: No such file -> path")
        return

    out_dir = os.path.join(args.out_dir, str(slide_id))
    os.makedirs(out_dir, exist_ok=True)

    wip_h5 = os.path.join(out_dir, f"{slide_id}_wip.h5")
    out_h5 = os.path.join(out_dir, f"{slide_id}_features.h5")
    qc_path = os.path.join(out_dir, f"{slide_id}_QC.png")

    if os.path.exists(out_h5) and not args.overwrite:
        print(f"[SKIP] {slide_id}: features already exist.")
        return
    if os.path.exists(out_h5) and args.overwrite:
        try:
            os.remove(out_h5)
        except FileNotFoundError:
            pass
        print(f"[OVERWRITE] {slide_id}: removed existing features.")

    t_total = time.time()
    qc_img_final = None

    print(f"\n===== [{slide_id}] START label={label} n_src={len(ok_paths)} =====")

    with h5py.File(wip_h5, "w") as h5:
        h5.attrs["slide_id"] = str(slide_id)
        h5.attrs["label"] = str(label)
        h5.attrs["tile_um"] = int(args.tile_um)
        h5.attrs["out_size"] = int(args.out_size)
        h5.attrs["feat_dim"] = int(feat_dim)
        h5.attrs["default_mpp"] = float(args.default_mpp)
        h5.attrs["source_paths"] = json.dumps(ok_paths, ensure_ascii=False)

        total_tiles_written = 0

        for src_idx, slide_path in enumerate(ok_paths):
            print(f"[{slide_id}] src#{src_idx}: open_slide -> {slide_path}")
            t_open = time.time()
            wsi = openslide.open_slide(slide_path)
            print(f"[{slide_id}] src#{src_idx}: opened in {time.time()-t_open:.1f}s, dim0={wsi.level_dimensions[0]}")

            seg_level = pick_safe_seg_level(
                wsi, max_pixels=args.max_mask_pixels, base_downsample=args.base_downsample
            )

            # mask
            retry = 0
            while True:
                try:
                    t_mask = time.time()
                    mask_scaled = create_tissue_mask(wsi, seg_level, min_area_div=args.min_area_div)
                    print(f"[{slide_id}] src#{src_idx}: mask seg_level={seg_level} done in {time.time()-t_mask:.1f}s")
                    break
                except MemoryError:
                    retry += 1
                    if retry > 3 or seg_level >= wsi.level_count - 1:
                        raise
                    seg_level += 1
                    print(f"[{slide_id}] MemoryError -> retry seg_level={seg_level}")
                except RuntimeError as e:
                    print(f"[WARN] {slide_id}: {e} -> fallback full mask.")
                    w0, h0 = wsi.level_dimensions[0]
                    mask_scaled = Polygon([(0, 0), (w0, 0), (w0, h0), (0, h0)])
                    break

            # tiles grid
            t_tiles = time.time()
            tiles_all, tile_px, mpp, mpp_src = create_tissue_tiles(
                wsi, mask_scaled, args.tile_um, default_mpp=args.default_mpp
            )
            print(f"[{slide_id}] src#{src_idx}: tiles_all={len(tiles_all)} tile_px={tile_px} "
                  f"mpp={mpp:.4f} ({mpp_src}) in {time.time()-t_tiles:.1f}s")

            # Filter non-empty tiles with progress logging
            tiles_nonempty = []
            t_filter = time.time()
            for j, t in enumerate(tiles_all, 1):
                img = crop_rect_from_slide(wsi, t)
                if tile_is_not_empty_hist(img, threshold_white=args.white_thr):
                    tiles_nonempty.append(t)
                if args.filter_log_every > 0 and (j % args.filter_log_every == 0):
                    print(f"[{slide_id}] src#{src_idx}: filter {j}/{len(tiles_all)} "
                          f"kept={len(tiles_nonempty)} elapsed={time.time()-t_filter:.1f}s")
            print(f"[{slide_id}] src#{src_idx}: tiles {len(tiles_nonempty)}/{len(tiles_all)} "
                  f"(filter {time.time()-t_filter:.1f}s)")

            # QC
            if qc_img_final is None:
                qc_img_final = make_tile_QC_fig(
                    tiles_nonempty, wsi, seg_level,
                    line_width_pix=2, draw_max=args.draw_max_tiles
                )
            else:
                try:
                    base_w, base_h = qc_img_final.size
                    cur_w, cur_h = wsi.level_dimensions[seg_level]
                    if (base_w, base_h) == (cur_w, cur_h):
                        down = 1.0 / wsi.level_downsamples[seg_level]
                        draw = ImageDraw.Draw(qc_img_final, "RGBA")
                        for t in tiles_nonempty[:args.draw_max_tiles]:
                            bbox = tuple(np.array(t.bounds) * down)
                            draw.rectangle(bbox, outline=(144, 238, 144, 220), width=2)
                except Exception:
                    pass

            if args.export_tiles_only:
                continue

            # extract + append
            gen = extract_features(model, device, wsi, tiles_nonempty,
                                   args.out_size, args.batch_size, args.workers)
            n = 0
            t1 = time.time()
            for i, (feats, coords) in enumerate(gen):
                write_to_h5_append(h5, "features", feats.astype(np.float32))
                write_to_h5_append(h5, "coords", coords.astype(np.int32))
                src_arr = np.full((feats.shape[0],), src_idx, dtype=np.int16)
                write_to_h5_append(h5, "source_idx", src_arr)

                n += feats.shape[0]
                total_tiles_written += feats.shape[0]
                if (i + 1) % 5 == 0:
                    print(f"[{slide_id}] src#{src_idx} batch {i+1}: {n}/{len(tiles_nonempty)} "
                          f"in {time.time()-t1:.1f}s")

        h5.attrs["n_tiles"] = int(total_tiles_written)

    # Save QC image
    if qc_img_final is not None:
        qc_img_final = qc_img_final.resize(
            (args.qc_width, int(qc_img_final.height / (qc_img_final.width / args.qc_width)))
        )
        qc_img_final.save(qc_path)

    os.replace(wip_h5, out_h5)
    print(f"===== [{slide_id}] DONE: tiles={int(total_tiles_written)} -> {out_h5} "
          f"(total {time.time()-t_total:.1f}s) =====")
    if qc_img_final is not None:
        print(f"[{slide_id}] QC -> {qc_path}")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, required=True,
                    help="CSV with columns: slide_id, path (or svs_path), label")
    ap.add_argument("--out_dir", type=str, required=True)

    ap.add_argument(
        "--backbone",
        type=str,
        choices=[
            "resnet18", "resnet34", "resnet50", "resnet101", "resnet50_path",
            "resnext50", "resnext50_moco",
            "vgg16", "vit_b_16",
            "efficientnet_b0", "efficientnet_b1", "efficientnet_b2", "efficientnet_b3",
            "convnext_tiny", "convnext_small",
        ],
        required=True,
    )
    ap.add_argument("--checkpoint", type=str, default="",
                    help="Optional checkpoint for pathology- or MoCo-pretrained backbones")
    ap.add_argument("--imagenet", action="store_true", help="Use ImageNet-pretrained weights")

    ap.add_argument("--tile_um", type=int, default=1024)
    ap.add_argument("--out_size", type=int, default=224)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)

    ap.add_argument("--min_area_div", type=int, default=500)
    ap.add_argument("--white_thr", type=int, default=20)

    ap.add_argument("--draw_max_tiles", type=int, default=8000)
    ap.add_argument("--qc_width", type=int, default=1920)

    ap.add_argument("--export_tiles_only", action="store_true")
    ap.add_argument("--overwrite", action="store_true")

    ap.add_argument("--max_mask_pixels", type=int, default=16_000_000)
    ap.add_argument("--base_downsample", type=int, default=64)

    # Fallback value when MPP metadata is missing
    ap.add_argument("--default_mpp", type=float, default=0.5,
                    help="Fallback microns-per-pixel when metadata is missing. 0.5 ~ 20x, 0.25 ~ 40x")

    # Progress print frequency during tile filtering
    ap.add_argument("--filter_log_every", type=int, default=2000,
                    help="Print progress every N tiles during non-empty filtering. 0 disables.")

    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, feat_dim = load_encoder(args.backbone, args.checkpoint, args.imagenet, device)

    cases = read_csv_grouped(args.csv)
    print(f"Found {len(cases)} cases (grouped by slide_id) in {args.csv}")

    for case in cases:
        try:
            process_one_case(case, args, model, feat_dim, device)
        except MemoryError as e:
            print(f"[ERROR] {case['slide_id']}: MemoryError -> lower --max_mask_pixels or raise --base_downsample. {e}")
        except Exception as e:
            print(f"[ERROR] {case['slide_id']}: {e}")
