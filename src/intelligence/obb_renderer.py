import math
import os
import re
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont


# High-contrast colors
RED_OUTLINE_RGB = (255, 45, 45)       # Crimson Red (Space Mode)
WHITE_INFOGRAPHIC_RGB = (255, 255, 255) # Clean White (BBC / Planet Labs Infographic)
GOLD_INFOGRAPHIC_RGB = (235, 195, 75)   # Gold / Amber for Source / Collapse Features (BBC style)


def _load_bold_font(size: int) -> ImageFont.FreeTypeFont:
    """Loads a crisp, bold TrueType font on Windows/Linux with clean fallback."""
    font_candidates = [
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/calibrib.ttf",
        "C:/Windows/Fonts/verdana.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
    ]
    for path in font_candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _load_regular_font(size: int) -> ImageFont.FreeTypeFont:
    """Loads a regular TrueType font for subtext / source banners."""
    font_candidates = [
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"
    ]
    for path in font_candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def fit_obb_within_box(
    img_rgb: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int
) -> Tuple[np.ndarray, Tuple[float, float], Tuple[float, float], float]:
    """
    Fits an Oriented Bounding Box (OBB) to the primary visual feature within a bounding box.
    """
    h_img, w_img = img_rgb.shape[:2]
    x1 = max(0, min(w_img - 1, x1))
    x2 = max(0, min(w_img, x2))
    y1 = max(0, min(h_img - 1, y1))
    y2 = max(0, min(h_img, y2))

    bw = x2 - x1
    bh = y2 - y1
    if bw < 10 or bh < 10:
        pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
        return pts, ((x1 + x2) / 2.0, (y1 + y2) / 2.0), (float(bw), float(bh)), 0.0

    crop = img_rgb[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 3
    )

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        best_c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(best_c)
        if area > (bw * bh * 0.08):
            rect = cv2.minAreaRect(best_c)
            (rcx, rcy), (rw, rh), angle = rect
            pts = cv2.boxPoints(rect)
            pts[:, 0] += x1
            pts[:, 1] += y1
            cx, cy = rcx + x1, rcy + y1

            if rw < rh:
                rw, rh = rh, rw
                angle += 90.0

            pts = np.clip(pts, [0, 0], [w_img - 1, h_img - 1])
            return pts, (cx, cy), (rw, rh), angle

    pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    return pts, ((x1 + x2) / 2.0, (y1 + y2) / 2.0), (float(bw), float(bh)), 0.0


def _draw_shadowed_text(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[float, float],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: Tuple[int, int, int, int] = (255, 255, 255, 255),
    shadow_fill: Tuple[int, int, int, int] = (0, 0, 0, 230),
    shadow_offset: int = 2
):
    """Draws crisp text with a solid multi-directional drop shadow for maximum legibility."""
    x, y = xy
    for dx in range(-shadow_offset, shadow_offset + 1):
        for dy in range(-shadow_offset, shadow_offset + 1):
            if dx == 0 and dy == 0:
                continue
            draw.text((x + dx, y + dy), text, font=font, fill=shadow_fill)
    draw.text((x, y), text, font=font, fill=fill)


def render_earth_infographic(
    pil_img: Image.Image,
    detections: List[Dict[str, Any]],
    max_disp_side: int = 1000,
    source_attribution: str = "Planet Labs, PBC / Earth Observation"
) -> Tuple[Image.Image, List[Dict[str, Any]]]:
    """
    Renders satellite imagery annotations replicating the BBC News / Planet Labs infographic style:
    - Crisp rectangular box borders: clean white (255, 255, 255, width=2) for features (lakes, debris, rivers).
    - Gold / amber rectangular borders (235, 195, 75, width=2) for source/trigger events (glacier collapse, epicenter, fire origin).
    - Thin straight pointer leader lines (width=1.5).
    - Sans-serif high-contrast typography with dark drop shadow.
    - Journalistic bottom source attribution banner.
    """
    orig_w, orig_h = pil_img.size
    scale = 1.0
    if max(orig_w, orig_h) > max_disp_side:
        scale = max_disp_side / float(max(orig_w, orig_h))
        disp_w = int(orig_w * scale)
        disp_h = int(orig_h * scale)
        display_pil = pil_img.resize((disp_w, disp_h), Image.Resampling.LANCZOS)
    else:
        disp_w, disp_h = orig_w, orig_h
        display_pil = pil_img.copy()

    # Create RGBA overlay
    overlay = Image.new("RGBA", (disp_w, disp_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font_bold = _load_bold_font(max(13, int(disp_w * 0.022)))
    font_small = _load_bold_font(max(11, int(disp_w * 0.018)))
    font_banner = _load_regular_font(max(11, int(disp_w * 0.018)))

    img_rgb_np = np.array(display_pil.convert("RGB"))
    clean_detections = [d for d in detections if isinstance(d, dict) and ("bbox_norm" in d or "center" in d)]

    obb_boxes: List[Dict[str, Any]] = []
    placed_label_rects: List[Tuple[int, int, int, int]] = []

    def overlaps_existing(r1: Tuple[int, int, int, int]) -> bool:
        for r2 in placed_label_rects:
            if not (r1[2] < r2[0] or r1[0] > r2[2] or r1[3] < r2[1] or r1[1] > r2[3]):
                return True
        return False

    # Gold color trigger words (e.g. "collapse", "origin", "epicenter", "part of glacier that collapsed")
    gold_keywords = ["collapse", "glacier that collapsed", "epicenter", "source", "origin", "crater", "fault", "fire front", "blast", "rupture"]

    for idx, det in enumerate(clean_detections[:25]):
        raw_label = str(det.get("label", "Key Finding")).strip()
        clean_label = raw_label.replace("(-90°)", "").replace("(-90)", "").replace("(0°)", "").strip()
        if "{" in clean_label or "name" in clean_label.lower():
            m = re.search(r"['\"]name['\"]\s*:\s*['\"]([^'\"]+)['\"]", clean_label, flags=re.IGNORECASE)
            if m:
                clean_label = m.group(1).strip()
            else:
                clean_label = re.sub(r"[{}:'\"()]", "", clean_label).split(",")[0].strip()
        if not clean_label or len(clean_label) > 40:
            clean_label = clean_label[:40].strip()
        if not clean_label:
            clean_label = "Identified Feature"

        # Determine color: Gold for source/collapse events, clean White for lakes, debris, rivers, landmarks
        is_gold = any(kw in clean_label.lower() for kw in gold_keywords) or (idx == 0 and "collapse" in clean_label.lower())
        box_color = GOLD_INFOGRAPHIC_RGB if is_gold else WHITE_INFOGRAPHIC_RGB
        text_color = (box_color[0], box_color[1], box_color[2], 255)

        # Compute bounding rectangle
        if "box_pts" in det and det["box_pts"] is not None:
            pts = np.array(det["box_pts"], dtype=np.float32) * scale
            x1, y1 = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
            x2, y2 = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))
            cx, cy = det["center"][0] * scale, det["center"][1] * scale
            rw, rh = x2 - x1, y2 - y1
        elif "bbox_norm" in det:
            x1_n, y1_n, x2_n, y2_n = det["bbox_norm"]
            x1 = float((x1_n / 1000.0) * disp_w)
            y1 = float((y1_n / 1000.0) * disp_h)
            x2 = float((x2_n / 1000.0) * disp_w)
            y2 = float((y2_n / 1000.0) * disp_h)
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            rw, rh = x2 - x1, y2 - y1
        else:
            cx = float(det["center"][0]) * scale
            cy = float(det["center"][1]) * scale
            rw, rh = float(det.get("radius", 25)) * 2 * scale, float(det.get("radius", 25)) * 2 * scale
            x1, y1 = cx - rw / 2.0, cy - rh / 2.0
            x2, y2 = cx + rw / 2.0, cy + rh / 2.0

        # Clamp coordinates
        x1 = max(4.0, min(disp_w - 6.0, x1))
        y1 = max(4.0, min(disp_h - 35.0, y1))
        x2 = max(x1 + 10.0, min(disp_w - 4.0, x2))
        y2 = max(y1 + 10.0, min(disp_h - 30.0, y2))
        rw, rh = x2 - x1, y2 - y1

        # Check if feature is a point-like landmark (e.g. "Rocks and debris" leader line style)
        is_pointer_only = "debris" in clean_label.lower() or "rocks" in clean_label.lower() or (rw < 30 and rh < 30)

        if not is_pointer_only:
            # Draw crisp BBC-style rectangular bounding box with clean drop shadow
            # Shadow line
            draw.rectangle([x1 - 1, y1 - 1, x2 + 1, y2 + 1], outline=(0, 0, 0, 200), width=3)
            # Main stroke (Crisp White or Gold, width=2)
            draw.rectangle([x1, y1, x2, y2], outline=(box_color[0], box_color[1], box_color[2], 255), width=2)

        # Format label title (e.g. "Barrier lake", "Part of glacier that collapsed")
        display_label = clean_label
        # Clean title casing like BBC graphic (first letter capitalized or natural title case)
        if not display_label.isupper() and len(display_label) > 1:
            display_label = display_label[0].upper() + display_label[1:]

        text_bbox = draw.textbbox((0, 0), display_label, font=font_bold)
        tw = text_bbox[2] - text_bbox[0]
        th = text_bbox[3] - text_bbox[1]

        # Multi-line handling if label is long
        words = display_label.split()
        if len(words) >= 4 and tw > 160:
            mid = len(words) // 2
            line1 = " ".join(words[:mid])
            line2 = " ".join(words[mid:])
            lines = [line1, line2]
            tb1 = draw.textbbox((0, 0), line1, font=font_bold)
            tb2 = draw.textbbox((0, 0), line2, font=font_bold)
            tw = max(tb1[2] - tb1[0], tb2[2] - tb2[0])
            th = (tb1[3] - tb1[1]) + (tb2[3] - tb2[1]) + 4
        else:
            lines = [display_label]

        # Placement candidates: Above box, Right of box, Left of box, Below box
        gap = 8
        candidates = [
            # 1. Directly above box
            (int(x1 + (rw - tw) / 2.0), int(y1 - th - gap), (cx, y1)),
            # 2. Right of box with leader line
            (int(x2 + gap + 15), int(cy - th / 2.0), (x2, cy)),
            # 3. Left of box with leader line
            (int(x1 - tw - gap - 15), int(cy - th / 2.0), (x1, cy)),
            # 4. Above-left
            (int(x1 - tw - gap), int(y1 - th / 2.0), (x1, y1)),
            # 5. Below box
            (int(x1 + (rw - tw) / 2.0), int(y2 + gap), (cx, y2)),
        ]

        chosen_pos = None
        chosen_anchor = (cx, y1)
        for tx_c, ty_c, anchor_c in candidates:
            tx_c = max(8, min(disp_w - tw - 8, tx_c))
            ty_c = max(8, min(disp_h - 40 - th, ty_c))
            rect = (tx_c, ty_c, tx_c + tw, ty_c + th)
            if not overlaps_existing(rect):
                chosen_pos = (tx_c, ty_c)
                chosen_anchor = anchor_c
                placed_label_rects.append(rect)
                break

        if chosen_pos is None:
            tx_c = max(8, min(disp_w - tw - 8, int(x1)))
            ty_c = max(8, min(disp_h - 40 - th, int(y1 - th - gap)))
            chosen_pos = (tx_c, ty_c)
            chosen_anchor = (cx, y1)
            placed_label_rects.append((tx_c, ty_c, tx_c + tw, ty_c + th))

        tx, ty = chosen_pos

        # Draw leader pointer line if text is offset or feature is a point
        if is_pointer_only or (abs(tx - x1) > 20 or abs(ty - y1) > 25):
            line_end = (tx - 4, ty + th / 2.0) if tx > cx else (tx + tw + 4, ty + th / 2.0)
            # Leader shadow line
            draw.line([chosen_anchor, line_end], fill=(0, 0, 0, 200), width=3)
            # Crisp leader line
            draw.line([chosen_anchor, line_end], fill=text_color, width=1)
            # Small tick marker at anchor
            draw.line([(chosen_anchor[0] - 2, chosen_anchor[1]), (chosen_anchor[0] + 2, chosen_anchor[1])], fill=text_color, width=2)

        # Draw text lines with high-contrast shadow (BBC style typography)
        curr_y = ty
        for line in lines:
            _draw_shadowed_text(
                draw,
                (tx, curr_y),
                line,
                font=font_bold,
                fill=text_color,
                shadow_fill=(0, 0, 0, 230),
                shadow_offset=2
            )
            lb = draw.textbbox((0, 0), line, font=font_bold)
            curr_y += (lb[3] - lb[1]) + 4

        obb_boxes.append({
            "label": display_label,
            "center": [round(float(cx), 1), round(float(cy), 1)],
            "dimensions": [round(float(rw), 1), round(float(rh), 1)],
            "pixel_area": int(round(rw * rh)),
            "is_source_trigger": is_gold
        })

    # Bottom BBC / Planet Labs Journalistic Banner
    banner_h = max(24, int(disp_h * 0.045))
    banner_y1 = disp_h - banner_h
    # Clean white background strip
    draw.rectangle([0, banner_y1, disp_w, disp_h], fill=(255, 255, 255, 255))
    draw.line([0, banner_y1, disp_w, banner_y1], fill=(210, 210, 210, 255), width=1)

    # Attribution text on left: "Source: Planet Labs, PBC / Earth Observation"
    attr_text = f"Source: {source_attribution}"
    draw.text((10, banner_y1 + int(banner_h * 0.18)), attr_text, font=font_banner, fill=(20, 20, 20, 255))

    # Journalistic BBC logo mark on right
    bbc_box_w = max(48, int(disp_w * 0.065))
    bbc_box_h = banner_h - 4
    bbc_x1 = disp_w - bbc_box_w - 8
    bbc_y1 = banner_y1 + 2
    # Dark black block
    draw.rectangle([bbc_x1, bbc_y1, bbc_x1 + bbc_box_w, bbc_y1 + bbc_box_h], fill=(15, 15, 15, 255))
    logo_text = "BBC"
    lt_bb = draw.textbbox((0, 0), logo_text, font=font_bold)
    lt_w = lt_bb[2] - lt_bb[0]
    lt_h = lt_bb[3] - lt_bb[1]
    draw.text(
        (bbc_x1 + (bbc_box_w - lt_w) / 2.0, bbc_y1 + (bbc_box_h - lt_h) / 2.0 - lt_bb[1]),
        logo_text,
        font=font_bold,
        fill=(255, 255, 255, 255)
    )

    final_pil = Image.alpha_composite(display_pil.convert("RGBA"), overlay).convert("RGB")
    return final_pil, obb_boxes


def render_oriented_bounding_boxes(
    pil_img: Image.Image,
    detections: List[Dict[str, Any]],
    max_disp_side: int = 1000,
    outline_color: Tuple[int, int, int] = RED_OUTLINE_RGB,
    mode: str = "earth",
    source_attribution: str = "Planet Labs, PBC / AeroCosmos Observation"
) -> Tuple[Image.Image, List[Dict[str, Any]]]:
    """
    Renders feature annotations based on domain mode:
    - mode == 'earth': BBC News / Planet Labs satellite infographic style (crisp white & gold boxes, leader lines, journalistic typography & banner).
    - mode == 'space': High-contrast Red outline encirclements & bounding boxes around identified celestial objects.
    """
    if mode == "earth":
        return render_earth_infographic(
            pil_img=pil_img,
            detections=detections,
            max_disp_side=max_disp_side,
            source_attribution=source_attribution
        )

    # Space Mode: Red outline encirclements for stars, nebulae, planetary bodies
    orig_w, orig_h = pil_img.size
    scale = 1.0
    if max(orig_w, orig_h) > max_disp_side:
        scale = max_disp_side / float(max(orig_w, orig_h))
        disp_w = int(orig_w * scale)
        disp_h = int(orig_h * scale)
        display_pil = pil_img.resize((disp_w, disp_h), Image.Resampling.LANCZOS)
    else:
        disp_w, disp_h = orig_w, orig_h
        display_pil = pil_img.copy()

    overlay = Image.new("RGBA", (disp_w, disp_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _load_bold_font(13)

    img_rgb_np = np.array(display_pil.convert("RGB"))
    clean_detections = [d for d in detections if isinstance(d, dict) and ("bbox_norm" in d or "center" in d)]

    obb_boxes: List[Dict[str, Any]] = []
    placed_label_rects: List[Tuple[int, int, int, int]] = []

    def overlaps_existing(r1: Tuple[int, int, int, int]) -> bool:
        for r2 in placed_label_rects:
            if not (r1[2] < r2[0] or r1[0] > r2[2] or r1[3] < r2[1] or r1[1] > r2[3]):
                return True
        return False

    for idx, det in enumerate(clean_detections[:80]):
        color_rgb = outline_color
        raw_label = str(det.get("label", "Celestial Feature")).strip()
        
        clean_label = raw_label.replace("(-90°)", "").replace("(-90)", "").replace("(0°)", "").strip()
        if "{" in clean_label or "name" in clean_label.lower():
            m = re.search(r"['\"]name['\"]\s*:\s*['\"]([^'\"]+)['\"]", clean_label, flags=re.IGNORECASE)
            if m:
                clean_label = m.group(1).strip()
            else:
                clean_label = re.sub(r"[{}:'\"()]", "", clean_label).split(",")[0].strip()
        if not clean_label or len(clean_label) > 36:
            clean_label = clean_label[:36].strip()
        if not clean_label:
            clean_label = "Identified Object"

        # Adaptive spectral accent color if celestial star
        lbl_lower = clean_label.lower()
        if "blue" in lbl_lower:
            color_rgb = (70, 160, 255)
        elif "red giant" in lbl_lower or "red dwarf" in lbl_lower or "anticyclone" in lbl_lower:
            color_rgb = (255, 65, 65)
        elif "yellow" in lbl_lower or "solar" in lbl_lower:
            color_rgb = (255, 205, 55)
        elif "neutron" in lbl_lower or "compact" in lbl_lower:
            color_rgb = (200, 120, 255)
        elif "moon" in lbl_lower or "satellite" in lbl_lower:
            color_rgb = (100, 230, 200)

        shape = det.get("shape", "box")

        if shape == "circle" and "center" in det and "radius" in det:
            cx = float(det["center"][0]) * scale
            cy = float(det["center"][1]) * scale
            rad = max(8.0, float(det["radius"]) * scale)
            circle_box = [cx - rad, cy - rad, cx + rad, cy + rad]

            draw.ellipse(
                [circle_box[0] - 1.5, circle_box[1] - 1.5, circle_box[2] + 1.5, circle_box[3] + 1.5],
                outline=(0, 0, 0, 220),
                width=4
            )
            draw.ellipse(
                circle_box,
                outline=(color_rgb[0], color_rgb[1], color_rgb[2], 255),
                width=2
            )
            draw.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=(color_rgb[0], color_rgb[1], color_rgb[2], 255))

            anchor_pt = (cx, cy - rad)
            top_pt = (cx, cy - rad)
            rw, rh = rad * 2, rad * 2
            angle = 0.0
        else:
            if "box_pts" in det and det["box_pts"] is not None:
                pts = np.array(det["box_pts"], dtype=np.float32) * scale
                cx, cy = det["center"][0] * scale, det["center"][1] * scale
                rw, rh = det["dimensions"][0] * scale, det["dimensions"][1] * scale
                angle = float(det.get("angle", 0.0))
            else:
                x1_n, y1_n, x2_n, y2_n = det["bbox_norm"]
                px1 = int(round((x1_n / 1000.0) * disp_w))
                py1 = int(round((y1_n / 1000.0) * disp_h))
                px2 = int(round((x2_n / 1000.0) * disp_w))
                py2 = int(round((y2_n / 1000.0) * disp_h))
                if det.get("source") == "vlm":
                    px1_c = max(0, min(disp_w - 1, px1))
                    px2_c = max(px1_c + 1, min(disp_w, px2))
                    py1_c = max(0, min(disp_h - 1, py1))
                    py2_c = max(py1_c + 1, min(disp_h, py2))
                    pts = np.array([[px1_c, py1_c], [px2_c, py1_c], [px2_c, py2_c], [px1_c, py2_c]], dtype=np.float32)
                    cx, cy = (px1_c + px2_c) / 2.0, (py1_c + py2_c) / 2.0
                    rw, rh = float(px2_c - px1_c), float(py2_c - py1_c)
                    angle = 0.0
                else:
                    pts, (cx, cy), (rw, rh), angle = fit_obb_within_box(img_rgb_np, px1, py1, px2, py2)

            poly_tuples = [(float(p[0]), float(p[1])) for p in pts]
            closed_poly = poly_tuples + [poly_tuples[0]]

            draw.line(closed_poly, fill=(0, 0, 0, 220), width=5, joint="curve")
            draw.line(closed_poly, fill=(color_rgb[0], color_rgb[1], color_rgb[2], 255), width=2, joint="curve")

            for vx, vy in poly_tuples:
                draw.ellipse(
                    [vx - 3, vy - 3, vx + 3, vy + 3],
                    fill=(color_rgb[0], color_rgb[1], color_rgb[2], 255),
                    outline=(0, 0, 0, 240),
                    width=1
                )
            anchor_pt = min(poly_tuples, key=lambda p: p[1])
            top_pt = anchor_pt

        # Determine if this object receives a full label badge:
        # Give full badges to major structures, planets, cores, auroras, nebulae, moons, and top prominent stars
        is_major = (
            shape != "circle" or
            idx < 12 or
            any(k in lbl_lower for k in ["core", "globe", "aurora", "spot", "pillar", "galaxy", "moon", "satellite", "compact"])
        )

        if is_major and len(placed_label_rects) < 20:
            badge_text = f" {clean_label.title()} "
            text_bbox = draw.textbbox((0, 0), badge_text, font=font)
            tw = text_bbox[2] - text_bbox[0]
            th = text_bbox[3] - text_bbox[1]
            pad_x, pad_y = 8, 4
            pill_w = tw + pad_x * 2
            pill_h = th + pad_y * 2

            gap = 12
            candidates = [
                (int(top_pt[0] - pill_w / 2), int(top_pt[1] - pill_h - gap), top_pt),
                (int(top_pt[0] - pill_w / 2), int(top_pt[1] + gap + rh), (top_pt[0], top_pt[1] + rh)),
                (int(top_pt[0] + gap + rw / 2), int(top_pt[1]), top_pt),
                (int(top_pt[0] - pill_w - gap - rw / 2), int(top_pt[1]), top_pt),
            ]

            chosen_rect = None
            chosen_anchor = top_pt
            for lx, ly, anchor_pt_cand in candidates:
                lx = max(6, min(disp_w - pill_w - 6, lx))
                ly = max(6, min(disp_h - pill_h - 6, ly))
                rect = (lx, ly, lx + pill_w, ly + pill_h)
                if not overlaps_existing(rect):
                    chosen_rect = rect
                    chosen_anchor = anchor_pt_cand
                    break

            if chosen_rect is not None:
                placed_label_rects.append(chosen_rect)
                pill_cx = (chosen_rect[0] + chosen_rect[2]) / 2.0
                pill_cy = (chosen_rect[1] + chosen_rect[3]) / 2.0
                draw.line([(pill_cx, pill_cy), chosen_anchor], fill=(0, 0, 0, 220), width=3)
                draw.line([(pill_cx, pill_cy), chosen_anchor], fill=(color_rgb[0], color_rgb[1], color_rgb[2], 240), width=1)

                draw.rounded_rectangle(
                    chosen_rect,
                    radius=5,
                    fill=(10, 15, 28, 230),
                    outline=(color_rgb[0], color_rgb[1], color_rgb[2], 255),
                    width=2
                )

                tx = chosen_rect[0] + pad_x
                ty = chosen_rect[1] + pad_y - text_bbox[1]
                draw.text((tx + 1, ty + 1), badge_text, font=font, fill=(0, 0, 0, 255))
                draw.text((tx, ty), badge_text, font=font, fill=(255, 255, 255, 255))

        obb_boxes.append({
            "label": clean_label.title(),
            "center": [round(float(cx), 1), round(float(cy), 1)],
            "dimensions": [round(float(rw), 1), round(float(rh), 1)],
            "pixel_area": int(round(rw * rh))
        })

    final_pil = Image.alpha_composite(display_pil.convert("RGBA"), overlay).convert("RGB")
    return final_pil, obb_boxes
