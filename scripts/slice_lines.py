#!/usr/bin/env python3
"""Corta un folio en bandas de pocas líneas y separa los márgenes para inspección.

Uso:
  python3 -I scripts/slice_lines.py F-szxp 1v
  python3 -I scripts/slice_lines.py F-szxp 1v --cols 610,2300 2500,4200 --lines 140,4800
  python3 -I scripts/slice_lines.py F-szxp 1v --zoom 700,1200,900,300 --name nota-margen

Nunca modifica el original ni binariza. Por cada banda guarda tres versiones:
  _a original   _b fondo aplanado (quita manchas e iluminación)   _c contraste local suave
crops.json guarda las coordenadas en píxeles del original, para poder citar cada recorte.
La detección automática de columnas y líneas es orientativa: revisar _overview.jpg y,
si hace falta, fijar --cols y --lines a mano.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
Image.MAX_IMAGE_PIXELS = 200_000_000


def smooth(v, k):
    k = max(3, int(k) | 1)
    return np.convolve(np.pad(v, k // 2, mode="edge"), np.ones(k) / k, "valid")


def flatten(gray):
    """Divide por el fondo estimado: conserva la tinta tenue, elimina manchas amplias."""
    w, h = gray.size
    s = max(1, max(w, h) // 600)
    small = gray.resize((max(1, w // s), max(1, h // s)), Image.BILINEAR)
    bg = small.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(12)).resize((w, h), Image.BICUBIC)
    a = np.asarray(gray, np.float32) / np.maximum(np.asarray(bg, np.float32), 1)
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))


def local_contrast(gray, amount=0.7):
    g = np.asarray(gray, np.float32)
    r = max(8, min(gray.size) // 12)
    mean = np.asarray(gray.filter(ImageFilter.GaussianBlur(r)), np.float32)
    out = g + amount * (g - mean)
    lo, hi = np.percentile(out, (0.5, 99.5))
    return Image.fromarray((np.clip((out - lo) / max(hi - lo, 1), 0, 1) * 255).astype(np.uint8))


def ink(gray):
    f = np.asarray(flatten(gray), np.float32)
    return (255 - f) * (f < 190)


def runs(mask):
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def find_columns(I, n):
    h, w = I.shape
    prof = smooth(I[int(h * .08):int(h * .92)].mean(0), w // 60)
    r = [x for x in runs(prof > 0.45 * np.percentile(prof, 90)) if x[1] - x[0] > w * 0.12]
    return sorted(sorted(r, key=lambda x: x[0] - x[1])[:n])


def find_lines(I, x0, x1):
    """Centros de línea por autocorrelación y máximos del perfil horizontal."""
    p = I[:, x0:x1].mean(1)
    fine = smooth(p, 9)
    z = fine - smooth(fine, len(p) // 12)
    ac = np.correlate(z, z, "full")[len(z) - 1:]
    lo, hi = len(p) // 90, len(p) // 12
    pitch = lo + int(np.argmax(ac[lo:hi]))
    q = smooth(z, pitch * 0.45)
    c, half = [], int(pitch * 0.4)
    for y in range(half, len(q) - half):
        if q[y] == q[y - half:y + half + 1].max() and q[y] > 0.15 * np.percentile(q, 95):
            if not c or y - c[-1] > pitch * 0.6:
                c.append(y)
    return pitch, c


def pair(s):
    a, b = (int(v) for v in s.split(","))
    return a, b


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fid")
    ap.add_argument("folio")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--ncols", type=int, default=2)
    ap.add_argument("--cols", nargs="+", type=pair, metavar="X0,X1")
    ap.add_argument("--lines", type=pair, metavar="Y0,Y1", help="límites verticales de la caja")
    ap.add_argument("--per-band", type=int, default=6)
    ap.add_argument("--overlap", type=int, default=1)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--zoom", metavar="X,Y,W,H", help="recorte puntual de una zona")
    ap.add_argument("--name", default="zoom")
    a = ap.parse_args()

    base = a.data / a.fid
    slug = re.sub(r"[^\w.-]+", "_", a.folio)
    hits = [p for p in (base / "img").glob(slug + ".*")]
    if not hits:
        sys.exit(f"No hay imagen para {a.folio} en {base/'img'}; corré antes fetch_iiif.py")
    im = Image.open(hits[0]).convert("RGB")
    gray = im.convert("L")
    W, H = im.size
    for d in ("bands", "margins"):
        (base / d).mkdir(exist_ok=True)
    cpath = base / "crops.json"
    index = json.loads(cpath.read_text()) if cpath.exists() else {}

    def emit(kind, name, box, **meta):
        x0, y0, x1, y1 = (int(max(0, box[0])), int(max(0, box[1])), int(min(W, box[2])), int(min(H, box[3])))
        g = gray.crop((x0, y0, x1, y1))
        for tag, v in (("a", im.crop((x0, y0, x1, y1))), ("b", flatten(g)), ("c", local_contrast(g))):
            if a.scale != 1:
                v = v.resize((round(v.width * a.scale), round(v.height * a.scale)), Image.LANCZOS)
            v.save(base / kind / f"{name}_{tag}.jpg", quality=92)
        index[name] = {"folio": a.folio, "kind": kind, "xywh": [x0, y0, x1 - x0, y1 - y0], **meta}

    if a.zoom:
        x, y, w, h = (int(v) for v in a.zoom.split(","))
        emit("margins", f"{slug}_{a.name}", (x, y, x + w, y + h), manual=True)
        cpath.write_text(json.dumps(index, ensure_ascii=False, indent=1) + "\n")
        return

    index = {k: v for k, v in index.items() if v["folio"] != a.folio or v.get("manual")}
    I = ink(gray)
    cols = a.cols or find_columns(I, a.ncols)
    if not cols:
        sys.exit("No detecté columnas; usá --cols")
    y0, y1 = a.lines or (0, H)
    over = im.copy()
    dr = ImageDraw.Draw(over)
    for ci, (x0, x1) in enumerate(cols):
        pitch, centers = find_lines(I[y0:y1], x0, x1)
        centers = [c + y0 for c in centers]
        L = "abcd"[ci]
        print(f"{a.folio}{L}: x={x0}-{x1}  interlínea≈{pitch}px  líneas detectadas={len(centers)}")
        dr.rectangle((x0, y0, x1, y1), outline="red", width=6)
        for n, c in enumerate(centers, 1):
            dr.line((x0 - 40, c, x0, c), fill="blue", width=6)
            dr.text((x0 - 110, c - 30), str(n), fill="blue", font_size=60)
        pad = int((x1 - x0) * 0.03)
        i, b = 0, 1
        while i < len(centers):
            seg = centers[i:i + a.per_band]
            emit("bands", f"{slug}{L}_{b:02d}_l{i+1:02d}-{i+len(seg):02d}",
                 (x0 - pad, seg[0] - pitch * 0.8, x1 + pad, seg[-1] + pitch * 0.8),
                 column=L, lines=[i + 1, i + len(seg)])
            if i + a.per_band >= len(centers):
                break
            i += a.per_band - a.overlap
            b += 1
    top = y0 if a.lines else int(H * 0.08)
    bot = y1 if a.lines else int(H * 0.92)
    for name, box in {"izq": (0, 0, cols[0][0] + 40, H), "der": (cols[-1][1] - 40, 0, W, H),
                      "sup": (0, 0, W, top + 60), "inf": (0, bot - 60, W, H)}.items():
        emit("margins", f"{slug}_margen-{name}", box)
    for i in range(len(cols) - 1):
        emit("margins", f"{slug}_intercol-{i+1}", (cols[i][1] - 40, 0, cols[i + 1][0] + 40, H))
    over.thumbnail((1600, 1600))
    over.save(base / "bands" / f"{slug}_overview.jpg", quality=88)
    cpath.write_text(json.dumps(index, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
