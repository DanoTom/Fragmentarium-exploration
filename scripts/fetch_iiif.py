#!/usr/bin/env python3
"""Baja el manifest IIIF de un fragmento de Fragmentarium y sus folios en alta resolución.

Uso:
  python3 -I scripts/fetch_iiif.py F-szxp --list
  python3 -I scripts/fetch_iiif.py F-szxp --canvas 1r 1v 2r 2v
  python3 -I scripts/fetch_iiif.py F-szxp --local 1r=/ruta/1r.jpg 1v=/ruta/1v.jpg

Todo queda en data/F-xxxx/: manifest.json, provenance.json (URL, fecha, licencia,
SHA-256 por imagen) e img/ (fuera de git). Solo depende de Pillow.
"""
import argparse
import datetime as dt
import hashlib
import io
import json
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = "https://fragmentarium.ms/metadata/iiif/{}/manifest.json"
UA = "fragment-research-script/1.0"
PAUSE = 0.4  # segundos entre pedidos, por cortesía con los servidores


def get(url, tries=3, timeout=60):
    for n in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except (urllib.error.URLError, OSError) as e:
            code = getattr(e, "code", None)
            if n == tries - 1 or (code and code < 500 and code != 429):
                raise SystemExit(f"ERROR al pedir {url}\n  {e}")
            time.sleep(2 ** (n + 1))


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def slug(label):
    return re.sub(r"[^\w.-]+", "_", label.strip()).strip("_")


def canvases(manifest):
    out = []
    for c in manifest["sequences"][0]["canvases"]:
        r = c["images"][0]["resource"]
        out.append({"label": c["label"], "width": r.get("width"), "height": r.get("height"),
                    "service": r["service"]["@id"]})
    return out


def caps(info):
    """Tamaño máximo que el servidor entrega de una vez (maxWidth/maxHeight/maxArea)."""
    d = {}
    for src in [info] + [p for p in info.get("profile", []) if isinstance(p, dict)]:
        for k in ("maxWidth", "maxHeight", "maxArea"):
            if k in src:
                d[k] = src[k]
    w = d.get("maxWidth")
    return w, d.get("maxHeight", w), d.get("maxArea")


def fetch_image(service, tile=1024):
    """Devuelve (bytes, extensión, método). Usa full/full; si el servidor limita, une mosaicos."""
    info = json.loads(get(service + "/info.json"))
    W, H = info["width"], info["height"]
    mw, mh, ma = caps(info)
    limited = (mw and W > mw) or (mh and H > mh) or (ma and W * H > ma)
    if not limited:
        data = get(f"{service}/full/full/0/default.jpg", timeout=180)
        if Image.open(io.BytesIO(data)).size == (W, H):
            return data, "jpg", "full/full"
    canvas = Image.new("RGB", (W, H))
    for y in range(0, H, tile):
        for x in range(0, W, tile):
            w, h = min(tile, W - x), min(tile, H - y)
            part = Image.open(io.BytesIO(get(f"{service}/{x},{y},{w},{h}/{w},/0/default.jpg")))
            if part.size != (w, h):
                raise SystemExit(f"ERROR: mosaico {x},{y} vino de {part.size}, esperaba {(w, h)}")
            canvas.paste(part, (x, y))
            time.sleep(PAUSE)
    buf = io.BytesIO()
    canvas.save(buf, "PNG")
    return buf.getvalue(), "png", f"mosaicos {tile}px"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fid", help="código F-xxxx")
    ap.add_argument("--list", action="store_true", help="solo metadatos; no baja imágenes")
    ap.add_argument("--canvas", nargs="+", default=[], metavar="ETIQUETA")
    ap.add_argument("--local", nargs="+", default=[], metavar="ETIQUETA=RUTA",
                    help="registra imágenes bajadas a mano")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    a = ap.parse_args()
    if not re.fullmatch(r"F-\w{4}", a.fid):
        ap.error("el código debe tener la forma F-xxxx")

    base = a.data / a.fid
    (base / "img").mkdir(parents=True, exist_ok=True)
    mpath, ppath = base / "manifest.json", base / "provenance.json"
    if not mpath.exists():
        mpath.write_bytes(get(MANIFEST.format(a.fid)))
    manifest = json.loads(mpath.read_text())
    cvs = canvases(manifest)
    prov = json.loads(ppath.read_text()) if ppath.exists() else {
        "fragment": a.fid, "manifest": MANIFEST.format(a.fid), "manifest_fetched": now(),
        "license": manifest.get("license"), "attribution": manifest.get("attribution"),
        "metadata": {m["label"]: m["value"] for m in manifest.get("metadata", [])}, "images": {}}

    if a.list or not (a.canvas or a.local):
        for c in cvs:
            print(f"{c['label']:<45} {c['width']}x{c['height']}  {c['service']}")
    by_label = {c["label"]: c for c in cvs}

    def record(label, path, **extra):
        size = Image.open(path).size
        c = by_label[label]
        prov["images"][label] = {
            "file": str(path.relative_to(base)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "size": size, "manifest_size": [c["width"], c["height"]], "service": c["service"],
            "obtained": now(), **extra}
        ok = size == (c["width"], c["height"])
        print(f"{label}: {path.name} {size}" + ("" if ok else
              f"  AVISO: el manifest declara {c['width']}x{c['height']}; no es la resolución completa"))

    for spec in a.local:
        label, _, src = spec.partition("=")
        if label not in by_label:
            sys.exit(f"'{label}' no está en el manifest: {list(by_label)}")
        dst = base / "img" / (slug(label) + Path(src).suffix.lower())
        if Path(src).resolve() != dst.resolve():
            shutil.copyfile(src, dst)
        record(label, dst, method="descarga manual")
    for label in a.canvas:
        if label not in by_label:
            sys.exit(f"'{label}' no está en el manifest: {list(by_label)}")
        data, ext, how = fetch_image(by_label[label]["service"])
        dst = base / "img" / f"{slug(label)}.{ext}"
        dst.write_bytes(data)
        record(label, dst, method=how)
        time.sleep(PAUSE)
    ppath.write_text(json.dumps(prov, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
