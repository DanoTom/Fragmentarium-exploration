#!/usr/bin/env python3
"""F-q66i: despliegue virtual. Une cada renglón del plano principal (foto "recto") con su
continuación en la solapa doblada (foto "verso").

  python3 -I scripts/unfold_q66i.py --data data/F-q66i --out DIR [--dyA N] [--dyD N]

Columna A = solapa derecha del verso + borde izquierdo del recto.
Columna D = borde derecho del recto + solapa izquierda del verso.
dyA/dyD: corrimiento vertical (px) de la solapa; por defecto se estima por correlación de renglones.
"""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

def flat(im):
    a = np.asarray(im.convert("L"), np.float32)
    g = Image.fromarray(a.astype("uint8"))
    s = g.resize((g.width // 8, g.height // 8)).filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(8)).resize(g.size)
    f = np.clip(a / np.maximum(np.asarray(s, np.float32), 25), 0, 1.1)
    lo, hi = np.percentile(f, (1, 97))
    return Image.fromarray((np.clip((f - lo) / (hi - lo), 0, 1) * 255).astype("uint8"))

def profile(im, x0, x1):
    p = 255 - np.asarray(im, np.float32)[:, x0:x1].mean(1)
    k = 9
    p = np.convolve(p, np.ones(k) / k, "same")
    return p - np.convolve(p, np.ones(151) / 151, "same")

def best_shift(p, q, rng):
    out = []
    n = min(len(p), len(q))
    for d in range(-rng, rng + 1):
        a, b = p[max(0, d):n + min(0, d)], q[max(0, -d):n + min(0, -d)]
        out.append((float(np.corrcoef(a, b)[0, 1]), d))
    return sorted(out, reverse=True)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dyA", type=int); ap.add_argument("--dyD", type=int)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    R = Image.open(a.data / "img/Frammento_19_recto.jpg"); V = Image.open(a.data / "img/Frammento_19_verso.jpg")
    kv = 3.7965; kr = 4.48                      # px originales por px de la vista de 2000
    y0r, y1r = int(275 * kr), int(845 * kr)     # panel central entre los dos pliegues
    y0v, y1v = int(345 * kv), int(1005 * kv)
    H = y1r - y0r; sc = H / (y1v - y0v)
    def vflap(x0, x1):
        c = V.crop((int(x0 * kv), y0v, int(x1 * kv), y1v)); return c.resize((int(c.width * sc), H), Image.LANCZOS)
    parts = {"A": (flat(vflap(1615, 1897)), flat(R.crop((int(347 * kr), y0r, int(652 * kr), y1r)))),
             "D": (flat(R.crop((int(1600 * kr), y0r, int(1912 * kr), y1r))), flat(vflap(66, 385)))}
    print(f"escala solapa/plano = {sc:.3f}")
    for name, (l, r) in parts.items():
        cand = best_shift(profile(l, l.width // 3, l.width - 60), profile(r, 60, r.width * 2 // 3), 130)
        given = getattr(a, "dy" + name)
        d = given if given is not None else cand[0][1]
        print(name, "mejores corrimientos (corr, px):", [(round(c, 2), s) for c, s in cand[:1] + [x for x in cand if abs(x[1] - cand[0][1]) > 40][:2]], "-> uso", d)
        W = Image.new("L", (l.width + r.width + 6, H + 260), 128)
        W.paste(l, (0, 130)); W.paste(r, (l.width + 6, 130 + d))
        dr = ImageDraw.Draw(W); dr.line([(l.width + 3, 0), (l.width + 3, W.height)], fill=0, width=3)
        W.save(a.out / f"join_{name}.png")
        for i in range(4):
            y = 100 + i * (H // 4); W.crop((0, y, W.width, y + H // 4 + 130)).save(a.out / f"join_{name}{i}.jpg", quality=90)

if __name__ == "__main__":
    main()
