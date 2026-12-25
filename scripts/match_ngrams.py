#!/usr/bin/env python3
"""Busca frases latinas en textos locales tolerando grafía medieval y errores de OCR.

Uso:
  python3 -I scripts/match_ngrams.py consultas.txt corpus1.txt corpus2.txt ... [--top 3]

consultas.txt: una frase por línea, "ID<TAB>frase". Las líneas con # se ignoran.
La cobertura es la fracción de 5-gramas de letras de la frase presentes en una ventana
del tamaño de la frase. Orientativo: <0.45 ruido, 0.45-0.70 mirar, >0.70 paralelo real.
Una cobertura alta prueba que el pasaje coincide, no que la obra sea la misma.
"""
import argparse
import re
import unicodedata
from bisect import bisect_right
from pathlib import Path

N = 5
RULES = [("ſ", "s"), ("æ", "e"), ("œ", "e"), ("&", "et"), ("ae", "e"), ("oe", "e"), ("j", "i"), ("y", "i"),
         ("v", "u"), ("w", "u"), ("ph", "f"), ("th", "t"), ("ch", "c"), ("mpn", "mn"), ("mpt", "mt"),
         ("inm", "imm"), ("k", "c"), ("ti", "ci"), ("h", "")]


def norm(s):
    s = unicodedata.normalize("NFKD", s.lower().replace("ſ", "s"))
    s = "".join(c for c in s if not unicodedata.combining(c))
    for a, b in RULES:
        s = s.replace(a, b)
    return re.sub(r"(.)\1+", r"\1", re.sub(r"[^a-z]", "", s))


def load(path):
    """Texto normalizado sin espacios + mapa de posiciones hacia las líneas originales."""
    lines = path.read_text(errors="replace").splitlines()
    parts, starts, pos = [], [], 0
    for ln in lines:
        n = norm(ln.rstrip("-¬ "))
        starts.append(pos)
        parts.append(n)
        pos += len(n)
    return lines, "".join(parts), starts


def search(q, text, top):
    q = norm(q)
    grams = sorted({q[i:i + N] for i in range(len(q) - N + 1)})
    hits = []
    for gi, g in enumerate(grams):
        p = text.find(g)
        while p >= 0:
            hits.append((p, gi))
            p = text.find(g, p + 1)
    hits.sort()
    win, best, count, distinct, j = int(len(q) * 1.4), [], {}, 0, 0
    for p, gi in hits:
        count[gi] = count.get(gi, 0) + 1
        distinct += count[gi] == 1
        while hits[j][0] < p - win:
            k = hits[j][1]
            count[k] -= 1
            distinct -= count[k] == 0
            j += 1
        best.append((distinct / max(len(grams), 1), hits[j][0]))
    out = []
    for sc, p in sorted(best, reverse=True):
        if all(abs(p - o[1]) > win for o in out):
            out.append((sc, p))
        if len(out) == top:
            break
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("queries", type=Path)
    ap.add_argument("corpus", nargs="+", type=Path)
    ap.add_argument("--top", type=int, default=2)
    ap.add_argument("--min", type=float, default=0.45)
    ap.add_argument("--context", type=int, default=3)
    a = ap.parse_args()
    qs = [ln.split("\t", 1) for ln in a.queries.read_text().splitlines() if ln.strip() and ln[0] != "#"]
    for path in a.corpus:
        lines, text, starts = load(path)
        print(f"\n=== {path.name}  ({len(text):,} letras)")
        for qid, q in qs:
            res = search(q, text, a.top)
            print(f"  {qid}: " + (", ".join(f"{s:.2f}" for s, _ in res) or "0"))
            for s, p in res:
                if s >= a.min:
                    i = bisect_right(starts, p) - 1
                    seg = " / ".join(x.strip() for x in lines[max(0, i - 1):i + a.context + 1] if x.strip())
                    print(f"     [{s:.2f}] línea {i+1}: {seg[:420]}")


if __name__ == "__main__":
    main()
