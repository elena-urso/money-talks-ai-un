#!/usr/bin/env python3
"""Build docs/macroarguments_3d_k4.html, the 3D view shown at the end of docs/pipeline-map.html.

It is cut from the 3D view that phase 04C wrote for the reference clustering (final/macroarguments_3d.html,
levels k = 4, 5, 6 with a switch): only the k = 4 traces are kept and the switch is removed. Coordinates, groups,
names and hover texts are copied unchanged; nothing is recomputed. The plotting library stays inline, so the
page works offline.

  .venv/bin/python tools/build_map_3d.py [--clustering <clustering folder>]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = (ROOT / "runs" / "ffs-v3.1-e0f0c71fcdae88" / "03" / "validation_v4_08b695f85aeb" / "verification" / "r2"
             / "clustering_d567dcae8b56")
OUT = ROOT / "docs" / "macroarguments_3d_k4.html"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clustering", default=str(REFERENCE))
    args = ap.parse_args(argv)
    src = Path(args.clustering) / "final" / "macroarguments_3d.html"
    html = src.read_text(encoding="utf-8")
    call = re.search(r'Plotly\.newPlot\(\s*"macroarguments-3d",\s*', html)
    dec = json.JSONDecoder()
    data, i = dec.raw_decode(html, call.end())
    i = html.index(",", i) + 1
    layout, j = dec.raw_decode(html, len(html[:i]) + len(html[i:]) - len(html[i:].lstrip()))
    k4 = [t for t in data if t.get("visible") is True]
    if len(k4) != 4 or not all(t["name"].startswith(f"M0{n + 1}") for n, t in enumerate(k4)):
        raise SystemExit(f"expected the 4 visible k = 4 traces first, got {[t['name'] for t in k4]}")
    layout.pop("updatemenus", None)
    layout["margin"] = {"l": 0, "r": 0, "t": 92, "b": 0}
    layout["height"] = 690
    out = html[:call.end()] + json.dumps(k4) + "," + json.dumps(layout) + html[j:]
    OUT.write_text(out, encoding="utf-8")
    print(json.dumps({"source": str(src.relative_to(ROOT)), "output": str(OUT.relative_to(ROOT)),
                      "traces": [t["name"] for t in k4], "points": sum(len(t["x"]) for t in k4)}))


if __name__ == "__main__":
    main()
