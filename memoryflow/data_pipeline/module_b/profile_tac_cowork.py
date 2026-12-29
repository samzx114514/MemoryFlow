#!/usr/bin/env python3
"""Check office cowork TAC trajectories without the false-positive <noscript> JS filter."""
import gzip
import json
from collections import Counter
from pathlib import Path

TAC_DIR = Path(r"f:\AntigravityProject\MemoryFlow\module_b_pipeline\raw_data\theagentcompany")
res_dir = TAC_DIR / "results"
traj_dir = TAC_DIR / "trajectories"

rows = []
for tf in sorted(traj_dir.glob("*.json.gz")):
    core = tf.name[len("traj_"):-len(".json.gz")]
    rf = res_dir / f"eval_{core}.json"
    if not rf.exists():
        continue
    robj = json.loads(rf.read_text(encoding="utf-8"))
    fs = robj.get("final_score") or {}
    total, res = fs.get("total", 0), fs.get("result", 0)
    if not (total > 0 and res < total):
        continue
    events = json.loads(gzip.open(tf, "rt", encoding="utf-8").read())
    if not isinstance(events, list):
        continue
    has_img = False
    n_calls = 0
    sub_th = 0
    fin_len = 0
    non_br = 0
    br = 0
    chars = 0
    fin_preview = ""
    for e in events:
        src = e.get("source")
        act = e.get("action")
        obs = e.get("observation")
        args = e.get("args") or {}
        content = str(e.get("content") or "")
        if "data:image/" in content or (isinstance(e.get("extras"), dict) and "screenshot" in e["extras"]):
            has_img = True
        if src == "agent" and act:
            n_calls += 1
            th = str(args.get("thought") or "").strip()
            if act == "finish":
                ft = str(args.get("final_thought") or args.get("message") or e.get("message") or "").strip()
                fin_len = len(ft)
                fin_preview = ft[:110].replace("\n", " ")
            if len(th) >= 80:
                sub_th += 1
            chars += len(th)
        elif obs:
            if obs == "browse":
                br += 1
            else:
                non_br += 1
            chars += min(len(content), 3500)
    dom = core.split("-")[0]
    if not has_img and 10 <= n_calls <= 55 and sub_th >= 6 and chars <= 115000 and non_br >= 3:
        rows.append({
            "task": core.replace("-image", ""),
            "dom": dom,
            "score": f"{res}/{total}",
            "res": res,
            "calls": n_calls,
            "th": sub_th,
            "fin": fin_len,
            "non_br": non_br,
            "br": br,
            "chars": chars,
            "prev": fin_preview,
        })

print(f"Clean text TAC cowork candidates: {len(rows)}")
print("By domain:", Counter(r["dom"] for r in rows))
# Prioritize office cowork (finance, hr, pm, admin, ds, qa, bm, research) + a few sde
for r in sorted(rows, key=lambda x: (x["dom"] in ("sde", "example"), - (x["res"] > 0), x["br"], x["calls"])):
    print(
        f"  {r['task']:45s} [{r['dom']:7s}] sc={r['score']:4s} c={r['calls']:2d} "
        f"th={r['th']:2d} nbr={r['non_br']:2d} br={r['br']:2d} ch={r['chars']:6d} | {r['prev'][:65]}"
    )
