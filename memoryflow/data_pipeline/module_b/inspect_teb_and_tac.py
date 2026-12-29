#!/usr/bin/env python3
"""Inspect TAC result JSON structure, download candidate failed TAC trajectories, and inspect TrajErrBench annotation stats."""
import gzip
import json
import re
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

RAW_DIR = Path(r"f:\AntigravityProject\MemoryFlow\module_b_pipeline\raw_data")
TEB_ZIP = RAW_DIR / "TrajDebug-main.zip"
TAC_DIR = RAW_DIR / "theagentcompany"
TAC_RUN = "20250510_OpenHands-0.28.1-sonnet-20250219"
TAC_BASE_RAW = f"https://raw.githubusercontent.com/TheAgentCompany/experiments/main/evaluation/1.0.0/{TAC_RUN}"


def inspect_teb_annotations():
    print("=== TRAJERRBENCH ANNOTATION BREAKDOWN ===")
    with zipfile.ZipFile(TEB_ZIP) as zf:
        for sub in ("swebenchpro", "tau2bench"):
            files = sorted(
                n for n in zf.namelist()
                if f"data/trajerrbench/en/{sub}/" in n and n.endswith(".json")
            )
            types = Counter()
            lens = []
            for f in files:
                d = json.loads(zf.read(f).decode("utf-8"))
                ann = d.get("metadata", {}).get("annotation", {}) or {}
                types[str(ann.get("critical_error_type"))] += 1
                msgs = d.get("messages", [])
                n_asst = sum(1 for m in msgs if m.get("role") == "assistant")
                tot_c = sum(len(str(m.get("content") or "")) for m in msgs)
                lens.append((n_asst, tot_c, ann.get("critical_error_step"), ann.get("critical_error_type"), f.split("/")[-1]))
            print(f"\n[{sub}] N={len(files)}, error_types={types.most_common(15)}")
            if sub == "swebenchpro":
                lens.sort(key=lambda x: x[1])
                print("  25 smallest swebenchpro by total chars:")
                for x in lens[:25]:
                    print(f"    asst={x[0]:2d} chars={x[1]:7d} cstep={str(x[2]):3s} type={str(x[3]):28s} {x[4][:55]}")


def fetch_url(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def process_tac():
    print("\n=== THEAGENTCOMPANY RESULTS & TRAJECTORY DOWNLOAD ===")
    res_dir = TAC_DIR / "results"
    res_files = sorted(res_dir.glob("*.json"))
    sample = json.loads(res_files[0].read_text(encoding="utf-8"))
    print("Sample result file:", res_files[0].name)
    print("Sample result JSON:", json.dumps(sample, indent=2)[:800])

    # Inspect screenshots list again
    scr_html = fetch_url(
        f"https://github.com/TheAgentCompany/experiments/tree/main/evaluation/1.0.0/{TAC_RUN}/screenshots"
    ).decode("utf-8", errors="ignore")
    scr_tasks = set(re.findall(r'screenshots/([a-zA-Z0-9._-]+)"', scr_html))

    # Inspect trajectories list
    traj_html = fetch_url(
        f"https://github.com/TheAgentCompany/experiments/tree/main/evaluation/1.0.0/{TAC_RUN}/trajectories"
    ).decode("utf-8", errors="ignore")
    traj_files = sorted(set(re.findall(r'trajectories/([a-zA-Z0-9._-]+\.json(?:\.gz)?)"', traj_html)))

    failed = []
    passed = 0
    for rf in res_files:
        obj = json.loads(rf.read_text(encoding="utf-8"))
        # Determine score
        score_obj = obj.get("final_score") or obj.get("final_result") or {}
        if isinstance(score_obj, dict) and "total" in score_obj:
            total = score_obj.get("total", 0)
            res = score_obj.get("result", 0)
        else:
            cps = obj.get("checkpoints", [])
            total = sum(c.get("total", 0) for c in cps)
            res = sum(c.get("result", 0) for c in cps)
        if total > 0 and res < total:
            # Map eval_X.json -> traj_X.json.gz
            stem = rf.stem  # e.g. eval_admin-arrange-meeting-rooms-image
            core = stem[5:] if stem.startswith("eval_") else stem
            tname = f"traj_{core}.json.gz"
            if tname not in traj_files:
                # fallback match
                matches = [t for t in traj_files if core in t]
                tname = matches[0] if matches else None
            has_scr = any(core.replace("-image", "") in s or s in core for s in scr_tasks)
            cps = obj.get("checkpoints", [])
            n_pass = sum(1 for c in cps if c.get("total", 0) > 0 and c.get("result", 0) >= c.get("total", 0))
            n_fail = sum(1 for c in cps if c.get("result", 0) < c.get("total", 0))
            failed.append({
                "result_file": rf.name,
                "task_core": core.replace("-image", ""),
                "traj_file": tname,
                "score": res,
                "total": total,
                "n_pass": n_pass,
                "n_fail": n_fail,
                "has_scr_dir": has_scr,
            })
        elif total > 0:
            passed += 1

    print(f"Total results={len(res_files)}, passed={passed}, failed={len(failed)}")
    no_scr = [x for x in failed if not x["has_scr_dir"]]
    partial = [x for x in failed if x["n_pass"] > 0]
    print(f"Failed w/o screenshots dir: {len(no_scr)}; failed w/ partial progress (>=1 passed cp): {len(partial)}")

    # Download non-screenshot failed first, plus partial-progress non-GUI office tasks (admin/finance/hr/pm/ds/research/sde)
    # Because even tasks with a screenshots folder might have only 0-2 screenshots if the agent mostly used bash/python/files!
    prioritized = sorted(
        [x for x in failed if x["traj_file"]],
        key=lambda x: (
            x["has_scr_dir"],
            -(x["n_pass"] > 0),
            # prefer cowork office domains over pure sde
            x["task_core"].startswith("sde-"),
            -x["n_pass"],
            x["task_core"],
        )
    )
    to_dl = prioritized[:65]
    traj_dir = TAC_DIR / "trajectories"
    traj_dir.mkdir(exist_ok=True)

    def dl_one(item):
        fname = item["traj_file"]
        dest = traj_dir / fname
        if dest.exists() and dest.stat().st_size > 100:
            return item, dest.stat().st_size
        data = fetch_url(f"{TAC_BASE_RAW}/trajectories/{fname}", timeout=40)
        dest.write_bytes(data)
        return item, len(data)

    downloaded = []
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(dl_one, it) for it in to_dl]
        for fut in as_completed(futs):
            try:
                it, sz = fut.result()
                downloaded.append((it, sz))
            except Exception as e:
                print("  dl err:", e)
    print(f"Downloaded {len(downloaded)} TAC trajectories.")

    # Analyze downloaded TAC trajectories: count browser/screenshot actions vs bash/file/text actions!
    pure_text = []
    for it, sz in sorted(downloaded, key=lambda x: x[0]["task_core"]):
        p = traj_dir / it["traj_file"]
        try:
            events = json.loads(gzip.open(p, "rt", encoding="utf-8").read())
        except Exception as e:
            continue
        if not isinstance(events, list):
            continue
        acts = Counter(e.get("action") for e in events if e.get("action"))
        obs = Counter(e.get("observation") for e in events if e.get("observation"))
        browse_cnt = acts.get("browse", 0) + acts.get("browse_interactive", 0) + obs.get("browse", 0)
        agent_msgs = [e for e in events if e.get("source") == "agent"]
        # check total text size excluding base64 images
        txt_chars = 0
        has_img = False
        for e in events:
            s = str(e.get("content") or "") + str(e.get("message") or "")
            if "data:image/" in s or "screenshot" in (e.get("extras") or {}):
                has_img = True
            txt_chars += len(s)
        pure_text.append({
            "task": it["task_core"],
            "score": f"{it['score']}/{it['total']}",
            "n_events": len(events),
            "n_agent": len(agent_msgs),
            "browse_cnt": browse_cnt,
            "has_img": has_img,
            "txt_chars": txt_chars,
            "top_acts": acts.most_common(4),
        })

    clean_text = [x for x in pure_text if x["browse_cnt"] == 0 and not x["has_img"]]
    low_browse = [x for x in pure_text if x["browse_cnt"] <= 2]
    print(f"\nTAC pure-text (0 browse, 0 img): {len(clean_text)}; low-browse (<=2): {len(low_browse)} / {len(pure_text)}")
    for x in sorted(pure_text, key=lambda r: (r["browse_cnt"], r["n_agent"]))[:40]:
        print(
            f"  {x['task']:46s} score={x['score']:5s} agt={x['n_agent']:3d} "
            f"browse={x['browse_cnt']:2d} img={str(x['has_img'])[0]} chars={x['txt_chars']:7d} acts={x['top_acts']}"
        )


if __name__ == "__main__":
    inspect_teb_annotations()
    process_tac()
