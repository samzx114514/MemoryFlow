#!/usr/bin/env python3
"""Download remaining partial-failure TAC trajectories and profile all 4 Module B candidate pools."""
import gzip
import json
import re
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

RAW = Path(r"f:\AntigravityProject\MemoryFlow\module_b_pipeline\raw_data")
TE_ZIP = Path(r"F:\CodexProject\MemoryFlow-research\outputs\MemoryFlow_备用实验_20261119\data\traceelephant_data\source.zip")
TEB_ZIP = RAW / "TrajDebug-main.zip"
TAC_DIR = RAW / "theagentcompany"
TAC_RUN = "20250510_OpenHands-0.28.1-sonnet-20250219"
TAC_BASE_RAW = f"https://raw.githubusercontent.com/TheAgentCompany/experiments/main/evaluation/1.0.0/{TAC_RUN}"


def fetch_url(url: str, timeout: int = 35) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def download_more_tac():
    res_dir = TAC_DIR / "results"
    traj_dir = TAC_DIR / "trajectories"
    traj_dir.mkdir(exist_ok=True)
    # Find all partial-failure tasks not yet downloaded
    to_dl = []
    for rf in sorted(res_dir.glob("*.json")):
        obj = json.loads(rf.read_text(encoding="utf-8"))
        fs = obj.get("final_score") or {}
        total = fs.get("total", 0)
        res = fs.get("result", 0)
        if total > 0 and 0 < res < total:
            core = rf.stem[5:] if rf.stem.startswith("eval_") else rf.stem
            fname = f"traj_{core}.json.gz"
            if not (traj_dir / fname).exists():
                to_dl.append(fname)
    print(f"Downloading {len(to_dl)} additional partial-failure TAC trajectories...")
    ok = 0
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(fetch_url, f"{TAC_BASE_RAW}/trajectories/{fn}"): fn for fn in to_dl}
        for fut in as_completed(futs):
            fn = futs[fut]
            try:
                (traj_dir / fn).write_bytes(fut.result())
                ok += 1
            except Exception as e:
                print(f"  skip {fn}: {e}")
    print(f"Downloaded {ok} more TAC trajectories. Total in dir: {len(list(traj_dir.glob('*.json.gz')))}")


def profile_tac():
    print("\n=== PROFILE B3: THEAGENTCOMPANY ===")
    res_dir = TAC_DIR / "results"
    traj_dir = TAC_DIR / "trajectories"
    cands = []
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

        # Count meaningful agent steps (thoughts + finish) and observations
        has_img = False
        js_err_cnt = 0
        non_browse_obs = 0
        browse_obs = 0
        substantive_thoughts = 0
        total_clean_chars = 0
        has_finish_msg = False
        n_calls = 0
        for e in events:
            src = e.get("source")
            act = e.get("action")
            obs = e.get("observation")
            args = e.get("args") or {}
            content = str(e.get("content") or "")
            if "data:image/" in content or (isinstance(e.get("extras"), dict) and "screenshot" in e["extras"]):
                has_img = True
            if "requires JavaScript" in content:
                js_err_cnt += 1
            if src == "agent" and act:
                n_calls += 1
                th = str(args.get("thought") or "").strip()
                if act == "finish":
                    ft = str(args.get("final_thought") or args.get("message") or e.get("message") or "").strip()
                    if len(ft) >= 60:
                        has_finish_msg = True
                        substantive_thoughts += 1
                if len(th) >= 80:
                    substantive_thoughts += 1
                total_clean_chars += len(th)
            elif obs:
                if obs == "browse":
                    browse_obs += 1
                else:
                    non_browse_obs += 1
                total_clean_chars += min(len(content), 4000)

        domain = core.split("-")[0]
        cands.append({
            "task": core.replace("-image", ""),
            "domain": domain,
            "score": f"{res}/{total}",
            "n_calls": n_calls,
            "sub_th": substantive_thoughts,
            "finish": has_finish_msg,
            "non_br": non_browse_obs,
            "br": browse_obs,
            "js_err": js_err_cnt,
            "img": has_img,
            "chars": total_clean_chars,
        })

    # Clean cowork: no images, js_err <= 2, non_browse_obs >= 4, n_calls 8..60, substantive_thoughts >= 5, chars <= 140k
    good = [
        c for c in cands
        if not c["img"]
        and c["js_err"] <= 2
        and c["non_br"] >= 3
        and 8 <= c["n_calls"] <= 60
        and c["sub_th"] >= 5
        and c["chars"] <= 140000
    ]
    print(f"Total analyzed TAC={len(cands)}, high-quality clean text cowork candidates={len(good)}")
    print("By domain:", Counter(c["domain"] for c in good))
    for c in sorted(good, key=lambda x: (x["br"], -x["non_br"], x["n_calls"]))[:35]:
        print(
            f"  {c['task']:46s} [{c['domain']:8s}] sc={c['score']:4s} calls={c['n_calls']:2d} "
            f"th={c['sub_th']:2d} fin={str(c['finish'])[0]} non_br={c['non_br']:2d} br={c['br']:2d} "
            f"js={c['js_err']} ch={c['chars']:6d}"
        )


def profile_traceelephant_monotonic():
    print("\n=== PROFILE B1a: TRACEELEPHANT MONOTONICITY ===")
    with zipfile.ZipFile(TE_ZIP) as zf:
        meta_files = sorted(
            n for n in zf.namelist()
            if n.startswith("data/swe-agent-runs-swe-bench/") and n.endswith("/trace_metadata.json")
        )
        mono_cnt = 0
        for mf in meta_files:
            tdir = mf.rsplit("/", 1)[0]
            sr = json.loads(zf.read(f"{tdir}/step_records.json").decode("utf-8"))
            is_mono = True
            prev_len = 0
            for s in sr:
                msgs = s.get("input", {}).get("messages", [])
                if len(msgs) < prev_len:
                    is_mono = False
                    break
                prev_len = len(msgs)
            if is_mono:
                mono_cnt += 1
            else:
                print(f"  NON-MONOTONIC: {tdir.split('/')[-1]} (steps={len(sr)})")
        print(f"Monotonic message prefix in SWE-Agent: {mono_cnt}/{len(meta_files)}")


if __name__ == "__main__":
    download_more_tac()
    profile_tac()
    profile_traceelephant_monotonic()
