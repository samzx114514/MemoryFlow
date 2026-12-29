#!/usr/bin/env python3
"""
1) Survey TrajErrBench (swebenchpro + tau2bench) inside TrajDebug-main.zip.
2) Probe & download pure-text failed cowork trajectories from TheAgentCompany/experiments.
"""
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
TAC_DIR.mkdir(parents=True, exist_ok=True)

TAC_RUN = "20250510_OpenHands-0.28.1-sonnet-20250219"
TAC_BASE_RAW = f"https://raw.githubusercontent.com/TheAgentCompany/experiments/main/evaluation/1.0.0/{TAC_RUN}"


def survey_teb():
    print("=== SURVEY TRAJERRBENCH ===")
    with zipfile.ZipFile(TEB_ZIP) as zf:
        for sub in ("swebenchpro", "tau2bench"):
            files = sorted(
                n for n in zf.namelist()
                if f"data/trajerrbench/en/{sub}/" in n and n.endswith(".json")
            )
            err_types = Counter()
            asst_counts = []
            char_counts = []
            sample_meta = None
            good_candidates = 0
            for f in files:
                d = json.loads(zf.read(f).decode("utf-8"))
                meta = d.get("metadata", {})
                if sample_meta is None:
                    sample_meta = meta
                msgs = d.get("messages", [])
                n_asst = sum(1 for m in msgs if m.get("role") == "assistant")
                total_chars = sum(len(str(m.get("content") or "")) for m in msgs)
                asst_counts.append(n_asst)
                char_counts.append(total_chars)
                et = str(meta.get("critical_error_type") or meta.get("error_type") or "unknown")
                err_types[et] += 1
                if sub == "swebenchpro" and 10 <= n_asst <= 65 and total_chars <= 130000:
                    good_candidates += 1
                elif sub == "tau2bench" and 10 <= n_asst <= 50 and total_chars <= 100000:
                    good_candidates += 1
            print(f"\n[{sub}] total={len(files)}, good_window={good_candidates}")
            print("  sample metadata:", json.dumps(sample_meta, ensure_ascii=False)[:600])
            print(f"  asst turns: min={min(asst_counts)}, median={sorted(asst_counts)[len(asst_counts)//2]}, max={max(asst_counts)}")
            print(f"  total chars: min={min(char_counts)}, median={sorted(char_counts)[len(char_counts)//2]}, max={max(char_counts)}")
            print("  error types top 12:", err_types.most_common(12))


def fetch_url(url: str, timeout: int = 25) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def download_tac():
    print(f"\n=== DOWNLOAD THEAGENTCOMPANY ({TAC_RUN}) ===")
    # Get task list from GitHub tree HTML for results/ and screenshots/
    res_html = fetch_url(
        f"https://github.com/TheAgentCompany/experiments/tree/main/evaluation/1.0.0/{TAC_RUN}/results"
    ).decode("utf-8", errors="ignore")
    # Extract json filenames from results/
    res_files = sorted(set(re.findall(r'results/([a-zA-Z0-9._-]+\.json)"', res_html)))
    if not res_files:
        res_files = sorted(set(re.findall(r'([a-z0-9]+-[a-z0-9_-]+\.json)', res_html)))
    print(f"  Found {len(res_files)} result files in HTML")

    # Also check screenshots dir to know which tasks used browser screenshots
    try:
        scr_html = fetch_url(
            f"https://github.com/TheAgentCompany/experiments/tree/main/evaluation/1.0.0/{TAC_RUN}/screenshots"
        ).decode("utf-8", errors="ignore")
        scr_tasks = set(re.findall(r'screenshots/([a-zA-Z0-9._-]+)"', scr_html))
    except Exception as e:
        print(f"  Could not list screenshots: {e}")
        scr_tasks = set()
    print(f"  Found {len(scr_tasks)} tasks with screenshots folder")

    # Download all result json files (tiny, ~1KB each) in parallel
    res_dir = TAC_DIR / "results"
    res_dir.mkdir(exist_ok=True)

    def dl_res(fname):
        dest = res_dir / fname
        if dest.exists():
            return fname, json.loads(dest.read_text(encoding="utf-8"))
        data = fetch_url(f"{TAC_BASE_RAW}/results/{fname}", timeout=20)
        dest.write_bytes(data)
        return fname, json.loads(data.decode("utf-8"))

    results = {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(dl_res, fn) for fn in res_files]
        for fut in as_completed(futs):
            try:
                fn, obj = fut.result()
                results[fn[:-5]] = obj
            except Exception as e:
                pass
    print(f"  Downloaded {len(results)} result JSONs")

    # Identify failed tasks, especially partial failures (passed >=1 checkpoint, failed >=1)
    # and prefer non-GUI / non-screenshot tasks (office cowork: admin, finance, hr, pm, research, ds, sde)
    failed_candidates = []
    for task_id, obj in sorted(results.items()):
        fr = obj.get("final_result", {})
        total = fr.get("total", 0)
        res_score = fr.get("result", 0)
        if total > 0 and res_score < total:
            has_scr = task_id in scr_tasks
            cps = obj.get("checkpoints", [])
            failed_cps = [c for c in cps if c.get("result", 0) < c.get("total", 0)]
            passed_cps = [c for c in cps if c.get("result", 0) >= c.get("total", 0) and c.get("total", 0) > 0]
            failed_candidates.append({
                "task_id": task_id,
                "score": res_score,
                "total": total,
                "n_passed": len(passed_cps),
                "n_failed": len(failed_cps),
                "has_screenshots": has_scr,
            })

    no_scr_failed = [x for x in failed_candidates if not x["has_screenshots"]]
    print(f"  Total failed tasks: {len(failed_candidates)}; without screenshots: {len(no_scr_failed)}")
    # Sort: prioritize non-screenshot tasks with partial progress (n_passed >= 1), then other non-screenshot failed, then screenshot failed
    # Wait: even tasks with screenshots folder might only have 1-2 screenshots or be mostly bash/files!
    # Let's download up to 50 non-screenshot failed trajectories (plus top 15 partial-progress ones if < 50)
    prioritized = sorted(
        failed_candidates,
        key=lambda x: (x["has_screenshots"], -(x["n_passed"] > 0), -x["n_passed"], x["task_id"])
    )
    to_dl = prioritized[:55]
    print(f"  Downloading {len(to_dl)} candidate .json.gz trajectories...")
    traj_dir = TAC_DIR / "trajectories"
    traj_dir.mkdir(exist_ok=True)

    def dl_traj(task_id):
        # Try .json.gz (note filename convention in TAC: eval_<task>-image.json.gz or <task>.json.gz)
        dest = traj_dir / f"{task_id}.json.gz"
        if dest.exists():
            return task_id, dest.stat().st_size
        for cand_name in [f"{task_id}.json.gz", f"traj_{task_id}.json.gz"]:
            try:
                data = fetch_url(f"{TAC_BASE_RAW}/trajectories/{cand_name}", timeout=30)
                dest.write_bytes(data)
                return task_id, len(data)
            except Exception:
                continue
        return task_id, -1

    # First check trajectories directory HTML to know exact filename pattern!
    traj_html = fetch_url(
        f"https://github.com/TheAgentCompany/experiments/tree/main/evaluation/1.0.0/{TAC_RUN}/trajectories"
    ).decode("utf-8", errors="ignore")
    traj_files = sorted(set(re.findall(r'trajectories/([a-zA-Z0-9._-]+\.json(?:\.gz)?)"', traj_html)))
    print(f"  Trajectory files in HTML: {len(traj_files)}, sample: {traj_files[:5]}")

    # Map task_id -> exact traj filename
    tmap = {}
    for tf in traj_files:
        for cand in failed_candidates:
            tid = cand["task_id"]
            # result filename is often eval_admin-collect-requests-image.json or admin-collect-requests.json
            core = tid.replace("eval_", "").replace("-image", "")
            if core in tf:
                tmap[tid] = tf

    print(f"  Matched {len(tmap)} failed tasks to trajectory files")
    dl_list = [(c["task_id"], tmap[c["task_id"]]) for c in prioritized if c["task_id"] in tmap][:55]

    def dl_exact(pair):
        tid, fname = pair
        dest = traj_dir / fname
        if dest.exists():
            return tid, fname, dest.stat().st_size
        data = fetch_url(f"{TAC_BASE_RAW}/trajectories/{fname}", timeout=35)
        dest.write_bytes(data)
        return tid, fname, len(data)

    ok_cnt = 0
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(dl_exact, p) for p in dl_list]
        for fut in as_completed(futs):
            try:
                tid, fname, sz = fut.result()
                ok_cnt += 1
            except Exception as e:
                print(f"    dl err: {e}")
    print(f"  Successfully downloaded {ok_cnt} TAC trajectories!")

    # Inspect one downloaded trajectory to understand OpenHands event format
    sample_files = sorted(traj_dir.glob("*.json*"))
    if sample_files:
        sf = sample_files[0]
        raw = gzip.open(sf, "rt", encoding="utf-8").read() if sf.name.endswith(".gz") else sf.read_text(encoding="utf-8")
        obj = json.loads(raw)
        print(f"  Sample TAC traj {sf.name}: type={type(obj).__name__}, len={len(obj)}")
        if isinstance(obj, list) and obj:
            actions = Counter(e.get("action") or e.get("observation") or e.get("source") for e in obj if isinstance(e, dict))
            print("  Event action/obs counts:", actions.most_common(12))
            print("  Event[0] keys:", list(obj[0].keys()))
            for e in obj[:8]:
                if isinstance(e, dict):
                    print(f"    id={e.get('id')} src={e.get('source')} act={e.get('action')} obs={e.get('observation')} msg={str(e.get('message',''))[:90]}")


if __name__ == "__main__":
    survey_teb()
    download_tac()
