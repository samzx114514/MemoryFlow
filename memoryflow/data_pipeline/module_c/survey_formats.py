#!/usr/bin/env python3
"""Inspect exact request/response schemas for SP2 and all 4 harnesses + check outcome files."""
import json
import os
import tarfile
from pathlib import Path

BASE = Path(os.path.expanduser("~/shared"))


def inspect_harness_provider(h: str, bench: str = "rulearena_nba") -> None:
    p = BASE / f"dcc-20261113-harness-trajectories/{bench}/{h}"
    # Check top-level files in bench or h dir
    non_dirs = [x.name for x in p.iterdir() if x.is_file()]
    bench_files = [x.name for x in p.parent.iterdir() if x.is_file()]
    root_files = [x.name for x in p.parent.parent.iterdir() if x.is_file()]
    sample_dir = sorted([x for x in p.iterdir() if x.is_dir()])[0]
    tar_path = sample_dir / "trajectory.tar.gz"
    print(f"\n================ HARNESS: {h} ({bench}/{sample_dir.name}) ================")
    print(f"  root_files={root_files}, bench_files={bench_files}, h_files={non_dirs}")
    with tarfile.open(tar_path, "r:gz") as tf:
        names = sorted(m.name for m in tf.getmembers() if m.isfile())
        reqs = [n for n in names if n.startswith("provider/") and n.endswith(".request.json")]
        resps = [n for n in names if n.startswith("provider/") and n.endswith(".response")]
        other = [n for n in names if not n.startswith("provider/") and "events/event-" not in n]
        print(f"  provider requests={len(reqs)}, responses={len(resps)}, other_files={other[:15]}")
        if reqs:
            last_req = json.loads(tf.extractfile(reqs[-1]).read().decode("utf-8", errors="replace"))
            first_req = json.loads(tf.extractfile(reqs[0]).read().decode("utf-8", errors="replace"))
            print(f"  first_req keys={list(first_req.keys())}")
            print(f"  last_req keys={list(last_req.keys())}")
            if "messages" in last_req:
                msgs = last_req["messages"]
                roles = {}
                for m in msgs:
                    r = m.get("role")
                    roles[r] = roles.get(r, 0) + 1
                print(f"  last_req['messages'] len={len(msgs)}, roles={roles}")
                # Check if messages are strict prefix from req[0] to req[-1]
                print(f"  first_req['messages'] len={len(first_req.get('messages', []))}")
            if "input" in last_req:
                inp = last_req["input"]
                print(f"  last_req['input'] type={type(inp).__name__}, len={len(inp) if isinstance(inp, (list, str)) else 'n/a'}")
                if isinstance(inp, list):
                    types = {}
                    for item in inp:
                        if isinstance(item, dict):
                            k = item.get("type") or item.get("role")
                            types[k] = types.get(k, 0) + 1
                    print(f"    input item types={types}")
                    for ii in [0, 1, 2, -2, -1]:
                        if -len(inp) <= ii < len(inp):
                            print(f"    input[{ii}]: {repr(inp[ii])[:180]}")
        if resps:
            last_resp_raw = tf.extractfile(resps[-1]).read().decode("utf-8", errors="replace")
            meta_name = resps[-1].replace(".response", ".meta.json")
            meta = json.loads(tf.extractfile(meta_name).read().decode("utf-8", errors="replace")) if meta_name in names else {}
            print(f"  last_resp meta={meta}, len={len(last_resp_raw)}, head={last_resp_raw[:240]!r}")
            # Check if response is SSE or JSON
            if last_resp_raw.lstrip().startswith("{"):
                ro = json.loads(last_resp_raw)
                print(f"  last_resp JSON keys={list(ro.keys())}")
                if "choices" in ro:
                    msg = ro["choices"][0].get("message", {})
                    print(f"    choices[0].message keys={list(msg.keys())}, content_len={len(str(msg.get('content') or ''))}, head={str(msg.get('content') or '')[:140]!r}")
            elif "data:" in last_resp_raw[:300]:
                # SSE stream
                data_lines = [ln[5:].strip() for ln in last_resp_raw.splitlines() if ln.startswith("data:") and ln[5:].strip() != "[DONE]"]
                print(f"  last_resp SSE data chunks={len(data_lines)}")
                if data_lines:
                    print(f"    chunk[0]={data_lines[0][:180]}")
                    print(f"    chunk[-1]={data_lines[-1][:180]}")


def inspect_sp2_trace():
    for label, rel in [
        ("SP2-P1-NBA", "sp2-deepseek-phase1-phase2-20261126-28/phase1_deepseek-flash_20261126/nba_train137__deepseek-flash__sp2_closed_mono"),
        ("SP2-P1-CLAUSE", "sp2-deepseek-phase1-phase2-20261126-28/phase1_deepseek-flash_20261126/clause_train180__deepseek-flash__sp2_closed_mono"),
        ("SP2-P1-FIN", "sp2-deepseek-phase1-phase2-20261126-28/phase1_deepseek-flash_20261126/fin_train240__deepseek-flash__sp2_closed_mono"),
        ("SP2-P2-NBA", "sp2-deepseek-phase1-phase2-20261126-28/phase2_deepseek-flash_20261128/nba_train137__deepseek-flash__sp2_closed_mono"),
        ("SP2-Qwen3-NBA", "sp2-qwen3-32b-nba-216-20261207/nba_test43__Qwen3-32B__M00_Base"),
    ]:
        p = BASE / rel
        print(f"\n================ {label} ================")
        att0 = p / "inference/attempts/0000"
        tlines = [json.loads(ln) for ln in (att0 / "trace.jsonl").read_text().splitlines() if ln.strip()]
        custom_types = {}
        for tl in tlines:
            if tl.get("kind") == "custom":
                d = tl.get("data", {})
                et = d.get("type") or d.get("event") or str(list(d.keys())[:3])
                custom_types[et] = custom_types.get(et, 0) + 1
        print(f"  0000 trace custom event types: {custom_types}")
        # Show first 2 custom events of each type
        seen = set()
        for tl in tlines:
            if tl.get("kind") == "custom":
                d = tl.get("data", {})
                et = d.get("type") or d.get("event") or str(list(d.keys())[:3])
                if et not in seen:
                    seen.add(et)
                    print(f"    sample custom[{et}]: keys={list(d.keys())[:12]}, preview={repr(d)[:240]}")

        # Check distribution of message counts across first 20 attempts
        msg_lens = []
        del_lens = []
        for att in sorted((p / "inference/attempts").iterdir())[:25]:
            sf = att / "state.json"
            if sf.exists():
                st = json.loads(sf.read_text())
                msg_lens.append(len(st.get("messages", [])))
                del_lens.append(len(st.get("delegations", [])))
        print(f"  first 25 attempts state.json msg_lens={msg_lens[:15]} (min={min(msg_lens)}, max={max(msg_lens)})")


def main():
    for h in ["codex", "mini-swe-agent", "opencode", "openhands-sdk"]:
        inspect_harness_provider(h, "rulearena_nba")
    inspect_sp2_trace()


if __name__ == "__main__":
    main()
