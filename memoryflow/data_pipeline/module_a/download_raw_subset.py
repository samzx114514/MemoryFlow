#!/usr/bin/env python3
"""Download ONLY the selected 115 WideSearch raw trajectory files + index/eval metadata (read-only on 244)."""
import subprocess
import tarfile
import tempfile
from pathlib import Path

BASE_REMOTE = "/data/pkuiti/shared/WideSearch_Qwen2.5-7B_HarnessRL_20261215T163511Z"
RAW_DIR = Path(r"f:\AntigravityProject\MemoryFlow\module_a_pipeline\widesearch_100\raw_samples")
RAW_DIR.mkdir(parents=True, exist_ok=True)

TASK_IDS = [
    "ws_en_002","ws_en_003","ws_en_004","ws_en_005","ws_en_006","ws_en_007","ws_en_009","ws_en_010",
    "ws_en_011","ws_en_013","ws_en_014","ws_en_016","ws_en_017","ws_en_018","ws_en_020","ws_en_021",
    "ws_en_022","ws_en_023","ws_en_026","ws_en_027","ws_en_029","ws_en_030","ws_en_031","ws_en_032",
    "ws_en_034","ws_en_035","ws_en_037","ws_en_039","ws_en_041","ws_en_043","ws_en_045","ws_en_047",
    "ws_en_048","ws_en_049","ws_en_052","ws_en_053","ws_en_054","ws_en_056","ws_en_058","ws_en_060",
    "ws_en_062","ws_en_063","ws_en_065","ws_en_066","ws_en_067","ws_en_069","ws_en_071","ws_en_072",
    "ws_en_075","ws_en_076","ws_en_079","ws_en_087","ws_en_089","ws_en_090","ws_en_093",
    "ws_zh_001","ws_zh_002","ws_zh_003","ws_zh_005","ws_zh_006","ws_zh_007","ws_zh_008","ws_zh_010",
    "ws_zh_011","ws_zh_013","ws_zh_014","ws_zh_015","ws_zh_017","ws_zh_018","ws_zh_020","ws_zh_023",
    "ws_zh_025","ws_zh_026","ws_zh_028","ws_zh_031","ws_zh_032","ws_zh_033","ws_zh_034","ws_zh_036",
    "ws_zh_037","ws_zh_038","ws_zh_040","ws_zh_042","ws_zh_043","ws_zh_044","ws_zh_045","ws_zh_048",
    "ws_zh_049","ws_zh_052","ws_zh_053","ws_zh_054","ws_zh_055","ws_zh_056","ws_zh_057","ws_zh_058",
    "ws_zh_059","ws_zh_060","ws_zh_062","ws_zh_066","ws_zh_068","ws_zh_069","ws_zh_071","ws_zh_072",
    "ws_zh_074","ws_zh_075","ws_zh_076","ws_zh_079","ws_zh_080","ws_zh_083","ws_zh_085","ws_zh_089",
    "ws_zh_090","ws_zh_091","ws_zh_093","ws_zh_097",
]

rel_files = ["trajectory_index.jsonl"]
for tid in TASK_IDS:
    rel_files.append(f"trajectories/{tid}/rollout_000/native/attempts/0000/model-events.jsonl")
    rel_files.append(f"trajectories/{tid}/rollout_000/metadata.json")
    rel_files.append(f"evaluation/trajectories/{tid}/rollout_000/native/attempts/0000/evaluation.json")

print(f"Downloading {len(TASK_IDS)} tasks ({len(rel_files)} files) from 244 via compressed tar stream...")
with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tf:
    tmp_tgz = Path(tf.name)

try:
    file_list_str = "\n".join(rel_files) + "\n"
    with tmp_tgz.open("wb") as out_f:
        proc = subprocess.run(
            ["ssh", "244", f"tar -C {BASE_REMOTE} --ignore-failed-read -czf - -T -"],
            input=file_list_str.encode("utf-8"),
            stdout=out_f,
            stderr=subprocess.PIPE,
            check=False,
        )
    if proc.returncode != 0:
        print("tar stderr:", proc.stderr.decode("utf-8", errors="replace"))
        raise RuntimeError(f"SSH tar failed with code {proc.returncode}")
    mb = tmp_tgz.stat().st_size / (1024 * 1024)
    print(f"Downloaded compressed archive: {mb:.2f} MB. Extracting to {RAW_DIR}...")
    with tarfile.open(tmp_tgz, "r:gz") as tar:
        tar.extractall(path=RAW_DIR)
    n_ev = len(list(RAW_DIR.rglob("model-events.jsonl")))
    n_eval = len(list(RAW_DIR.rglob("evaluation.json")))
    print(f"Done! Extracted {n_ev} model-events.jsonl files and {n_eval} evaluation.json files.")
finally:
    if tmp_tgz.exists():
        tmp_tgz.unlink()
