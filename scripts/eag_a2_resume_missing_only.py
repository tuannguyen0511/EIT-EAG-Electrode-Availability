from pathlib import Path
from datetime import datetime
import argparse
import csv
import ctypes
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time

from scipy.io import loadmat

R = Path(__file__).resolve().parents[1]
RUN = R / "04_runs/EAG_A2_SIM_V2_GEN"
V2 = R / "02_data_sim/SIM_KTC32_V2"
OWNER = RUN / "a2_owner.json"
ACTIVE_RUNNER = R / "03_scripts/eag_a2_v2_runner.m"
LOCK = RUN / "a2_resume_missing_only.lock"

FROZEN = {
    "03_scripts/03_sim_generate.m":
        "ec6d81c4e73a68b8dc04660ba511c0d2af036675a15d9f0d7fd97db1bd9286ae",
    "03_scripts/eit_eag_sim_generate.m":
        "ec6d81c4e73a68b8dc04660ba511c0d2af036675a15d9f0d7fd97db1bd9286ae",
    "04_runs/EAG_S03b_finalization/sha256_manifest.csv":
        "47ba80d00d7caa3c8eb5f7800d02d02812fc27d0bae218b732e1fb5c75ed6b8b",
    "02_data_sim/SIM_KTC32_V1/meta.json":
        "b29f2c4f4613c3b66ea25f4af50b989e54448d3b7ab81476f320e4ee85d4241c",
}

AFFINITIES = (0x00FF, 0x0FF0)


def hard(ok, message):
    if not ok:
        raise RuntimeError("HARD STOP: " + message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def intervals(ids):
    if not ids:
        return []
    result = []
    start = prev = ids[0]
    for sid in ids[1:]:
        if sid != prev + 1:
            result.append((start, prev))
            start = sid
        prev = sid
    result.append((start, prev))
    return result


def process_guard():
    ps = f"""
$ErrorActionPreference = 'Stop'
$p = @(Get-CimInstance Win32_Process | Where-Object {{
    $_.Name -match '^MATLAB\\.exe$' -or
    ($_.Name -match '^python(w)?\\.exe$' -and
     $_.ProcessId -ne {os.getpid()} -and
     $_.CommandLine -match 'eag_a2_v2_launch|04a_v2_launch|eag_a2_resume_missing_only')
}})
if ($p.Count -gt 0) {{
    $p | Select-Object ProcessId,Name,CommandLine | Format-List
    exit 5
}}
Write-Output 'A2_PROCESS_GUARD_PASS'
"""
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive",
         "-Command", ps],
        capture_output=True, text=True, errors="replace"
    )
    print(result.stdout.strip(), flush=True)
    hard(result.returncode == 0,
         "MATLAB/A2 process detected or process inspection failed")


def set_affinity(pid, mask):
    hard(sys.platform == "win32", "Windows Python required")
    hard((os.cpu_count() or 0) >= 16,
         "Expected at least 16 logical CPUs")

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.OpenProcess.argtypes = [
        ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32
    ]
    k.OpenProcess.restype = ctypes.c_void_p
    k.SetProcessAffinityMask.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t
    ]
    k.SetProcessAffinityMask.restype = ctypes.c_int
    k.CloseHandle.argtypes = [ctypes.c_void_p]
    k.CloseHandle.restype = ctypes.c_int

    handle = k.OpenProcess(0x0200 | 0x1000, 0, pid)
    hard(bool(handle), f"OpenProcess failed: PID={pid}")
    try:
        hard(bool(k.SetProcessAffinityMask(handle, mask)),
             f"CPU affinity failed: PID={pid}")
    finally:
        k.CloseHandle(handle)


def preflight():
    hard(RUN.is_dir(), "A2 run directory missing")
    hard(V2.is_dir(), "existing V2 directory missing")
    hard(OWNER.is_file(), "A2 ownership marker missing")
    hard(not LOCK.exists(), "resume lock exists; inspect first")

    for name, expected in FROZEN.items():
        path = R / name
        hard(path.is_file(), f"frozen file missing: {name}")
        hard(sha(path) == expected, f"frozen SHA mismatch: {name}")

    owner = json.loads(OWNER.read_text(encoding="utf-8"))
    hard(owner.get("active_runner_sha256"),
         "active runner ownership hash missing")
    hard(ACTIVE_RUNNER.is_file(), "active MATLAB runner missing")
    hard(sha(ACTIVE_RUNNER) == owner["active_runner_sha256"],
         "active MATLAB runner SHA mismatch")

    runner_text = ACTIVE_RUNNER.read_text(encoding="utf-8")
    for anchor in (
        "seedBase + (idStart:idEnd)",
        "rng(seed, 'twister')",
        "assert(~isfile(file)",
        "sample_%06d.mat",
    ):
        hard(anchor in runner_text,
             f"runner behavior anchor missing: {anchor}")

    if "default_wrapper_sha256" in owner:
        wrapper = R / "03_scripts/eag_a2_gen_v2_wrapper_default.m"
        expected = owner["default_wrapper_sha256"]
    else:
        wrapper = R / "03_scripts/eag_a2_gen_v2_wrapper.m"
        expected = owner.get("active_wrapper_sha256")

    hard(expected is not None, "wrapper ownership hash missing")
    hard(wrapper.is_file(), "owned MATLAB wrapper missing")
    hard(sha(wrapper) == expected, "MATLAB wrapper SHA mismatch")
    hard("eag_a2_v2_runner.m" in wrapper.read_text(encoding="utf-8"),
         "wrapper does not invoke active runner")

    identity = RUN / "function_identity_active.csv"
    hard(identity.is_file(), "active function identity evidence missing")
    with identity.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    hard(len(rows) >= 4 and
         all(row.get("status") == "PASS" for row in rows),
         "active generator function identity not PASS")

    ids = set()
    sizes = []
    for entry in os.scandir(V2):
        if not entry.name.startswith("sample_"):
            continue
        match = re.fullmatch(r"sample_(\d{6})\.mat", entry.name)
        hard(match is not None,
             f"unexpected sample/temp artifact: {entry.name}")
        hard(entry.is_file(follow_symlinks=False),
             f"not a regular file: {entry.name}")
        sid = int(match.group(1))
        hard(1 <= sid <= 100000,
             f"sample ID out of range: {sid}")
        hard(sid not in ids, f"duplicate ID: {sid}")
        size = entry.stat(follow_symlinks=False).st_size
        hard(size > 1024, f"undersized MAT: {entry.name}")
        ids.add(sid)
        sizes.append(size)

    hard(all(i in ids for i in range(1, 201)),
         "original 200-sample probe incomplete")

    # Representative read-only checks. Full validation is a later gate.
    probes = [1, 200, 201, 50100, 50101, 75050, 75051, 100000]
    probes += [min(ids), max(ids)]
    for sid in sorted(set(probes) & ids):
        path = V2 / f"sample_{sid:06d}.mat"
        d = loadmat(
            path, variable_names=["seed", "U", "Uref", "gt"]
        )
        hard(int(d["seed"].item()) == 100000 + sid,
             f"seed mismatch: {sid}")
        hard(d["U"].shape == (2356, 1),
             f"U shape mismatch: {sid}")
        hard(d["Uref"].shape == (2356, 1),
             f"Uref shape mismatch: {sid}")
        hard(d["gt"].shape == (256, 256),
             f"GT shape mismatch: {sid}")

    missing = [i for i in range(201, 100001) if i not in ids]
    ranges = intervals(missing)

    # One long gap can be split into two independent MATLAB jobs.
    if len(ranges) == 1 and len(missing) > 1:
        a, b = ranges[0]
        mid = (a + b) // 2
        ranges = [(a, mid), (mid + 1, b)]

    print("A2_EXISTING_FILES:", len(ids))
    print("A2_MISSING_FILES:", len(missing))
    print("A2_MISSING_INTERVALS:", ranges)
    print("A2_WORKERS_MAX: 2")
    print("A2_WRAPPER:", wrapper.relative_to(R))
    print("A2_OWNER_ORIGINAL_WORKERS:", owner.get("workers"))

    hard(len(ranges) <= 2,
         "more than two missing intervals; requires a tailored plan")

    if missing:
        free = shutil.disk_usage(R).free
        median_size = statistics.median(sizes)
        estimated_need = int(
            len(missing) * median_size * 1.10
            + 2 * 1024**3
        )
        required = max(10 * 1024**3, estimated_need)

        print("DISK_FREE_GIB:", round(free / 1024**3, 2))
        print("DISK_REQUIRED_EST_GIB:",
              round(required / 1024**3, 2))
        hard(free >= required,
             "insufficient estimated free disk space")

    hard(shutil.which("matlab") is not None,
         "MATLAB executable missing from PATH")

    process_guard()
    print("A2_RESUME_PREFLIGHT_PASS", flush=True)
    print("V2_EXISTING_DATA_UNTOUCHED", flush=True)
    return ranges, wrapper


def launch(ranges, wrapper):
    hard(bool(ranges), "no missing samples to generate")

    fd = os.open(
        LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600
    )
    os.write(fd, (
        f"pid={os.getpid()}\n"
        f"created={datetime.now().isoformat()}\n"
    ).encode())
    os.close(fd)

    processes = []
    streams = []
    tag = datetime.now().strftime("%Y%m%d_%H%M%S")

    try:
        process_guard()
        matlab = shutil.which("matlab")
        hard(matlab is not None, "MATLAB disappeared from PATH")

        for worker, (first, last) in enumerate(ranges):
            worker_id = f"resume_{tag}_w{worker}"
            log = RUN / f"matlab_{worker_id}.log"

            env = os.environ.copy()
            for key in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
            ):
                env.pop(key, None)

            env.update({
                "EAG_A2_PHASE": "full",
                "EAG_A2_WORKER": worker_id,
                "EAG_A2_ID_START": str(first),
                "EAG_A2_ID_END": str(last),
                "EAG_A2_SEED_BASE": "100000",
                "EAG_A2_OUTPUT_DIR": V2.as_posix(),
                "EAG_A2_RUN_DIR": RUN.as_posix(),
            })

            stream = log.open("x", encoding="utf-8")
            streams.append(stream)

            proc = subprocess.Popen(
                [matlab, "-batch",
                 f"run('{wrapper.as_posix()}')"],
                cwd=R, env=env,
                stdout=stream, stderr=subprocess.STDOUT
            )
            processes.append(proc)
            set_affinity(proc.pid, AFFINITIES[worker])

            print(
                f"A2_RESUME_STARTED worker={worker} "
                f"PID={proc.pid} IDs={first}..{last} "
                f"affinity={AFFINITIES[worker]:#06x} "
                f"log={log.relative_to(R)}",
                flush=True,
            )

        ticks = 0
        while True:
            codes = [p.poll() for p in processes]
            hard(not any(c is not None and c != 0 for c in codes),
                 f"MATLAB worker failed: {codes}")

            if all(c == 0 for c in codes):
                break

            time.sleep(20)
            ticks += 1
            if ticks % 15 == 0:
                print("A2_RESUME_HEARTBEAT: workers active",
                      flush=True)

        final_ids = set()
        for entry in os.scandir(V2):
            match = re.fullmatch(
                r"sample_(\d{6})\.mat", entry.name
            )
            if match:
                final_ids.add(int(match.group(1)))

        hard(final_ids == set(range(1, 100001)),
             "100000 unique sample IDs not present")

        print("A2_100000_FILES_PRESENT", flush=True)
        print("A2_FULL_SCIENTIFIC_VALIDATION_PENDING", flush=True)
        print("V1_UNTOUCHED", flush=True)

    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.terminate()

        for proc in processes:
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

        for stream in streams:
            stream.close()

        LOCK.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--launch", action="store_true")
    args = parser.parse_args()

    ranges, wrapper = preflight()

    if args.preflight:
        print("A2_GENERATION_NOT_STARTED")
        return

    launch(ranges, wrapper)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"A2_HARD_STOP: {exc}", flush=True)
        sys.exit(2)
