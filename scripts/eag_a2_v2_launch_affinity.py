from pathlib import Path
from datetime import datetime
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

R = Path(__file__).resolve().parents[1]
SRC = R / "03_scripts/03_sim_generate.m"
RUNNER = R / "03_scripts/04a_v2_runner.m"
WRAPPER = R / "03_scripts/04a_gen_v2_wrapper.m"
ACTIVE_RUNNER = R / "03_scripts/eag_a2_v2_runner.m"
ACTIVE_WRAPPER = R / "03_scripts/eag_a2_gen_v2_wrapper_default.m"
RUN = R / "04_runs/EAG_A2_SIM_V2_GEN"
V2 = R / "02_data_sim/SIM_KTC32_V2"
OWNER = RUN / "a2_owner.json"
REPORT = R / "05_reports/A2_SIM_V2_generation.md"

EXPECTED_GENERATOR = "ec6d81c4e73a68b8dc04660ba511c0d2af036675a15d9f0d7fd97db1bd9286ae"
EXPECTED_MANIFEST = "47ba80d00d7caa3c8eb5f7800d02d02812fc27d0bae218b732e1fb5c75ed6b8b"
EXPECTED_META = "b29f2c4f4613c3b66ea25f4af50b989e54448d3b7ab81476f320e4ee85d4241c"

WORKERS = 2
MATLAB = shutil.which("matlab")
START_TIME = time.monotonic()

def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def hard(condition, message):
    if not condition:
        raise RuntimeError("HARD STOP: " + message)

def replace_once(s, old, new):
    hard(s.count(old) == 1, "Generator source anchor not unique: " + old[:70])
    return s.replace(old, new, 1)

def record(message):
    stamp = datetime.now().isoformat(timespec="seconds")
    line = f"[{stamp}] {message}"
    print(line, flush=True)
    with (RUN / "progress.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")

def create_runner():
    original_bytes = SRC.read_bytes()
    original = original_bytes.decode("utf-8")
    match = re.search(r"(?m)^function\s+", original)
    hard(match is not None, "No local MATLAB functions found")

    suffix = original[match.start():]
    prefix = original[:match.start()].replace("\r\n", "\n")
    eol = "\r\n" if b"\r\n" in original_bytes else "\n"

    start = prefix.index("mode = getenv('EAG_SIM_MODE');")
    stop = prefix.index("% Abort if output already exists.")

    new_mode = """phase = getenv('EAG_A2_PHASE');
idStart = str2double(getenv('EAG_A2_ID_START'));
idEnd = str2double(getenv('EAG_A2_ID_END'));
seedBase = str2double(getenv('EAG_A2_SEED_BASE'));
outDir = getenv('EAG_A2_OUTPUT_DIR');
runDir = getenv('EAG_A2_RUN_DIR');
worker = getenv('EAG_A2_WORKER');
assert(any(strcmp(phase, {'regression','probe','serial','full'})));
assert(all(isfinite([idStart,idEnd,seedBase])));
assert(idStart >= 1 && idEnd >= idStart && idEnd <= 100000);
assert(all(mod([idStart,idEnd,seedBase],1) == 0));
assert(~isempty(outDir) && ~isempty(runDir) && ~isempty(worker));
seeds = seedBase + (idStart:idEnd);
mode = ['A2_' phase];

"""
    prefix = prefix[:start] + new_mode + prefix[stop:]

    start = prefix.index("% Abort if output already exists.")
    stop = prefix.index("addpath(vendorDir);", start)
    prefix = (
        prefix[:start]
        + "assert(isfolder(outDir), 'HARD: output directory missing');\n"
        + "assert(isfolder(runDir), 'HARD: run directory missing');\n\n"
        + prefix[stop:]
    )

    prefix = replace_once(
        prefix,
        "mkdir(outDir);",
        "assert(isfolder(outDir));"
    )

    prefix = replace_once(
        prefix,
        "for ii = 1:numel(seeds)\n",
        """logFile = fullfile(runDir, sprintf('generation_times_%s_%s.csv', phase, worker));
newLog = ~isfile(logFile);
logFID = fopen(logFile, 'a');
assert(logFID > 0, 'HARD: cannot open per-worker CSV');
if newLog
    fprintf(logFID, 'id,seed,worker,elapsed_s,status,exit_status,reason\\n');
end

for ii = 1:numel(seeds)
"""
    )

    prefix = replace_once(
        prefix,
        "    seed = seeds(ii);\n",
        """    seed = seeds(ii);
    sampleID = idStart + ii - 1;
    file = fullfile(outDir, sprintf('sample_%06d.mat', sampleID));
    try
        if isfile(file)
            try
                prior = load(file, 'U', 'Uref', 'gt', 'params', ...
                    'seed', 'sigma_nodal', 'elapsed_s');
                assert(isfield(prior,'params') && isfield(prior,'elapsed_s'));
                assert(isequal(prior.seed, seed));
                assert(isequal(size(prior.U), [2356,1]));
                assert(isequal(prior.Uref, Uref));
                assert(numel(prior.sigma_nodal) == nNodes);
                assert(isequal(size(prior.gt), [256,256]));
                assert(all(isfinite(prior.U(:))));
                assert(all(isfinite(prior.sigma_nodal(:))));
                assert(all(ismember(unique(prior.gt), uint8([0,1,2]))));
                fprintf(logFID, '%d,%d,%s,0,SKIP_VALID,0,existing_valid\\n', ...
                    sampleID, seed, worker);
                fflush(logFID);
                continue;
            catch
                corruptDir = fullfile(runDir, 'corrupt');
                if ~isfolder(corruptDir), mkdir(corruptDir); end
                corruptName = fullfile(corruptDir, ...
                    sprintf('sample_%06d_%s.mat', sampleID, worker));
                assert(~isfile(corruptName), 'HARD: corrupt archive collision');
                [ok, msg] = movefile(file, corruptName);
                assert(ok, 'HARD: cannot archive corrupt MAT: %s', msg);
                fprintf(logFID, '%d,%d,%s,0,REGENERATE_CORRUPT,0,archived\\n', ...
                    sampleID, seed, worker);
                fflush(logFID);
            end
        end
"""
    )

    start = prefix.index(
        "    file = fullfile(outDir, sprintf('sample_%06d.mat', ii));"
    )
    stop = prefix.index("'-v7');", start) + len("'-v7');")

    atomic_save = """    tempFile = fullfile(outDir, ...
        sprintf('sample_%06d.mat.part_%s.mat', sampleID, worker));

    if isfile(tempFile)
        orphanDir = fullfile(runDir, 'orphan_temp');
        if ~isfolder(orphanDir), mkdir(orphanDir); end
        orphanName = fullfile(orphanDir, ...
            sprintf('sample_%06d_%s.mat', sampleID, worker));
        assert(~isfile(orphanName), 'HARD: orphan archive collision');
        [ok, msg] = movefile(tempFile, orphanName);
        assert(ok, 'HARD: cannot archive orphan temp: %s', msg);
    end

    save(tempFile, 'U', 'Uref', 'gt', 'params', ...
        'seed', 'sigma_nodal', 'elapsed_s', '-v7');
    assert(isfile(tempFile), 'HARD: temp MAT not saved');
    assert(~isfile(file), 'HARD: final MAT unexpectedly exists');
    [ok, msg] = movefile(tempFile, file);
    assert(ok, 'HARD: atomic rename failed: %s', msg);
    fprintf(logFID, '%d,%d,%s,%.9f,GENERATED,0,ok\\n', ...
        sampleID, seed, worker, elapsed_s);
    fflush(logFID);"""

    prefix = prefix[:start] + atomic_save + prefix[stop:]

    prefix = replace_once(
        prefix,
        "    end\nend\n\nT = table(",
        """    end
    catch ME
        reason = regexprep(ME.identifier, '[^A-Za-z0-9_]', '_');
        fprintf(logFID, '%d,%d,%s,0,FAIL,1,%s\\n', ...
            sampleID, seed, worker, reason);
        fclose(logFID);
        rethrow(ME);
    end
end
fclose(logFID);

T = table("""
    )

    prefix = replace_once(
        prefix,
        "writetable(T, fullfile(outDir, 'generation_times.csv'));",
        """writetable(T, fullfile(runDir, ...
    sprintf('summary_%s_%s.csv', phase, worker)));"""
    )

    runner_text = prefix.replace("\n", eol) + suffix
    RUNNER.write_bytes(runner_text.encode("utf-8"))

    # C-a: compare every original local function byte-for-byte.
    runner_bytes = RUNNER.read_bytes()
    orig_suffix = original_bytes[
        original_bytes.find(suffix.encode("utf-8")):
    ]
    runner_suffix = runner_bytes[
        runner_bytes.find(suffix.encode("utf-8")):
    ]
    hard(orig_suffix == runner_suffix, "C-a local-function suffix differs")

    function_pattern = re.compile(rb"(?m)^function[ \t]+[^\r\n]+")
    matches = list(function_pattern.finditer(orig_suffix))
    hard(len(matches) >= 4, "Unexpected number of local functions")

    identity_rows = []
    for i, m in enumerate(matches):
        a = m.start()
        b = matches[i+1].start() if i+1 < len(matches) else len(orig_suffix)
        orig_part = orig_suffix[a:b]
        run_part = runner_suffix[a:b]
        name = m.group().decode("utf-8", errors="replace")
        identity_rows.append({
            "function": name,
            "original_sha256": hashlib.sha256(orig_part).hexdigest(),
            "runner_sha256": hashlib.sha256(run_part).hexdigest(),
            "status": "PASS" if orig_part == run_part else "FAIL",
        })

    with (RUN / "function_identity.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(identity_rows[0]))
        writer.writeheader()
        writer.writerows(identity_rows)

    hard(
        all(x["status"] == "PASS" for x in identity_rows),
        "C-a function identity failed"
    )

    WRAPPER.write_text(
        "maxNumCompThreads(1);\n"
        "here = fileparts(mfilename('fullpath'));\n"
        "run(fullfile(here, '04a_v2_runner.m'));\n",
        encoding="utf-8"
    )

    return identity_rows

COMPARE_TEXT = r"""
fields = {'U','Uref','gt','sigma_nodal','params','seed'};
dirA = getenv('EAG_A2_COMPARE_A');
dirB = getenv('EAG_A2_COMPARE_B');
assert(isfolder(dirA) && isfolder(dirB));
for id = 1:5
    filename = sprintf('sample_%06d.mat', id);
    a = load(fullfile(dirA, filename));
    b = load(fullfile(dirB, filename));
    for j = 1:numel(fields)
        field = fields{j};
        assert(isfield(a, field) && isfield(b, field));
        assert(isequal(a.(field), b.(field)), ...
            'HARD: mismatch ID=%d field=%s', id, field);
        if isnumeric(a.(field))
            diffValue = max(abs(double(a.(field)(:)) - ...
                double(b.(field)(:))));
            assert(diffValue == 0, ...
                'HARD: nonzero numeric difference');
        end
    end
    fprintf('COMPARE_PASS id=%d\n', id);
end
fprintf('FIVE_SAMPLE_DETERMINISTIC_PASS\n');
"""

def matlab_call(label, env, script, log):
    cmd = [
        MATLAB,
        "-singleCompThread",
        "-batch",
        f"run('{script.as_posix()}')",
    ]
    with log.open("w", encoding="utf-8") as f:
        result = subprocess.run(
            cmd, cwd=R, env=env, stdout=f,
            stderr=subprocess.STDOUT
        )
    hard(result.returncode == 0, f"{label} failed; see {log}")
    record(f"{label} PASS")

def environment(phase, worker, first, last, seedbase, output):
    env = os.environ.copy()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                'OPENBLAS_NUM_THREADS'):
        env.pop(key, None)
    env.update({
        "EAG_A2_PHASE": phase,
        "EAG_A2_WORKER": str(worker),
        "EAG_A2_ID_START": str(first),
        "EAG_A2_ID_END": str(last),
        "EAG_A2_SEED_BASE": str(seedbase),
        "EAG_A2_OUTPUT_DIR": output.as_posix(),
        "EAG_A2_RUN_DIR": RUN.as_posix(),
    })
    return env

def check_disk():
    free = shutil.disk_usage(R).free
    hard(free >= 10 * 1024**3, "Free disk < 10 GiB")
    return free


# Two 8-logical-CPU affinity masks, overlapping on CPUs 4..7.
# Union = CPUs 0..11; CPUs 12..15 remain outside A2 affinity.
AFFINITY_MASKS = (0x00FF, 0x0FF0)

def set_affinity(pid, mask):
    import ctypes
    hard(sys.platform == "win32", "Windows CPU affinity required")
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
    hard(bool(handle),
         f"OpenProcess failed PID={pid}, error={ctypes.get_last_error()}")

    try:
        ok = k.SetProcessAffinityMask(handle, mask)
        hard(bool(ok),
             f"SetProcessAffinityMask failed PID={pid}, "
             f"error={ctypes.get_last_error()}")
    finally:
        k.CloseHandle(handle)

def run_workers(phase, ranges, seedbase, output, heartbeat=False, affinity_offset=0):
    check_disk()
    active_owner = json.loads(OWNER.read_text(encoding='utf-8'))
    hard(sha(ACTIVE_RUNNER) == active_owner['active_runner_sha256'],
         'Active MATLAB runner SHA mismatch')
    hard(sha(ACTIVE_WRAPPER) == active_owner['default_wrapper_sha256'],
         'Active MATLAB wrapper SHA mismatch')
    processes = []
    logs = []

    for i, (first, last) in enumerate(ranges):
        worker = f"{phase}_affinity_{i + affinity_offset}"
        env = environment(
            phase, worker, first, last, seedbase, output
        )
        log = RUN / f"matlab_{worker}.log"
        stream = log.open("w", encoding="utf-8")
        proc = subprocess.Popen(
            [
                MATLAB, "-batch",
                f"run('{ACTIVE_WRAPPER.as_posix()}')"
            ],
            cwd=R, env=env, stdout=stream,
            stderr=subprocess.STDOUT
        )
        processes.append(proc)
        logs.append(stream)
        try:
            set_affinity(
                proc.pid, AFFINITY_MASKS[i + affinity_offset]
            )
        except Exception:
            for other in processes:
                if other.poll() is None:
                    other.terminate()
            for opened in logs:
                opened.close()
            raise
        record(f"{phase}: worker={i + affinity_offset} IDs={first}..{last} PID={proc.pid} affinity={AFFINITY_MASKS[i + affinity_offset]:#06x}")

    phase_start = time.monotonic()
    next_mark = 1000

    try:
        while any(p.poll() is None for p in processes):
            time.sleep(20)

            failed = [
                i for i, p in enumerate(processes)
                if p.poll() is not None and p.returncode != 0
            ]
            if failed:
                for p in processes:
                    if p.poll() is None:
                        p.terminate()
                raise RuntimeError(
                    f"HARD STOP: {phase} worker failures {failed}"
                )

            if heartbeat:
                count = sum(
                    1 for _ in V2.glob("sample_*.mat")
                )
                if count >= next_mark:
                    elapsed = max(time.monotonic() - phase_start, 1)
                    speed = max(count - 200, 0) / elapsed
                    eta_h = (
                        (100000 - count) / speed / 3600
                        if speed > 0 else float("inf")
                    )
                    record(
                        f"FULL progress={count}/100000 "
                        f"ETA_hours={eta_h:.2f}"
                    )
                    next_mark = (count // 1000 + 1) * 1000

        for p in processes:
            hard(p.wait() == 0, f"{phase} MATLAB worker exit failure")
    finally:
        for stream in logs:
            stream.close()

    elapsed = time.monotonic() - phase_start
    record(f"{phase} finished wall_s={elapsed:.3f}")
    return elapsed

def compare(label, a, b):
    env = os.environ.copy()
    env["EAG_A2_COMPARE_A"] = a.as_posix()
    env["EAG_A2_COMPARE_B"] = b.as_posix()
    matlab_call(
        label, env, RUN / "compare.m",
        RUN / f"{label}.log"
    )

def combine_logs():
    fields = [
        "id", "seed", "worker", "elapsed_s",
        "status", "exit_status", "reason"
    ]
    output = RUN / "generation_times.csv"
    with output.open("w", newline="", encoding="utf-8") as dst:
        writer = csv.DictWriter(dst, fieldnames=fields)
        writer.writeheader()
        for phase in ("probe", "full"):
            for p in sorted(RUN.glob(f"generation_times_{phase}_*.csv")):
                with p.open(newline="", encoding="utf-8") as src:
                    for row in csv.DictReader(src):
                        writer.writerow(row)

def main():
    hard(MATLAB is not None, "MATLAB executable not found")
    hard((os.cpu_count() or 0) >= 8, "Insufficient logical cores")
    hard(sha(SRC) == EXPECTED_GENERATOR, "Frozen generator SHA mismatch")
    hard(
        sha(R / "03_scripts/eit_eag_sim_generate.m")
        == EXPECTED_GENERATOR,
        "Generator alias SHA mismatch"
    )
    hard(
        sha(R / "04_runs/EAG_S03b_finalization/sha256_manifest.csv")
        == EXPECTED_MANIFEST,
        "V1 manifest changed"
    )
    hard(
        sha(R / "02_data_sim/SIM_KTC32_V1/meta.json")
        == EXPECTED_META,
        "V1 meta changed"
    )
    check_disk()

    new_run = not RUN.exists()

    if new_run:
        hard(not V2.exists(), "V2 folder exists without this run")
        hard(
            not RUNNER.exists() and not WRAPPER.exists(),
            "V2 runner/wrapper already exists"
        )
        RUN.mkdir(parents=True, exist_ok=False)
        rows = create_runner()

        owner_data = {
            "generator_sha256": EXPECTED_GENERATOR,
            "runner_sha256": sha(RUNNER),
            "wrapper_sha256": sha(WRAPPER),
            "workers": WORKERS,
            "created": datetime.now().isoformat(),
        }
        OWNER.write_text(
            json.dumps(owner_data, indent=2),
            encoding="utf-8"
        )
        (RUN / "compare.m").write_text(
            COMPARE_TEXT, encoding="utf-8"
        )
        record(f"C-a PASS: {len(rows)} copied local functions identical")
        record(f"RUNNER_SHA256={sha(RUNNER)}")
        record(f"WRAPPER_SHA256={sha(WRAPPER)}")

        with (R / "RUN_REGISTRY.md").open(
            "a", encoding="utf-8"
        ) as f:
            f.write(
                "\n\n## Amendment A-2 — EAG_A2_SIM_V2_GEN\n"
                "- Director approval: 2026-10-21 22:05.\n"
                "- Status: STARTED; V2 only, no training/evaluation.\n"
                "- C-a: `04_runs/EAG_A2_SIM_V2_GEN/function_identity.csv`.\n"
                "- Original generator remains read-only.\n"
            )
    else:
        hard(OWNER.is_file(), "Existing run has no A2 ownership marker")
        owner_data = json.loads(OWNER.read_text(encoding="utf-8"))
        hard(
            owner_data["generator_sha256"] == sha(SRC),
            "Original generator changed"
        )
        hard(
            owner_data["runner_sha256"] == sha(RUNNER),
            "Runner changed since launch"
        )
        hard(
            owner_data["wrapper_sha256"] == sha(WRAPPER),
            "Wrapper changed since launch"
        )
        hard(
            (RUN / "function_identity.csv").is_file(),
            "C-a evidence missing"
        )
        record("RESUME existing A-2 run")

    # C-b: five V1 seeds, in run-folder scratch.
    regression = RUN / "regression_v1_affinity_0"
    regression.mkdir(exist_ok=True)
    run_workers(
        "regression", [(1, 5)], 1000, regression
    )
    compare(
        "C_b_V1_REGRESSION_AFFINITY_0",
        regression,
        R / "02_data_sim/SIM_KTC32_V1"
    )
    record("C-b affinity worker 0 PASS")
    regression_1 = RUN / "regression_v1_affinity_1"
    regression_1.mkdir(exist_ok=True)
    run_workers(
        "regression", [(1, 5)], 1000, regression_1,
        affinity_offset=1
    )
    compare(
        "C_b_V1_REGRESSION_AFFINITY_1",
        regression_1,
        R / "02_data_sim/SIM_KTC32_V1"
    )
    record("C-b PASS: both CPU affinity configurations")

    # Only now create the V2 dataset folder.
    V2.mkdir(exist_ok=True)

    # 200-sample probe with the final 4-process setup.
    probe_seconds = run_workers(
        "probe",
        [(1, 100), (101, 200)],
        100000,
        V2
    )

    import scipy.io as sio
    for sample_id in range(1, 201):
        p = V2 / f"sample_{sample_id:06d}.mat"
        hard(p.is_file(), f"Probe missing sample {sample_id}")
        data = sio.loadmat(
            p, variable_names=["seed", "U", "Uref", "gt"]
        )
        hard(
            int(data["seed"].item()) == 100000 + sample_id,
            f"Probe seed mismatch {sample_id}"
        )
        hard(
            data["U"].size == 2356
            and data["Uref"].size == 2356
            and data["gt"].shape == (256, 256),
            f"Probe shape mismatch {sample_id}"
        )

    eta_hours = probe_seconds * 100000 / 200 / 3600
    record(
        f"PROBE_PASS 200/200; "
        f"wall_s={probe_seconds:.3f}; "
        f"ETA_100K_hours={eta_hours:.2f}"
    )

    # Serial vs parallel determinism for V2 IDs 1..5.
    serial = RUN / "serial_v2"
    serial.mkdir(exist_ok=True)
    run_workers("serial", [(1, 5)], 100000, serial, affinity_offset=1)
    compare("V2_PARALLEL_SERIAL", serial, V2)
    record("V2_DETERMINISM_PASS: IDs 1..5")

    # Update the initial evidence report before the overnight run.
    report = f"""# Amendment A-2 — SIM_KTC32_V2 generation

Status: GENERATION RUNNING — validation pending.

- Director clarification: 2026-10-21 22:05.
- Frozen S03b generator: `{EXPECTED_GENERATOR}`.
- V2 runner: `{sha(RUNNER)}`.
- V2 wrapper: `{sha(WRAPPER)}`.
- Function identity C-a: PASS; see `04_runs/EAG_A2_SIM_V2_GEN/function_identity.csv`.
- V1 regression C-b: PASS, IDs 1–5; see `C_b_V1_REGRESSION_AFFINITY_0.log` and `C_b_V1_REGRESSION_AFFINITY_1.log`.
- V2 parallel/serial determinism: PASS, IDs 1–5; see `V2_PARALLEL_SERIAL.log`.
- Full-file SHA equality is not the determinism criterion; elapsed_s and MAT headers are excluded.
- Timing probe: 200/200; {probe_seconds:.3f} seconds.
- Estimated 100k duration: {eta_hours:.2f} hours.
- Workers: 2 MATLAB processes, default threading, CPU affinity 0x00FF and 0x0FF0; 4 of 16 logical CPUs excluded from A2.
- Logical cores available: {os.cpu_count()}.
- V1 manifest SHA256: `{sha(R / "04_runs/EAG_S03b_finalization/sha256_manifest.csv")}`.
- Dataset V1 remains read-only.
- No V2 split, class weights, validation masks, training or evaluation.
"""
    report += (
        f"\n- Active MATLAB runner SHA256: `{sha(ACTIVE_RUNNER)}`."
        f"\n- Active MATLAB wrapper SHA256: `{sha(ACTIVE_WRAPPER)}`."
        "\n- Recovery: valid MATLAB filenames; logging flush corrected."
        "\n- C-a active runner: `function_identity_active.csv`, 5/5 PASS.\n"
    )
    report += (
        f"\\n- Default-thread wrapper SHA256: "
        f"`{sha(ACTIVE_WRAPPER)}`."
        "\\n- C-b: exact PASS under both production CPU affinities."
        "\\n- V2 reproducibility: probe worker 0 vs serial worker 1."
        "\\n"
    )
    REPORT.write_text(report, encoding="utf-8")
    with (R / "NUMBER_TRACE.md").open(
        "a", encoding="utf-8"
    ) as trace:
        trace.write(
            f"\\n- A-2 V2 probe: n=200, wall_s={probe_seconds:.3f}, "
            f"estimated_100k_h={eta_hours:.2f}; "
            "source: 04_runs/EAG_A2_SIM_V2_GEN/progress.log.\\n"
        )

    # Remaining 99,800 samples: disjoint CPU chunks.
    ranges = [
        (201, 50100),
        (50101, 100000),
    ]
    record("FULL_LAUNCH_BEGIN 2 workers, IDs 201..100000")
    run_workers("full", ranges, 100000, V2, heartbeat=True)

    combine_logs()

    count = sum(1 for _ in V2.glob("sample_*.mat"))
    hard(count == 100000, f"Expected 100000 MAT, found {count}")
    hard(sha(SRC) == EXPECTED_GENERATOR, "Generator changed after run")
    hard(
        sha(R / "04_runs/EAG_S03b_finalization/sha256_manifest.csv")
        == EXPECTED_MANIFEST,
        "V1 manifest changed after run"
    )

    record(
        "100000 FILES PRESENT — FULL SCIENTIFIC VALIDATION "
        "AND MANIFEST STILL REQUIRED"
    )
    print("V2_GENERATION_INCOMPLETE — full validation pending", flush=True)

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nV2_GENERATION_INCOMPLETE — {exc}", flush=True)
        if RUN.is_dir():
            with (RUN / "failure.log").open("a", encoding="utf-8") as f:
                f.write(
                    datetime.now().isoformat()
                    + " " + repr(exc) + "\n"
                )
        sys.exit(2)
