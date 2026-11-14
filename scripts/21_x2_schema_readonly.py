#!/usr/bin/env python3
"""Read-only X2 schema preflight. Never trains, evaluates or writes artifacts.

This deliberately avoids the 16-electrode test chunk and REAL01 cases 23-35.
It prints MATLAB/HDF5 schema metadata for source-accurate X2 implementation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
from scipy.io import whosmat


ROOT = Path(__file__).resolve().parents[1]
X1 = ROOT / "04_runs/EAG_X1"
SIM = ROOT / "02_data_sim/SIM_16EL_V1"
REAL01 = ROOT / "01_data_real/REAL01_TBD"
REAL02 = ROOT / "01_data_real/REAL02_Deng_79"
PREREG_SHA = "8bd25afa4fd13f443f51d41afd945fa3712b78d23214795ddc9ac14ebbe96ea5"
X1_PROV_SHA = "6d6715a607fa8d264f8216dcf9d408184c7c5258c6e05dce8141801ebbe844e8"


def hard(ok, message):
    if not ok:
        raise RuntimeError("X2_SCHEMA_HARD_STOP: " + str(message))


def safe(path):
    p = Path(path).resolve()
    hard(p.is_relative_to(ROOT.resolve()), "Path outside repository")
    hard(not any("evaluationdata" in part.lower() for part in p.parts),
         "Sealed EvaluationData path forbidden")
    # No dynamic REAL01 case selection. Only the two explicitly allowed
    # metadata probes below use REAL01 case files.
    if p.is_relative_to(REAL01.resolve()):
        for part in p.relative_to(REAL01.resolve()).parts:
            q = part.lower()
            if q.startswith("case_") and q[5:7].isdigit():
                hard(int(q[5:7]) <= 22, "Forbidden REAL01 case")
            if len(q) >= 6 and q[:2].isdigit() and q.endswith(".mat"):
                hard(int(q[:2]) <= 22, "Forbidden REAL01 MAT case")
    return p


def sha(path):
    h = hashlib.sha256()
    with safe(path).open("rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def print_item(name, obj):
    if isinstance(obj, h5py.Dataset):
        matlab_class = obj.attrs.get("MATLAB_class", b"")
        if isinstance(matlab_class, bytes):
            matlab_class = matlab_class.decode("utf-8", errors="replace")
        print(f"X2_SCHEMA_ITEM {name} shape={tuple(obj.shape)} "
              f"dtype={obj.dtype} MATLAB_class={matlab_class}")
    else:
        print(f"X2_SCHEMA_GROUP {name} child_count={len(obj)} "
              f"child_names={list(obj.keys())[:15]}")


def probe_mat(relative, required=()):
    path = safe(ROOT / relative)
    hard(path.is_file(), f"Missing input {relative}")
    print(f"\nX2_SCHEMA_FILE={relative} size={path.stat().st_size}", flush=True)
    try:
        with h5py.File(path, "r") as f:
            keys = list(f.keys())
            print("X2_SCHEMA_STORAGE=HDF5")
            print("X2_SCHEMA_ROOT_KEYS=" + repr(keys[:35]))
            for key in keys:
                if key != "#refs#":
                    print_item(key, f[key])
            for key in required:
                hard(key in f, f"Required HDF5 variable absent: {relative}:{key}; available={keys}")
    except OSError:
        try:
            names = whosmat(str(path))
        except Exception as exc:
            raise RuntimeError(f"Cannot inspect MATLAB file {relative}: {exc}") from exc
        print("X2_SCHEMA_STORAGE=LEGACY_MAT")
        print("X2_SCHEMA_MAT_VARIABLES=" + repr(names[:50]))
        available = [x[0] for x in names]
        for key in required:
            hard(key in available,
                 f"Required legacy MAT variable absent: {relative}:{key}; "
                 f"available={available}")


def probe_json(relative):
    path = safe(ROOT / relative)
    hard(path.is_file(), f"Missing {relative}")
    d = json.loads(path.read_text(encoding="utf-8"))
    print(f"\nX2_SCHEMA_JSON={relative} sha256={sha(path)}")
    if isinstance(d, dict):
        print("X2_SCHEMA_JSON_KEYS=" + repr(list(d)[:40]))
        for key in ("weights", "source_split", "status", "dataset", "n_unique",
                    "n_raw", "unique_masks", "registration_sha256"):
            if key in d:
                value = d[key]
                print(f"X2_SCHEMA_JSON_FIELD {key}=" +
                      (f"list_length={len(value)}" if isinstance(value, list)
                       else repr(value)[:250]))


def probe_csv_header(relative):
    import csv
    path = safe(ROOT / relative)
    hard(path.is_file(), f"Missing CSV {relative}")
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        print(f"X2_SCHEMA_CSV={relative} columns={reader.fieldnames}")
        for i, row in enumerate(reader):
            if i >= 2:
                break
            print(f"X2_SCHEMA_CSV_ROW{i}={row}")


def main():
    hard(Path(__file__).resolve() == ROOT / "03_scripts/21_x2_schema_readonly.py",
         "Install at 03_scripts/21_x2_schema_readonly.py")
    print("X2_SCHEMA_READONLY_BEGIN", flush=True)
    p = safe(ROOT / "06_prereg/X2_PREREG_V1.md")
    hard(p.is_file(), "X2 preregistration must be installed before X2 work")
    hard(sha(p) == PREREG_SHA, "X2 prereg SHA256 conflict")
    print("X2_PREREG_SHA256_PASS=" + PREREG_SHA)
    q = safe(X1 / "provenance.json")
    hard(q.is_file() and sha(q) == X1_PROV_SHA,
         "X1 provenance SHA256 conflict")
    prov = json.loads(q.read_text(encoding="utf-8"))
    hard(prov.get("status") == "COMPLETE" and
         prov.get("training_performed") is False and
         prov.get("n_sim_samples") == 52000,
         "X1 upstream status invalid")
    print("X2_X1_PROVENANCE_SHA256_PASS=" + X1_PROV_SHA)

    probe_mat("04_runs/EAG_X1/contact_library_16.mat")
    probe_mat("04_runs/EAG_X1/protocol16.mat",
              ("inj_pairs", "meas_pairs", "near_curr"))
    probe_mat("04_runs/EAG_X1/Uref16.mat", ("Uref",))
    probe_mat("04_runs/EAG_X1/J16.mat")
    probe_mat("02_data_sim/SIM_16EL_V1/chunk_000.mat",
              ("U", "id", "seed", "gt64", "gt256", "params"))
    probe_mat("02_data_sim/SIM_16EL_V1/chunk_050.mat",
              ("U", "id", "seed", "gt64", "gt256", "params"))
    print("X2_SCHEMA_TEST_CHUNK_NOT_ACCESSED=True")

    probe_mat("01_data_real/REAL01_TBD/01.mat")
    probe_mat("01_data_real/REAL01_TBD/22.mat")
    # Metadata-only inspection: do NOT materialize 208 x 35 legacy matrix.
    probe_mat("01_data_real/REAL01_TBD/V_diff_Practical_208.mat")
    probe_mat("01_data_real/REAL02_Deng_79/eit_real_01.mat")
    probe_mat("01_data_real/REAL02_Deng_79/eit_real_79.mat")
    probe_json("04_runs/EAG_X1/registration.json")
    probe_json("04_runs/EAG_X1/mask_battery_16.json")
    probe_json("02_data_sim/SIM_KTC32_V1/class_weights_v1.json")
    probe_csv_header("04_runs/EAG_X1/oed16.csv")
    probe_csv_header("02_data_sim/SIM_16EL_V1/manifest.csv")
    probe_csv_header("02_data_sim/SIM_16EL_V1/split.csv")

    print("X2_SCHEMA_READONLY_PASS", flush=True)
    print("X2_SCHEMA_NO_TRAIN_NO_TEST_NO_OUTPUT=True", flush=True)


if __name__ == "__main__":
    main()
