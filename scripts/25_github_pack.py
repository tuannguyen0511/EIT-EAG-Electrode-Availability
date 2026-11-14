#!/usr/bin/env python3
"""EIT_EAG v1.0.0 public GitHub release packager (stdlib only).

Read-only source: D:/Tuan/EIT/Deeplearning/EIT_EAG
Destination: D:/Tuan/EIT/Deeplearning/EIT_EAG_release

No raw data, KTC vendor modules, EvaluationData, inference, or training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

ROOT = Path("D:/Tuan/EIT/Deeplearning/EIT_EAG")
DEST = Path("D:/Tuan/EIT/Deeplearning/EIT_EAG_release")
REPO = "tuannguyen0511/EIT-EAG-Electrode-Availability"
TITLE = "Where Electrodes Fail Matters: Electrode-Availability Generalization in Learned EIT"
TAG = "v1.0.0"
LIMIT = 50_000_000  # Move anything strictly greater than 50 decimal MB to release assets.
GITHUB_ASSET_LIMIT = 2 * 1024**3  # GitHub release-asset upper limit per individual file.
FORBIDDEN = {"01_data_real", "02_data_sim", "ktc_vendor", "evaluationdata", "evaluationdata_full"}
TEXT_EXTS = {".py", ".m", ".md", ".txt", ".json", ".csv", ".cff", ".yml", ".yaml",
             ".toml", ".ini", ".cfg", ".sh", ".rst", ".xml", ".tex", ".gitignore"}
PATTERNS = {
    "@gmail.com": re.compile(rb"@gmail\.com", re.I),
    "@mail.nchu.edu.tw": re.compile(rb"@mail\.nchu\.edu\.tw", re.I),
    "D:\\\\": re.compile(re.escape(b"D:\\"), re.I),
    "D:/": re.compile(re.escape(b"D:/"), re.I),
}
GENERATED = ("README.md", "LICENSE", "CITATION.cff", "requirements.txt", ".gitignore")
REQUIRED_SEALED = (
    "levels_config_scores.csv", "levels_per_seed_scores.csv",
    "masks_config_scores.csv", "masks_per_seed_scores.csv",
    "paired_differences.csv", "primary_result.json", "prereg_lock.json",
    "predictions_lock.json", "sealed_inputs_lock.json", "provenance.json",
)
REQUIRED_MASKS = (
    ("04_runs/EAG_S02_masks_A1/mask_battery_v1.json", "masks/mask_battery_v1.json"),
    ("04_runs/EAG_S06_eval_seed42/mask_unique_map.csv", "masks/mask_unique_map.csv"),
    ("04_runs/EAG_S04_oed/oed_battery_v1.parquet", "masks/oed_battery_v1.parquet"),
    ("04_runs/EAG_X1/mask_battery_16.json", "masks/mask_battery_16.json"),
    ("04_runs/EAG_X1/oed16.csv", "masks/oed16.csv"),
)
REQUIRED_CALIBRATION = (
    ("04_runs/EAG_D2_eval/r1_frozen_params.json", "calibration/r1_frozen_params.json"),
    ("04_runs/EAG_S_eval/r1_frozen_params_S.json", "calibration/r1_frozen_params_S.json"),
    ("04_runs/EAG_S_eval/sim_moments_V2.npz", "calibration/sim_moments_V2.npz"),
)
REQUIRED_SIM = ("sim_gates.csv", "h2_mask_level.csv", "h2_decision.json")
REQUIRED_ASSETS = (
    *(
        (f"04_runs/EAG_S_{arm}_s{seed}/best.pt", f"EAG_S_{arm}_s{seed}_best.pt")
        for arm in ("S-CA", "S-B", "S-T") for seed in (42, 43, 44)
    ),
    ("04_runs/EAG_S05_B0_seed42/best.pt", "EAG_S05_B0_seed42_best.pt"),
    ("04_runs/EAG_M_M1_seed42/best.pt", "EAG_M_M1_seed42_best.pt"),
    ("04_runs/EAG_X2_B16_s42/best.pt", "EAG_X2_B16_s42_best.pt"),
    ("04_runs/EAG_X2_CA16_s42/best.pt", "EAG_X2_CA16_s42_best.pt"),
    ("04_runs/EAG_M0b_contact_phys/library_phys.npz", "library_phys.npz"),
    ("04_runs/EAG_X1/contact_library_16.mat", "contact_library_16.mat"),
)
DEPENDENCIES = ("numpy", "scipy", "pandas", "matplotlib", "torch", "statsmodels", "h5py", "pyarrow")


@dataclass(frozen=True)
class Entry:
    source: Path
    relative: str
    asset: bool
    size: int


def hard(condition: bool, why: str) -> None:
    if not condition:
        raise RuntimeError("PACK_HARD_STOP " + why)


def emit(value: str) -> None:
    print("PACK_" + value, flush=True)


def skipped(path: Path) -> bool:
    for part in path.parts:
        low = part.lower()
        if low == "__pycache__" or "backup" in low or ".bak" in low or "_r0_" in low:
            return True
    return False


def allowed(rel: str) -> bool:
    p = PurePosixPath(rel)
    return (not p.is_absolute() and ".." not in p.parts
            and not any(part.lower() in FORBIDDEN for part in p.parts)
            and not any("evaluationdata" in part.lower() for part in p.parts)
            and not rel.startswith("03_scripts/ktc_vendor/"))


def digest(file: Path) -> str:
    h = hashlib.sha256()
    with file.open("rb") as fh:
        for part in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def local_path(root: Path, rel: str) -> Path:
    hard(allowed(rel), "Forbidden input path: " + rel)
    p = root / rel
    # Reject symlink traversal, including intermediate directories.
    cur = root
    hard(not root.is_symlink(), "Project root may not be a symlink")
    for component in PurePosixPath(rel).parts:
        cur = cur / component
        hard(not cur.is_symlink(), f"Symlink rejected: {rel}")
    return p


def add(found: dict[str, str], source: str, target: str) -> None:
    hard(allowed(source), "Forbidden source selected: " + source)
    hard(allowed(target), "Forbidden output path selected: " + target)
    hard(target not in found or found[target] == source,
         f"Output collision: {target}: {found.get(target)} != {source}")
    found[target] = source


def choices(root: Path) -> dict[str, str]:
    """Build the exact allowlist without reading raw datasets or vendor directories."""
    files: dict[str, str] = {}
    scripts = root / "03_scripts"
    if scripts.is_dir():
        for p in sorted(scripts.iterdir()):
            if p.is_file() and not p.is_symlink() and p.suffix.lower() in (".py", ".m") \
                    and not skipped(Path(p.name)):
                add(files, f"03_scripts/{p.name}", f"scripts/{p.name}")
    prereg = root / "06_prereg"
    if prereg.is_dir():
        for p in sorted(prereg.rglob("*")):
            if p.is_file() and not skipped(p.relative_to(prereg)):
                rel = p.relative_to(prereg).as_posix()
                add(files, f"06_prereg/{rel}", f"prereg/{rel}")
    add(files, "RUN_REGISTRY.md", "records/RUN_REGISTRY.md")
    add(files, "RULES.md", "records/RULES.md")
    director = root / "00_docs/plan"
    if director.is_dir():
        for p in sorted(director.glob("DIRECTOR_*.md")):
            if p.is_file() and not skipped(Path(p.name)):
                add(files, f"00_docs/plan/{p.name}", f"records/{p.name}")
    for src, dst in (*REQUIRED_MASKS, *REQUIRED_CALIBRATION):
        add(files, src, dst)
    for name in REQUIRED_SEALED:
        add(files, f"04_runs/EAG_G4P/{name}", f"results/sealed/{name}")
    for name in REQUIRED_SIM:
        add(files, f"04_runs/EAG_S_eval/{name}", f"results/sim/{name}")
    w0b = root / "07_paper/W0b"
    if w0b.is_dir():
        for p in sorted(w0b.glob("T6_*.csv")):
            if p.is_file() and not skipped(Path(p.name)):
                add(files, f"07_paper/W0b/{p.name}", f"results/16el/{p.name}")
    add(files, "07_paper/W0b/SX_R1_vs_per_channel.csv", "results/16el/SX_R1_vs_per_channel.csv")
    for folder in ("W0", "W0b"):
        p = root / f"07_paper/{folder}"
        if not p.is_dir():
            continue
        for f in sorted(p.iterdir()):
            if f.is_file() and not skipped(Path(f.name)) and (
                f.suffix.lower() == ".csv" or
                (f.name.startswith("F") and f.suffix.lower() in (".pdf", ".png"))
            ):
                add(files, f"07_paper/{folder}/{f.name}", f"paper/{folder}/{f.name}")
    for src, asset_name in REQUIRED_ASSETS:
        add(files, src, f"release_assets/{asset_name}")
    return files


def preflight(root: Path, dest: Path) -> list[Entry]:
    hard(root.is_dir(), f"Project root missing: {root}")
    hard(not dest.exists() and not dest.is_symlink(), f"Output already exists: {dest}")
    hard(root.resolve() != dest.resolve() and root.resolve() not in dest.resolve().parents,
         "Destination must be outside the source project tree")
    selection = choices(root)
    # All explicitly specified file families must exist. No silent optional results.
    need = {
        "03_scripts": any(k.startswith("scripts/") for k in selection),
        "06_prereg": any(k.startswith("prereg/") for k in selection),
        "00_docs/plan/DIRECTOR_*.md": any(k.startswith("records/DIRECTOR_") for k in selection),
        "07_paper/W0b/T6_*.csv": any(k.startswith("results/16el/T6_") for k in selection),
        "07_paper/W0/*.csv": any(k.startswith("paper/W0/") and k.endswith(".csv") for k in selection),
        "07_paper/W0b/*.csv": any(k.startswith("paper/W0b/") and k.endswith(".csv") for k in selection),
        "07_paper/W0/F*.pdf/png": any(k.startswith("paper/W0/F") and k.endswith((".pdf", ".png")) for k in selection),
        "07_paper/W0b/F*.pdf/png": any(k.startswith("paper/W0b/F") and k.endswith((".pdf", ".png")) for k in selection),
    }
    missing = [src for src in selection.values() if not local_path(root, src).is_file()]
    missing.extend(f"<required family> {name}" for name, exists in need.items() if not exists)
    for name in ("04_runs/EAG_S_eval/provenance.json", "04_runs/EAG_G4P/provenance.json"):
        p = local_path(root, name)
        if p.exists():
            hard(p.is_file(), f"Expected provenance file, found non-file: {name}")
    if missing:
        emit(f"MISSING_FILES_BEGIN count={len(missing)}")
        for item in sorted(missing):
            print(item, flush=True)
        emit("MISSING_FILES_END")
        hard(False, f"{len(missing)} required files/families unavailable")
    entries: list[Entry] = []
    targets: set[str] = set()
    for dst, source in sorted(selection.items()):
        original = local_path(root, source)
        n = original.stat().st_size
        asset = dst.startswith("release_assets/") or n > LIMIT
        if n > LIMIT and not asset:
            hard(False, "Large file routing bug: " + source)
        if asset and not dst.startswith("release_assets/"):
            # A collision-free, reversible name for an automatically moved file.
            final = "release_assets/oversize__" + dst.replace("/", "__")
        else:
            final = dst
        hard(final not in targets, f"Release filename collision: {final}")
        targets.add(final)
        hard(not final.startswith("release_assets/") or n <= GITHUB_ASSET_LIMIT,
             f"Individual GitHub asset exceeds 2 GiB: {source} ({n} bytes)")
        entries.append(Entry(original, final, asset, n))
    emit(f"PREFLIGHT_PASS files={len(entries)} assets={sum(e.asset for e in entries)} "
         f"bytes={sum(e.size for e in entries)} destination_absent=True raw_data=NO")
    return entries


def versions(root: Path) -> tuple[dict[str, str], list[str]]:
    recorded: dict[str, str] = {}
    scanned: list[str] = []
    aliases = {"pytorch": "torch", "pythonversion": "python", "python_version": "python"}

    def walk(obj, path: tuple[str, ...] = ()) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, (*path, str(k)))
        elif isinstance(obj, list):
            for v in obj:
                walk(v, path)
        elif isinstance(obj, (str, int, float)) and path:
            key = re.sub(r"[^a-z0-9_]", "", path[-1].lower())
            if key.endswith("_version"):
                key = key[:-8]
            elif key.startswith("version_"):
                key = key[8:]
            elif key.endswith("version") and key != "version":
                key = key[:-7]
            name = aliases.get(key, key)
            if name in (*DEPENDENCIES, "python"):
                match = re.search(r"(?<!\d)(\d+\.\d+(?:\.\d+)?(?:\.\d+)?)(?!\d)", str(obj))
                if match and name not in recorded:
                    recorded[name] = match.group(1)

    for rel in ("04_runs/EAG_S_eval/provenance.json", "04_runs/EAG_G4P/provenance.json"):
        p = local_path(root, rel)
        if p.is_file():
            try:
                walk(json.loads(p.read_text(encoding="utf-8")))
            except (ValueError, UnicodeDecodeError) as exc:
                hard(False, f"Invalid version-provenance JSON {rel}: {exc}")
            scanned.append(rel)
    return recorded, scanned


def make_requirements(v: dict[str, str]) -> str:
    lines = ["# EIT_EAG dependencies. Unpinned entries: version not reported in frozen provenance."]
    lines.append(f"# Python interpreter: {v.get('python', 'not reported')} (not a pip package)")
    lines.extend(f"{key}=={v[key]}" if key in v else key for key in DEPENDENCIES)
    return "\n".join(lines) + "\n"


def make_license() -> str:
    return """MIT License

Copyright (c) 2026 Quoc Tuan Nguyen Diep, Hoang Nhut Huynh, Trung Nghia Tran, Congo Tak Shing Ching

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def make_citation() -> str:
    return f'''cff-version: 1.2.0
message: "If you use this software, cite this repository and the associated article when published."
title: "{TITLE}"
authors:
  - family-names: "Nguyen Diep"
    given-names: "Quoc Tuan"
  - family-names: "Huynh"
    given-names: "Hoang Nhut"
  - family-names: "Tran"
    given-names: "Trung Nghia"
  - family-names: "Ching"
    given-names: "Congo Tak Shing"
version: 1.0.0
repository-code: "https://github.com/{REPO}"
license: MIT
'''


def make_gitignore() -> str:
    return """# Binary release assets: upload under GitHub release v1.0.0, not Git history.
/release_assets/
__pycache__/
*.pyc
*.pt
*.mat
/data/
.DS_Store
"""


def make_readme(entries: list[Entry], src_hashes: dict[str, str], versions_found: dict[str, str]) -> str:
    scripts = {e.relative.split("/")[-1] for e in entries if e.relative.startswith("scripts/")}

    def actual(*candidates: str) -> str:
        existing = [f"[`{n}`](scripts/{n})" for n in candidates if n in scripts]
        return ", ".join(existing) if existing else "Not included among selected top-level scripts; inspect `scripts/`."

    pipeline = [
        ("Masks", actual("02_s02_masks.py", "20c_x1_masks_oed.py", "13_a1_protocol_mechanism.py")),
        ("Simulation", actual("03_build_sim_v1.py", "03_s03_sim.py", "20b_x1_sim16.py", "20b_x1_sim16_R4.m")),
        ("OED / mechanisms", actual("04_oed_descriptors.py", "13_a1_protocol_mechanism.py", "20c_x1_masks_oed.py")),
        ("Training", actual("16_s_train.py", "21_x2_train.py")),
        ("Simulation evaluation", actual("16b_s_evaluate.py", "21c_x2_evaluate_s42.py")),
        ("H2", actual("16b_s_evaluate.py", "13_a1_protocol_mechanism.py")),
        ("Sealed test", actual("17_g4p_sealed_test.py")),
        ("16-electrode study", actual("20c_x1_masks_oed.py", "21_x2_train.py", "21c_x2_evaluate_s42.py", "24_x2r2_evaluate.py")),
        ("Tables and figures", actual("18_w0_consolidate.py", "18b_w0b_fixes.py")),
    ]
    asset_rows = []
    for e in entries:
        if e.asset:
            src = src_hashes[e.relative]
            asset_rows.append(f"| `{e.relative}` | {e.size:,} | `{src}` |")
    moved = [e for e in entries if e.asset and e.relative.split("/")[-1].startswith("oversize__")]
    blocks = [f"# {TITLE}", "",
        "A single-network architecture processes arbitrary electrode subsets in electrical impedance tomography (EIT). "
        "The study examines electrode-location effects using optimal experimental design (OED) descriptors and "
        "contact-drift augmentation. It includes a preregistered, one-shot sealed evaluation on the 21 KTC2023 "
        "evaluation phantoms, alongside simulation and exploratory 16-electrode analyses. "
        "The sealed data and raw datasets are not distributed in this repository.", "",
        "## Data sources", "",
        "- KTC2023: https://zenodo.org/records/10418802. Download the official Python implementation separately "
        "and place its modules under `scripts/ktc_vendor/` as required by the project scripts. "
        "The third-party KTC source is deliberately excluded from this repository.",
        "- Open 2D EIT dataset: https://fips.fi/open-datasets/eit-datasets/2d-electrical-impedance-tomography-dataset/ "
        "(arXiv:1704.01178); cases 1–22 were used.",
        "- A separate 79-case tank dataset was obtained from Deng et al., *IEEE Transactions on Industrial Electronics* "
        "(2026), DOI: https://doi.org/10.1109/TIE.2026.3675106; request access from the original authors.", "",
        "## Repository contents", "",
        "- `scripts/`: selected top-level Python and MATLAB files, excluding backup copies and third-party modules.",
        "- `prereg/`: preregistration documents and amendments.",
        "- `records/`: frozen run registry, rules, Director records, and the generated release-hash appendix.",
        "- `masks/`: mask batteries, canonical mapping, and OED descriptors.",
        "- `calibration/`: frozen voltage-normalization parameters and simulation moments.",
        "- `results/sealed/`: frozen scoring and sealing records, not raw sealed measurements.",
        "- `results/sim/`: simulation gates and H2 summaries.",
        "- `results/16el/`: 16-electrode exploratory comparison tables.",
        "- `paper/W0/`, `paper/W0b/`: publication tables and figures.",
        "- `release_assets/`: excluded from Git history; release v1.0.0 contains checkpoints and contact libraries.", "",
        "## Pipeline order", "",
        "| Stage | Local script(s) included in this package |", "|---|---|",
        *(f"| {stage} | {names} |" for stage, names in pipeline), "",
        "The scripts retain their original local project-relative assumptions. Reproduction may require obtaining "
        "the external datasets, third-party KTC implementation, and dependencies. "
        "This package does not claim executable end-to-end reproduction without those inputs.", "",
        "## Preregistration and checksums", "",
        "The project run registry is preserved as `records/RUN_REGISTRY.md`. "
        "A release-only appendix at its end records the SHA-256 hash of **each** preregistration file, "
        "without modifying the original project registry. The exact released-file hashes, including asset bytes, "
        "appear in `SHA256SUMS.txt` (the checksum file itself is excluded). "
        "The generated copy of `records/RUN_REGISTRY.md` differs from the project file by this appendix.", "",
        "## v1.0.0 release assets", "",
        "Weights and FEM contact-response libraries are attached to the GitHub release, not committed as Git files. "
        "Verify downloads against these SHA-256 digests:", "",
        "| Asset path | Bytes | SHA-256 |", "|---|---:|---|", *asset_rows, "",
        f"Automatically moved files above 50 MB (decimal): {len(moved)}.", "",
        "## Software versions", "",
        f"Recorded Python interpreter: `{versions_found.get('python', 'not reported')}`. "
        "The Python package requirements are in `requirements.txt`; unreported versions remain unpinned.", "",
        "## Citation", "",
        "Article citation: **placeholder, update when the manuscript is published**.",
        f"Software: Nguyen Diep et al., *{TITLE}*, v1.0.0, "
        f"https://github.com/{REPO}.", "",
        "## License", "",
        "MIT for original repository contents. External datasets and third-party KTC modules retain their own terms. "
        "See `LICENSE`.", "",
    ]
    return "\n".join(blocks)


def prereg_registry_extension(original: str, entries: list[Entry], hashes: dict[str, str]) -> str:
    lines = ["", "", "## GitHub v1.0.0 release appendix: preregistration SHA-256", "",
             "Generated for the public release only. The source RUN_REGISTRY.md is unchanged.", "",
             "| Released preregistration file | SHA-256 |", "|---|---|"]
    for e in entries:
        if e.relative.startswith("prereg/"):
            lines.append(f"| `{e.relative}` | `{hashes[e.relative]}` |")
    return original.rstrip("\n") + "\n" + "\n".join(lines) + "\n"


def copy_checked(source: Path, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    hard(not destination.exists(), f"Duplicate destination {destination}")
    shasrc = digest(source)
    with source.open("rb") as inp, destination.open("xb") as out:
        shutil.copyfileobj(inp, out, length=4 * 1024 * 1024)
        out.flush()
        os.fsync(out.fileno())
    hard(destination.stat().st_size == source.stat().st_size,
         f"Copy size mismatch: {source}")
    hard(digest(destination) == shasrc, f"Copy hash mismatch: {source}")
    hard(digest(source) == shasrc, f"Source modified during copy: {source}")
    return shasrc


def write_new(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as fh:
        fh.write(content.encode("utf-8"))
        fh.flush()
        os.fsync(fh.fileno())


def scan_text(folder: Path) -> dict[str, int]:
    counts = Counter({label: 0 for label in PATTERNS})
    for path in folder.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        if path.suffix.lower() not in TEXT_EXTS and path.name not in GENERATED:
            continue
        # Streaming with tail carry to catch matches across block boundaries.
        with path.open("rb") as stream:
            overlap = b""
            while data := stream.read(4 * 1024 * 1024):
                combined = overlap + data
                cutoff = max(0, len(combined) - 100)
                for label, expr in PATTERNS.items():
                    counts[label] += sum(m.start() < cutoff for m in expr.finditer(combined))
                overlap = combined[cutoff:]
            for label, expr in PATTERNS.items():
                counts[label] += len(expr.findall(overlap))
    return dict(counts)


def contents(folder: Path) -> list[Path]:
    return sorted((p for p in folder.rglob("*") if p.is_file() and ".git" not in p.parts),
                  key=lambda p: p.relative_to(folder).as_posix())


def make_sums(folder: Path) -> str:
    out = []
    for p in contents(folder):
        rel = p.relative_to(folder).as_posix()
        if rel == "SHA256SUMS.txt":
            continue
        out.append(f"{digest(p)}  {rel}")
    return "\n".join(out) + "\n"


def audit(folder: Path) -> tuple[int, int]:
    manifest = folder / "SHA256SUMS.txt"
    hard(manifest.is_file(), "Missing SHA256SUMS.txt")
    text = manifest.read_text(encoding="utf-8").splitlines()
    recorded: dict[str, str] = {}
    for row in text:
        match = re.fullmatch(r"([a-f0-9]{64})  (.+)", row)
        hard(match is not None, f"Malformed SHA256SUMS line: {row[:90]}")
        sha, rel = match.groups()
        hard(rel not in recorded and rel != "SHA256SUMS.txt", f"Duplicate/self checksum: {rel}")
        hard(allowed(rel), f"Unsafe manifest file: {rel}")
        recorded[rel] = sha
    found = {p.relative_to(folder).as_posix(): p for p in contents(folder)
             if p.name != "SHA256SUMS.txt"}
    hard(set(recorded) == set(found),
         f"Manifest coverage mismatch, missing={sorted(set(found)-set(recorded))}, "
         f"extra={sorted(set(recorded)-set(found))}")
    for rel, sha in recorded.items():
        hard(digest(found[rel]) == sha, f"SHA mismatch in release: {rel}")
    for rel in found:
        hard(not rel.startswith(("01_data_real/", "02_data_sim/", "scripts/ktc_vendor/"))
             and "evaluationdata" not in rel.lower(), f"Forbidden content path: {rel}")
    assets = [p for rel, p in found.items() if rel.startswith("release_assets/")]
    hard(len(assets) == len(REQUIRED_ASSETS) + sum(
        rel.startswith("release_assets/oversize__") for rel in found),
         "Release-asset accounting mismatch")
    hard((folder / ".gitignore").read_text(encoding="utf-8").find("/release_assets/") >= 0,
         "Asset exclusion absent from .gitignore")
    return len(found), len(assets)


def package(root: Path, dest: Path) -> None:
    entries = preflight(root, dest)
    ver, provenance_paths = versions(root)
    stage = dest.with_name("." + dest.name + ".staging")
    hard(not stage.exists() and not stage.is_symlink(),
         f"Staging directory already exists: {stage}")
    stage.mkdir(parents=True, exist_ok=False)
    try:
        src_hashes: dict[str, str] = {}
        for e in entries:
            src_hashes[e.relative] = copy_checked(e.source, stage / e.relative)
        # Preserve original source, amend release copy only with per-file prereg hashes.
        registry = stage / "records/RUN_REGISTRY.md"
        base_registry = registry.read_text(encoding="utf-8")
        replacement = prereg_registry_extension(base_registry, entries, src_hashes)
        tmp = registry.with_suffix(".release-tmp")
        write_new(tmp, replacement)
        os.replace(tmp, registry)
        write_new(stage / "LICENSE", make_license())
        write_new(stage / "CITATION.cff", make_citation())
        write_new(stage / "requirements.txt", make_requirements(ver))
        write_new(stage / ".gitignore", make_gitignore())
        write_new(stage / "README.md", make_readme(entries, src_hashes, ver))
        sensitive = scan_text(stage)
        write_new(stage / "SHA256SUMS.txt", make_sums(stage))
        total_files, num_assets = audit(stage)
        # Check source content unchanged after all processing; never modify source.
        for e in entries:
            hard(digest(e.source) == src_hashes[e.relative],
                 f"Project input mutated while packaging: {e.source}")
        # Atomic directory publication on the same Windows volume.
        hard(not dest.exists() and not dest.is_symlink(),
             "Destination created concurrently: " + str(dest))
        os.replace(stage, dest)
        assert audit(dest) == (total_files, num_assets)
        total_bytes = sum(p.stat().st_size for p in contents(dest))
        print("PACK_REPORT_BEGIN")
        print("status=PACK_PASS")
        print(f"repository={REPO} release={TAG} public_upload=NOT_PERFORMED")
        print(f"files_copied={len(entries)} files_total={total_files + 1}")
        print(f"total_bytes={total_bytes} total_MiB={total_bytes / 1024**2:.3f}")
        print(f"release_assets={num_assets} >50MB_moved={sum(e.asset and e.size > LIMIT for e in entries)}")
        print(f"provenance_for_requirements={len(provenance_paths)} versions_pinned={len(set(ver) & set(DEPENDENCIES))}")
        for label, number in sensitive.items():
            print(f"text_scan[{label}]={number}")
        print("text_scan_action=REPORT_ONLY_NO_EDITS")
        print("check_missing_files=PASS")
        print("check_no_raw_dataset_or_vendor=PASS")
        print("check_no_EvaluationData_paths=PASS")
        print("check_asset_gitignore=PASS")
        print("check_all_copy_SHA256=PASS")
        print("check_manifest_SHA256=PASS")
        print("check_source_read_only=PASS")
        print("PACK_REPORT_END", flush=True)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def self_test() -> None:
    hard(skipped(Path("abc_BACKUP.py")) and skipped(Path("foo_R0_bar.m")), "skip rules")
    hard(not allowed("01_data_real/a.csv") and not allowed("03_scripts/ktc_vendor/KTC.py")
         and not allowed("results/EvaluationData_full/file.csv"), "forbidden source guard")
    hard(allowed("results/sealed/provenance.json"), "frozen results allowed")
    with tempfile.TemporaryDirectory(prefix="eag_pack_test_") as base:
        p = Path(base) / "scan.txt"
        p.write_bytes(b"test@gmail.com path D:/test D:\\test contact@mail.nchu.edu.tw\n")
        got = scan_text(Path(base))
        hard(all(got[key] == 1 for key in PATTERNS), f"scan mismatch: {got}")
        p.unlink()
        write_new(Path(base)/"LICENSE", "testing\n")
        write_new(Path(base)/".gitignore", make_gitignore())
        write_new(Path(base)/"release_assets"/"dummy.pt", "binaryfixture")
        write_new(Path(base)/"SHA256SUMS.txt", make_sums(Path(base)))
        # Audit is intentionally strict for the actual expected asset count.
        records = (Path(base)/"SHA256SUMS.txt").read_text().splitlines()
        hard(len(records) == 3, "self-test SHA manifest")
    emit("SELF_TEST_PASS forbidden_paths=True filters=True sha=True scan_patterns=4 stdlib_only=True")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
    elif args.preflight:
        preflight(ROOT, DEST)
    elif args.audit:
        n, a = audit(DEST)
        emit(f"FINAL_AUDIT_PASS hashed_files={n} assets={a}")
    else:
        package(ROOT, DEST)
        emit("PACKAGE_COMPLETE")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        emit("FAILED " + str(exc))
        raise
