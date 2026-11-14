from pathlib import Path
from datetime import datetime, timezone
from importlib.machinery import ModuleSpec
import hashlib
import importlib.util
import json
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
SELF = Path(__file__).resolve()

ZERO = ROOT / "03_scripts/08_zero_valid_resume.py"
FAST = ROOT / "03_scripts/08_fast_resume.py"
S08 = ROOT / "03_scripts/08_classical_battery.py"
VENDOR = ROOT / "03_scripts/ktc_vendor/KTCScoring.py"

RUN = ROOT / "04_runs/EAG_S08_classical"
PREFLIGHT = RUN / "zero_valid_fallback_preflight.json"


def hard(condition, message):
    if not condition:
        raise RuntimeError("HARD_STOP: " + message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_previous_audit():
    hard(PREFLIGHT.is_file(), "Fallback preflight audit missing")

    audit = json.loads(
        PREFLIGHT.read_text(encoding="utf-8")
    )

    expected = {
        "fallback_launcher_sha256": sha(ZERO),
        "launcher_sha256": sha(FAST),
        "script_sha256": sha(S08),
        "vendor_scoring_sha256": sha(VENDOR),
    }

    for key, value in expected.items():
        hard(
            audit.get(key) == value,
            f"Previous audit SHA mismatch: {key}",
        )

    hard(
        audit.get("status")
        == "ZERO_IMAGE_FALLBACK_PREFLIGHT_PASS",
        "Fallback preflight not PASS",
    )

    manifest = audit["baseline_artifacts"]

    for relative_path, digest in manifest.items():
        path = ROOT / relative_path
        hard(
            path.is_file() and sha(path) == digest,
            "Committed artifact changed: " + relative_path,
        )

    hard(
        len(manifest) >= 240,
        "Expected 120 shards and 120 predictions",
    )

    print(
        "S08_SPEC_GUARD_BASELINE_SHA_PASS",
        f"artifacts={len(manifest)}",
        flush=True,
    )


def main():
    verify_previous_audit()

    original_find_spec = importlib.util.find_spec
    repairs = {"count": 0}

    def guarded_find_spec(name, package=None):
        if name == "KTCcircmesh":
            module = sys.modules.get(name)

            if (
                module is not None
                and getattr(module, "__spec__", None) is None
            ):
                # The original S08 script inserted a stub
                # during the first runpy execution.
                # Preserve that module and give it valid
                # import metadata for the second execution.
                module.__spec__ = ModuleSpec(
                    name, loader=None
                )

                repairs["count"] += 1

                print(
                    "S08_KTCCIRCMESH_SPEC_REPAIRED",
                    flush=True,
                )

        return original_find_spec(name, package)

    importlib.util.find_spec = guarded_find_spec

    stamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S%fZ")

    audit_path = RUN / (
        f"ktccircmesh_specguard_execution_{stamp}.json"
    )

    record = {
        "started_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "status": "STARTED",
        "wrapper_sha256": sha(SELF),
        "zero_launcher_sha256": sha(ZERO),
        "fast_launcher_sha256": sha(FAST),
        "original_s08_sha256": sha(S08),
        "vendor_scoring_sha256": sha(VENDOR),
        "previous_preflight_sha256": sha(PREFLIGHT),
        "fix": (
            "Assign ModuleSpec to existing KTCcircmesh "
            "stub only when __spec__ is None"
        ),
        "source_files_modified": False,
    }

    try:
        print(
            "S08_SPEC_GUARD_RESUME_START",
            flush=True,
        )

        runpy.run_path(
            str(ZERO),
            run_name="__main__",
        )

    except BaseException as exc:
        record["status"] = "FAILED"
        record["exception"] = (
            f"{type(exc).__name__}: {exc}"
        )
        raise

    else:
        record["status"] = "FINISHED"

    finally:
        record["finished_utc"] = datetime.now(
            timezone.utc
        ).isoformat()
        record["module_spec_repairs"] = repairs["count"]

        with audit_path.open("x", encoding="utf-8") as f:
            json.dump(
                record,
                f,
                indent=2,
                sort_keys=True,
            )

        print(
            "S08_SPEC_GUARD_EXECUTION",
            f"status={record['status']}",
            f"repairs={repairs['count']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
