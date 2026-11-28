#!/usr/bin/env python3
"""Create migration records and check evidence gates; never run model commands."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys


BASE_GATES = ("baseline", "compatibility", "implementation", "load",
              "precision", "performance", "rollback")
NUMERIC_GATES = {"precision", "performance", "resume"}


def required_gates(scope):
    """Derive required gates from scope, rather than trusting supplied gates."""
    if not isinstance(scope, dict) or scope.get("workload") not in {"inference", "train", "resume"}:
        raise ValueError("scope.workload must be inference, train or resume")
    for key in ("distributed", "topology_changed"):
        if not isinstance(scope.get(key), bool):
            raise ValueError(f"scope.{key} must be boolean")
    gates = list(BASE_GATES)
    if scope["workload"] in {"train", "resume"}:
        gates.append("train_step")
    if scope["workload"] == "resume":
        gates.append("resume")
    if scope["distributed"] or scope["topology_changed"]:
        gates.append("distributed")
    return gates


def digest(path):
    """Hash large evidence files without loading them into memory."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def new_case(model, source, target, workload, distributed=False, topology_changed=False):
    scope = {"workload": workload, "distributed": distributed, "topology_changed": topology_changed}
    gates = {}
    for name in required_gates(scope):
        gates[name] = {"status": "pending", "evidence": [], "metrics": [],
                       "next_action": ""}
    return {"schema_version": 2, "model": model, "source_revision": source,
            "target_revision": target, "scope": scope, "scope_confirmed": False, "gates": gates}


def text_present(value):
    return isinstance(value, str) and bool(value.strip())


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def gate_issues(name, gate, root):
    """Return blockers for one gate, including missing or altered evidence."""
    if gate is None:
        return ["required gate missing"]
    if not isinstance(gate, dict):
        raise ValueError(f"gates.{name} must be an object")
    status = gate.get("status")
    if status not in {"pending", "blocked", "fail", "pass"}:
        raise ValueError(f"gates.{name}.status is invalid")
    issues = []
    if status != "pass":
        issues.append(f"status={status}")
        if not text_present(gate.get("next_action")):
            issues.append("missing next_action")

    evidence = gate.get("evidence")
    if not isinstance(evidence, list):
        raise ValueError(f"gates.{name}.evidence must be a list")
    if status == "pass" and not evidence:
        issues.append("nonempty evidence list required")
    for item in evidence:
        if not isinstance(item, dict):
            raise ValueError(f"gates.{name}.evidence item must be an object")
        relative = item.get("path")
        if not text_present(relative):
            issues.append("missing evidence path")
            continue
        candidate = (root / relative).resolve()
        if Path(relative).is_absolute() or not candidate.is_relative_to(root):
            issues.append(f"evidence must stay within case directory: {relative}")
            continue
        if not candidate.is_file() or candidate.stat().st_size == 0:
            issues.append(f"missing or empty evidence: {relative}")
            continue
        expected = item.get("sha256")
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            issues.append(f"invalid sha256: {relative}")
        elif digest(candidate) != expected:
            issues.append(f"evidence hash mismatch: {relative}")
        if item.get("kind") not in {"measured", "dry_run", "synthetic"}:
            issues.append(f"invalid evidence kind: {relative}")
        elif status == "pass" and item.get("kind") != "measured":
            issues.append(f"evidence is not measured: {relative}")

    metrics = gate.get("metrics", [])
    if not isinstance(metrics, list):
        raise ValueError(f"gates.{name}.metrics must be a list")
    if status == "pass" and name in NUMERIC_GATES and not metrics:
        issues.append("at least one numeric acceptance metric required")
    seen = set()
    for metric in metrics:
        if not isinstance(metric, dict):
            raise ValueError(f"gates.{name}.metrics item must be an object")
        label = metric.get("name")
        if not text_present(label) or not text_present(metric.get("unit")):
            issues.append("metric name and unit required")
            continue
        if label in seen:
            issues.append(f"duplicate metric: {label}")
        seen.add(label)
        value, limit, op = metric.get("value"), metric.get("limit"), metric.get("op")
        if not finite_number(value) or not finite_number(limit) or op not in {"<=", ">="}:
            issues.append(f"invalid metric: {label}")
        elif not (value <= limit if op == "<=" else value >= limit):
            issues.append(f"threshold failed: {label}: {value} {op} {limit}")

    return issues


def check_case(case, root):
    """Check structural evidence, not the truth or sufficiency of its contents."""
    root = Path(root).resolve()
    if not isinstance(case, dict):
        raise ValueError("case must be an object")
    version = case.get("schema_version")
    if not isinstance(version, int) or isinstance(version, bool) or version != 2:
        raise ValueError("schema_version must be 2")
    required = required_gates(case.get("scope"))
    gates = case.get("gates")
    if not isinstance(gates, dict):
        raise ValueError("gates must be an object")
    unknown = set(gates) - set(required)
    if unknown:
        raise ValueError(f"unexpected gates for scope: {sorted(unknown)}")
    technical = {}
    if case.get("scope_confirmed") is not True:
        technical["scope"] = ["confirm workload and source/target topology before acceptance"]
    if not text_present(case.get("model")):
        technical["model"] = ["model is required"]
    for key in ("source_revision", "target_revision"):
        if not isinstance(case.get(key), str) or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", case[key]):
            technical[key] = ["full immutable commit ID required"]
    for name in required:
        problems = gate_issues(name, gates.get(name), root)
        if problems:
            technical[name] = problems
    state = "INCOMPLETE" if technical else "ACCEPTED"
    return {"state": state, "technical_issues": technical,
            "limitation": "Checks records, hashes and thresholds; does not authenticate evidence or run models."}



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init")
    for name in ("out", "model", "source", "target"):
        init.add_argument(f"--{name}", required=True)
    init.add_argument("--workload", choices=("inference", "train", "resume"), required=True)
    init.add_argument("--distributed", action="store_true")
    init.add_argument("--topology-changed", action="store_true")
    check = sub.add_parser("check")
    check.add_argument("case", type=Path)
    hashed = sub.add_parser("digest")
    hashed.add_argument("file", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "init":
            record = (Path(__file__).resolve().parents[1] / "assets/record-template.md").read_text(encoding="utf-8")
            case = new_case(args.model, args.source, args.target, args.workload,
                            args.distributed, args.topology_changed)
            out = Path(args.out)
            out.mkdir(parents=True, exist_ok=False)
            (out / "evidence").mkdir()
            (out / "case.json").write_text(json.dumps(case, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            (out / "record.md").write_text(record, encoding="utf-8")
            print(out / "case.json")
            return 0
        if args.command == "digest":
            print(digest(args.file))
            return 0
        case = json.loads(args.case.read_text(encoding="utf-8"))
        result = check_case(case, args.case.parent)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 1 if result["state"] == "INCOMPLETE" else 0
    except (OSError, ValueError, TypeError, OverflowError) as error:
        print(f"input error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
