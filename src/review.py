"""Precision of the ranked alerts from the analyst's own confirm/reject decisions.

Reads outputs/decisions.jsonl (written by app.py) and reports, per site and analysis run:

  P@K = confirmed / (confirmed + rejected) among the alerts ranked <= K that were reviewed.

Definitions (fixed before computing):
  - Only reviewed alerts count: an alert without a decision is left out of P@K, so P@K is the
    analyst's precision on what they looked at. Coverage (reviewed / alerts in the top K) is
    reported next to it, because a P@20 from 3 reviews is weak evidence.
  - The file is append-only; for each alert the latest decision wins.
  - A run is (site, before_date, after_date, model). Re-analysis can change ranks, so runs
    are never mixed. The run matching the current outputs/<site>_objects.json is marked.
  - False alarm rate in the top K = 1 - P@K (CLAUDE.md target: under 20%).

Rejection by radar support -- cloudy The Line pair only (site the_line_west_cloudy).
Defined on 2026-11-23 before any decision on this pair was made:
  - Alerts: optical alerts ranked <= 20 in the current run of the pair (same dates and model),
    that the analyst reviewed (latest decision per alert). Radar-only alerts are excluded.
  - Radar support per alert comes from the pair's radar result (<prefix>_radar.json,
    "radar_supported": >= 25% of the alert's pixels are radar change), not from what the screen
    showed, so it is the same whether the source column was hidden or not.
  - For supported and for unsupported alerts: reviewed, rejected, rejection share = rejected /
    reviewed. Also reported: how many of those decisions were made with the source column hidden
    ("source_hidden" in the decision record), and a weak-sample flag when a group has < 5 reviews.

Usage:  python -m src.review [--path outputs/decisions.jsonl] [--k 10 20]
-> prints a table and writes outputs/review_precision.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from src.data import ROOT, site_paths

OUTPUT_DIR = ROOT / "outputs"
DEFAULT_PATH = OUTPUT_DIR / "decisions.jsonl"
CLOUDY_SITE = "the_line_west_cloudy"
CLOUDY_TOP_K = 20
WEAK_SAMPLE = 5


def latest_decisions(path: Path) -> list[dict]:
    latest: dict[str, dict] = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            print(f"warning: line {n} is not valid JSON, skipped")
            continue
        latest[rec["alert_id"]] = rec
    return list(latest.values())


def current_run(site: str) -> tuple | None:
    """(before, after, model, n_objects) of the results the app shows now, if any."""
    sp = site_paths(site)
    objects = sp["out"] / f"{sp['prefix']}_objects.json"
    model = sp["out"] / f"{sp['prefix']}_model.json"
    if not (objects.exists() and model.exists()):
        return None
    o = json.loads(objects.read_text(encoding="utf-8"))
    m = json.loads(model.read_text(encoding="utf-8"))
    return o["before_date"], o["after_date"], m["model"], o["n_objects"]


def precision_by_run(decisions: list[dict], ks: list[int]) -> list[dict]:
    runs: dict[tuple, list[dict]] = defaultdict(list)
    for d in decisions:
        runs[(d["site"], d["before_date"], d["after_date"], d["model"])].append(d)

    rows = []
    for (site, before, after, model), recs in sorted(runs.items()):
        cur = current_run(site)
        is_current = cur is not None and cur[:3] == (before, after, model)
        n_objects = cur[3] if is_current else None
        row = {"site": site, "before_date": before, "after_date": after, "model": model,
               "current_run": is_current, "reviewed_total": len(recs)}
        for k in ks:
            # radar-only alerts (rank "R1", ...) are not in the optical severity ranking, so not in P@K
            top = [r for r in recs if isinstance(r["rank"], int) and r["rank"] <= k]
            confirmed = sum(r["decision"] == "confirmed" for r in top)
            in_top = min(k, n_objects) if n_objects is not None else k
            row[f"top{k}"] = {
                "reviewed": len(top), "alerts_in_top": in_top, "coverage": round(len(top) / in_top, 3) if in_top else None,
                "confirmed": confirmed, "rejected": len(top) - confirmed,
                "precision": round(confirmed / len(top), 3) if top else None,
                "false_alarm_rate": round(1 - confirmed / len(top), 3) if top else None,
            }
        rows.append(row)
    return rows


def rejection_by_radar_support(decisions: list[dict], site: str = CLOUDY_SITE, k: int = CLOUDY_TOP_K) -> dict | None:
    """Rejection share among radar-supported vs unsupported top-k alerts the analyst reviewed (see docstring)."""
    cur = current_run(site)
    sp = site_paths(site)
    radar_path = sp["out"] / f"{sp['prefix']}_radar.json"
    objects_path = sp["out"] / f"{sp['prefix']}_objects.json"
    if cur is None or not radar_path.exists():
        return None
    radar = json.loads(radar_path.read_text(encoding="utf-8"))
    if radar.get("status") == "skipped":
        return {"site": site, "status": "radar skipped", "groups": {}}
    by_rank_id = {o["rank"]: o["id"] for o in json.loads(objects_path.read_text(encoding="utf-8"))["objects"]}
    supported = {o["id"]: o["radar_supported"] for o in radar["objects"]}
    recs = [d for d in decisions if d["site"] == site and (d["before_date"], d["after_date"], d["model"]) == cur[:3]
            and isinstance(d["rank"], int) and d["rank"] <= k]
    groups = {}
    for name, flag in (("radar_supported", True), ("radar_unsupported", False)):
        g = [d for d in recs if supported.get(by_rank_id.get(d["rank"])) is flag]
        rejected = sum(d["decision"] == "rejected" for d in g)
        groups[name] = {"reviewed": len(g), "rejected": rejected,
                        "rejection_share": round(rejected / len(g), 3) if g else None,
                        "source_hidden": sum(bool(d.get("source_hidden")) for d in g),
                        "weak_sample": len(g) < WEAK_SAMPLE}
    top_ids = [by_rank_id[r] for r in sorted(by_rank_id) if r <= k]
    return {"site": site, "run": list(cur[:3]), "radar_status": radar.get("status"), "radar_method": radar.get("method"),
            "top_k": k, "supported_in_top_k": sum(bool(supported.get(i)) for i in top_ids),
            "unsupported_in_top_k": sum(not supported.get(i) for i in top_ids), "groups": groups}


def _fmt(v: float | None, pct: bool = True) -> str:
    return "-" if v is None else (f"{v:.0%}" if pct else f"{v:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="P@K per site from analyst decisions.")
    parser.add_argument("--path", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--k", type=int, nargs="+", default=[10, 20])
    args = parser.parse_args()

    if not args.path.exists():
        print(f"no decisions yet: {args.path} does not exist (confirm/reject alerts in the app first)")
        return
    decisions = latest_decisions(args.path)
    if not decisions:
        print(f"no decisions in {args.path}")
        return
    rows = precision_by_run(decisions, args.k)

    head = "".join(f"{'P@' + str(k):>8}{'reviewed':>13}{'FA':>7}" for k in args.k)
    print(f"{'site':<18}{'run (before -> after, model)':<36}{'cur':>4}{head}")
    for r in rows:
        cells = "".join(f"{_fmt(r[f'top{k}']['precision']):>8}"
                        f"{str(r[f'top{k}']['reviewed']) + '/' + str(r[f'top{k}']['alerts_in_top']):>13}"
                        f"{_fmt(r[f'top{k}']['false_alarm_rate']):>7}" for k in args.k)
        model = r["model"].replace("fc_siam_diff_4band_", "").removesuffix(".pt")
        run = f"{r['before_date']} -> {r['after_date']}, {model}"
        print(f"{r['site']:<18}{run:<36}{'*' if r['current_run'] else '':>4}{cells}")
    print(f"\nP@K = confirmed / reviewed among alerts ranked <= K; unreviewed alerts are not counted.")
    print(f"reviewed = reviewed / alerts in the top K (coverage). FA = 1 - P@K. * = run shown in the app now.")
    print(f"{len(decisions)} alerts with a decision (latest decision per alert) from {args.path}")

    rej = rejection_by_radar_support(decisions)
    if rej is not None:
        print(f"\nRejection by radar support - {rej['site']} (top {CLOUDY_TOP_K}, current run, radar "
              f"{rej.get('radar_method')} {rej.get('radar_status')}; in the top {CLOUDY_TOP_K}: "
              f"{rej.get('supported_in_top_k')} supported, {rej.get('unsupported_in_top_k')} unsupported)")
        print(f"{'group':<20}{'reviewed':>10}{'rejected':>10}{'rejection share':>17}{'source hidden':>15}")
        for gname, g in rej["groups"].items():
            print(f"{gname:<20}{g['reviewed']:>10}{g['rejected']:>10}{_fmt(g['rejection_share']):>17}"
                  f"{g['source_hidden']:>15}{'   weak sample (< 5)' if g['weak_sample'] else ''}")

    OUTPUT_DIR.mkdir(exist_ok=True)
    out = OUTPUT_DIR / "review_precision.json"
    out.write_text(json.dumps({"source": str(args.path), "definition": __doc__.split("Usage:")[0].strip(),
                               "runs": rows, "rejection_by_radar_support": rej}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
