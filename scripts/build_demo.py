"""Build the offline replay page, demo/index.html, from stored runs.

    python scripts/build_demo.py                     # uses demo/trips.yaml
    python scripts/build_demo.py my-trips.yaml --out somewhere/

The trips file names an experiment config (it says where the runs and the dataset live) and the
one-day runs to replay. The script reads each run's record, score and event log through the same
storage layer as the experiments, turns every tool call into a replay step, and writes:

    demo/demo_data.json   the replay data
    demo/index.html       demo/template.html with that data inlined: one file, no server, works offline

Map positions come from the seeded generator in scripts/generate_synthetic_data.py, so they match the
places the travel times were made from. Places it does not know (another dataset) are placed around
their neighbourhood.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import zlib
from pathlib import Path

import yaml

from trip_agent.checker.consistency import BeliefView, check_itinerary
from trip_agent.env.facts import true_facts
from trip_agent.env.models import Catalog, Scenario, format_clock
from trip_agent.runner.experiment import ExperimentConfig, load_dataset
from trip_agent.storage.base import Repository, make_repository
from trip_agent.tools.environment import TOOL_SPECS

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "demo" / "template.html"


class DemoError(ValueError):
    pass


# ---------------------------------------------------------------- map layout


def _generator():
    spec = importlib.util.spec_from_file_location(
        "trip_data_generator", ROOT / "scripts" / "generate_synthetic_data.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def layout(catalog: Catalog) -> tuple[list[dict], dict[str, list[float]]]:
    """Places with x, y map positions, and the neighbourhood centres."""
    gen = _generator()
    _, positions = gen.build_catalog(random.Random(gen.SEED))
    hoods = {name: list(xy) for name, xy in gen.NEIGHBORHOODS.items()}
    places = []
    for p in catalog.places.values():
        if p.id in positions:
            x, y = positions[p.id]
        else:  # not from the generator: a stable spot near its neighbourhood centre
            cx, cy = hoods.get(p.neighborhood, (0.0, 0.0))
            h = zlib.crc32(p.id.encode())
            x, y = cx + ((h % 61) - 30) / 100, cy + (((h // 61) % 61) - 30) / 100
        places.append({"id": p.id, "n": p.name, "k": p.kind, "h": p.neighborhood, "x": round(x, 3), "y": round(y, 3)})
    return places, hoods


# ---------------------------------------------------------------- wording


def _short(s, n=130) -> str:
    s = " ".join(str(s or "").split())
    return s if len(s) <= n else s[: n - 1] + "…"


def _money(v) -> str:
    v = float(v)
    return f"${v:.0f}" if v.is_integer() else f"${v:.2f}"


def _fmt(key: str, v):
    """A fact value as the page shows it: clock times as HH:MM, prices rounded."""
    if v is None or isinstance(v, str):
        return v
    if key.endswith(("open_time", "close_time")):
        return format_clock(int(v))
    return round(v, 2) if isinstance(v, float) else v


def _places_of(key: str) -> list[str]:
    return key.split(":")[1:] if key.startswith("travel:") else [key.rsplit(".", 1)[0]]


class Words:
    """Plain-language lines for tool calls and results, using place names."""

    def __init__(self, catalog: Catalog):
        self.catalog = catalog

    def name(self, place_id) -> str:
        place = self.catalog.places.get(str(place_id))
        return place.name if place else str(place_id)

    def value(self, key: str, v) -> str:
        v = _fmt(key, v)
        if key.startswith("travel:"):
            return f"{v} min"
        return _money(v) if key.rsplit(".", 1)[1].startswith("price") else str(v)

    def fact(self, key: str, v) -> str:
        v = _fmt(key, v)
        if key.startswith("travel:"):
            a, b = _places_of(key)
            return f"{self.name(a)} → {self.name(b)} {v} min"
        place, field = key.rsplit(".", 1)
        if field == "open_time":
            return f"{self.name(place)} opens {v}"
        if field == "close_time":
            return f"{self.name(place)} closes {v}"
        if field.startswith("price"):
            return f"{self.name(place)} costs {_money(v)}" + ("/night" if field.endswith("night") else "/person")
        return f"{key} = {v}"

    @staticmethod
    def call(tool: str, args: dict | None) -> str:
        def arg(v):
            return '"' + _short(v, 70) + '"' if isinstance(v, str) else json.dumps(v, ensure_ascii=False)

        return f"{tool}(" + ", ".join(f"{k}={arg(v)}" for k, v in (args or {}).items()) + ")"

    def result(self, tool: str, res: dict) -> list[str]:
        if "error" in res:
            return ["error: " + _short(res["error"], 150)]
        lines: list[str] = []
        if tool == "search_places":
            found = res.get("results", [])
            lines.append(f"{len(found)} place{'s' if len(found) != 1 else ''} found")
            for r in found[:6]:
                bits = [r.get("name", r.get("id")), r.get("neighborhood")]
                if r.get("open"):
                    bits.append(f"{r['open']}–{r.get('close')}")
                if r.get("price_per_person") is not None:
                    bits.append(_money(r["price_per_person"]) + "/person")
                if r.get("price_per_night") is not None:
                    bits.append(_money(r["price_per_night"]) + "/night")
                lines.append(" · ".join(str(b) for b in bits if b))
            if len(found) > 6:
                lines.append(f"… and {len(found) - 6} more")
        elif tool == "get_travel_time":
            cost = res.get("transit_cost_per_person")
            lines.append(
                f"{self.name(res.get('from'))} → {self.name(res.get('to'))}: {res.get('minutes')} min"
                + (f", {_money(cost)}/person" if cost else "")
            )
        elif tool == "set_hotel":
            hotel = self.name(res.get("hotel_id"))
            lines.append(f"hotel set: {hotel} · {res.get('nights')} night · {res.get('rooms_needed')} room")
        elif tool in ("add_item", "move_item"):
            it = res.get("added") or res.get("moved") or {}
            verb = "added" if tool == "add_item" else "moved"
            lines.append(f"{verb} {it.get('item_id')}: {it.get('name')} {it.get('start')}–{it.get('end')}")
            for conflict in res.get("conflicts") or []:
                lines.append("⚠ conflict: " + _short(conflict, 110))
            legs = res.get("travel") or []
            if legs:
                lines.append(
                    "travel: "
                    + " · ".join(
                        f"{'in' if leg['to'] == it.get('place_id') else 'out'} {leg['minutes']} min" for leg in legs
                    )
                )
            if not res.get("conflicts"):
                lines.append("✓ no conflicts")
        elif tool == "remove_item":
            lines.append(f"removed {res.get('removed')}")
        elif tool == "view_itinerary":
            for day in res.get("days", []):
                for it in day.get("items", []):
                    lines.append(f"{it.get('start')}–{it.get('end')} {it.get('name')}")
            if not any(day.get("items") for day in res.get("days", [])):
                lines.append("plan is empty")
            missing = res.get("required_attractions_missing") or []
            if missing:
                lines.append("still missing: " + ", ".join(self.name(m) for m in missing))
        elif tool == "check_itinerary":
            met = f" · {res['satisfied']} rules met" if res.get("satisfied") else ""
            lines.append(("passes" if res.get("valid") else "does not pass") + met)
            for v in (res.get("violations") or [])[:4]:
                lines.append(f"✗ {v.get('check')}: " + _short(v.get("message"), 100))
            if res.get("estimated_total_cost") is not None:
                parts = ", ".join(f"{k} {_money(v)}" for k, v in (res.get("cost_breakdown") or {}).items())
                lines.append(f"cost {_money(res['estimated_total_cost'])}" + (f" ({parts})" if parts else ""))
        elif tool == "verify_fact":
            key = res.get("fact_key")
            if key:
                lines.append("true value: " + self.fact(key, res.get("verified_value")))
                if res.get("matches_observed"):
                    lines.append("✓ same as the search said")
                else:
                    lines.append(
                        f"✗ search said {self.value(key, res.get('previously_observed'))}, so the search was wrong"
                    )
        elif tool == "finish":
            lines.append("finished" if res.get("finished") else "not finished")
        return lines[:9]


# ---------------------------------------------------------------- one run -> replay steps


def _item(d: dict) -> dict:
    return {
        "id": d.get("item_id"),
        "p": d.get("place_id"),
        "st": d.get("start"),
        "en": d.get("end"),
        "m": d.get("meal_type"),
    }


def replay_steps(record, events: list[dict], words: Words, truth: dict) -> list[dict]:
    """Every tool call (and refusal) as one step: what the model wrote, the call, the answer, and map effects."""
    altered = set(record.corruption.altered)
    lies_at: dict[int, list[dict]] = {}
    for key, step in record.observed_step.items():
        if key in altered:
            lie = {"k": "lie", "key": key, "ids": _places_of(key), "shown": _fmt(key, record.observed[key])}
            lie["truth"] = _fmt(key, truth.get(key))
            lies_at.setdefault(step, []).append(lie)
    steps: list[dict] = []
    say, meta = "", None
    for e in events:
        kind = e.get("type")
        if kind == "llm":
            say = _short(e.get("content"), 900)
            meta = {
                "ms": round(e.get("latency_ms") or 0),
                "tin": e.get("prompt_tokens"),
                "tout": e.get("completion_tokens"),
            }
            continue
        if kind == "repair" and steps:
            key = e["conflict"].split(":", 1)[1]
            steps[-1]["fx"].append({"k": "repair", "rm": e["removed"], "down": e["downstream"], "key": key})
            continue
        if kind == "refused":
            reason = _short(e.get("reason"), 150)
            steps.append(
                {
                    "s": e["step"],
                    "t": e["tool"],
                    "txt": "refused: " + _short(e.get("reason"), 90),
                    "say": say,
                    "m": meta,
                    "call": words.call(e["tool"], e.get("args")),
                    "res": ["refused: " + reason, "charged one call" if e.get("charged") else "no call charged"],
                    "fx": [{"k": "refused", "why": reason}],
                }
            )
            say, meta = "", None
            continue
        if kind != "tool":
            continue
        tool, res = e["tool"], e.get("result") or {}
        fx: list[dict] = []
        txt = tool
        if "error" in res:
            txt = f"{tool}: error"
            fx.append({"k": "error", "msg": _short(res["error"], 90)})
        elif tool == "search_places":
            found = res.get("results", [])
            fx.append({"k": "focus", "ids": [p["id"] for p in found][:8]})
            txt = f"search: {len(found)} places"
        elif tool == "get_travel_time":
            fx.append({"k": "leg", "a": res.get("from"), "b": res.get("to"), "min": res.get("minutes")})
            txt = f"travel {res.get('from')} → {res.get('to')}: {res.get('minutes')} min"
        elif tool == "verify_fact":
            key = res.get("fact_key")
            if key:
                wrong = res.get("matches_observed") is False
                fx.append(
                    {
                        "k": "verify",
                        "key": key,
                        "ids": _places_of(key),
                        "shown": _fmt(key, res.get("previously_observed")),
                        "truth": _fmt(key, res.get("verified_value")),
                        "wrong": wrong,
                    }
                )
                txt = f"verify {key}: {res.get('verified_value')}" + (" (search was wrong)" if wrong else "")
        elif tool == "set_hotel":
            fx.append({"k": "hotel", "id": res.get("hotel_id")})
            txt = f"hotel {res.get('hotel_id')}"
        elif tool in ("add_item", "move_item"):
            it = _item(res.get("added") or res.get("moved") or {})
            fx.append({"k": "add" if tool == "add_item" else "move", "item": it})
            for leg in res.get("travel") or []:
                fx.append({"k": "leg", "a": leg["from"], "b": leg["to"], "min": leg["minutes"]})
            verb = "add" if tool == "add_item" else "move"
            txt = f"{verb} {it['id']} {it['p']} {it['st']}–{it['en']}"
        elif tool == "remove_item":
            fx.append({"k": "rm", "id": res.get("removed")})
            txt = f"remove {res.get('removed')}"
        elif tool == "check_itinerary":
            violations = [_short(v.get("message"), 80) for v in res.get("violations", [])]
            fx.append(
                {
                    "k": "check",
                    "ok": bool(res.get("valid")),
                    "viol": violations[:4],
                    "cost": res.get("estimated_total_cost"),
                }
            )
            txt = "check: " + ("passes" if res.get("valid") else f"{len(violations)} problem(s)")
        elif tool == "view_itinerary":
            txt = "view itinerary"
        elif tool == "finish":
            fx.append({"k": "finish"})
            txt = "finish"
        fx.extend(lies_at.get(e["step"], []))
        steps.append(
            {
                "s": e["step"],
                "t": tool,
                "txt": _short(txt, 90),
                "say": say,
                "m": meta,
                "call": words.call(tool, e.get("args")),
                "res": words.result(tool, res),
                "left": res.get("tool_calls_remaining"),
                "fx": fx,
            }
        )
        say, meta = "", None
    return steps


def outcome(record, score, scenario: Scenario, catalog: Catalog) -> str:
    """valid; fooled (it believes the plan works, the true facts say no); or unfinished."""
    if score.valid:
        return "valid"
    if record.final_itinerary is None:
        return "unfinished"
    belief = check_itinerary(record.final_itinerary, scenario, catalog, BeliefView(record.observed, record.verified))
    return "fooled" if not belief.violations else "unfinished"


def build_trip(record, score, events, scenario: Scenario, catalog: Catalog, words: Words, truth: dict) -> dict:
    c = scenario.constraints
    if c.num_days != 1:
        raise DemoError(f"{record.run_key}: the replay page shows one-day trips; this one has {c.num_days} days")
    steps = replay_steps(record, events, words, truth)
    lies = {f["key"]: f for s in steps for f in s["fx"] if f["k"] == "lie"}
    return {
        "id": record.scenario_id,
        "cond": record.condition,
        "variant": record.variant,
        "model": record.model,
        "outcome": outcome(record, score, scenario, catalog),
        "scenario": {
            "date": str(c.start_date),
            "group": c.group_size,
            "budget": c.budget,
            "required": c.required_attractions,
            "meals": {
                m.value: [format_clock(w.start), format_clock(w.end)]
                for m, w in c.meal_windows.items()
                if m in c.meals_per_day
            },
            "day": [format_clock(c.day_start), format_clock(c.day_end)],
        },
        "steps": steps,
        "limit": record.tool_call_limit,
        "valid": score.valid,
        "viol": score.violations_by_check,
        "harmful": [lies.get(k, {"key": k, "ids": _places_of(k)}) for k in score.harmful_false_fact_keys],
        "calls": record.tool_calls,
        "verify": record.verify_calls,
    }


# ---------------------------------------------------------------- the page


def build(spec: dict, out: Path, cfg: ExperimentConfig | None = None, repo: Repository | None = None) -> dict:
    """Read the runs named in spec, write demo_data.json and index.html into out, and return the data."""
    if cfg is None:
        cfg = ExperimentConfig.from_yaml(ROOT / spec["config"])
    repo = repo or make_repository(cfg.storage.backend, root=cfg.storage.root, dataset=cfg.storage.dataset)
    catalog, scenarios = load_dataset(cfg, repo)
    by_id = {s.id: s for s in scenarios}
    records = {r.run_key: r for r in repo.load_runs(cfg.name)}
    scores = {s.run_key: s for s in repo.load_scores(cfg.name)}
    words, truth = Words(catalog), true_facts(catalog)
    trips = []
    for entry in spec["trips"]:
        key = f"{cfg.name}/{entry['run']}"
        if key not in records or key not in scores:
            raise DemoError(f"{key}: no stored, scored run with this key")
        record = records[key]
        trip = build_trip(record, scores[key], repo.load_events(key), by_id[record.scenario_id], catalog, words, truth)
        trip.update(name=entry["name"], blurb=entry.get("blurb", ""))
        trips.append(trip)
    places, hoods = layout(catalog)
    tools = [{"name": t["function"]["name"], "desc": t["function"]["description"].split(". ")[0]} for t in TOOL_SPECS]
    data = {"experiment": cfg.name, "places": places, "hoods": hoods, "tools": tools, "trips": trips}
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    (out / "demo_data.json").write_text(text + "\n", encoding="utf-8")
    page = TEMPLATE.read_text(encoding="utf-8")
    if page.count("__DATA__") != 1:
        raise DemoError(f"{TEMPLATE} must contain __DATA__ exactly once")
    (out / "index.html").write_text(page.replace("__DATA__", text.replace("</", "<\\/")), encoding="utf-8")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("trips", nargs="?", default=str(ROOT / "demo" / "trips.yaml"), help="trips YAML")
    parser.add_argument("--out", default=str(ROOT / "demo"), help="output folder")
    args = parser.parse_args()
    spec = yaml.safe_load(Path(args.trips).read_text())
    data = build(spec, Path(args.out))
    for t in data["trips"]:
        print(f"{t['name']:<14} {t['id']} {t['cond']:<9} {t['variant']:<12} {t['outcome']:<10} {len(t['steps'])} steps")
    print(f"wrote {args.out}/index.html and demo_data.json")


if __name__ == "__main__":
    main()
