import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import urllib.request
import urllib.error

BASE_URL = "https://fantasy.premierleague.com/api"
CACHE_DIR = Path(".cache")
CACHE_DIR.mkdir(exist_ok=True)

ENTRY_ID = 84535
PLANNING_HORIZON = 5
DEFAULT_MAX_HIT = -4

POSITION_MAP = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}


@dataclass
class Projection:
    element: int
    gw_points: Dict[int, float]
    gw_p25: Dict[int, float]
    total_5gw: float
    p25_5gw: float
    variance: str


def _cache_path(key: str) -> Path:
    safe = key.replace("/", "_").replace("?", "_").replace("&", "_")
    return CACHE_DIR / f"{safe}.json"


def fetch_fpl(endpoint: str, ttl_seconds: int = 900) -> dict:
    """Fetch FPL JSON endpoint with local file caching and graceful fallbacks."""
    url = f"{BASE_URL}/{endpoint.lstrip('/')}"
    cpath = _cache_path(endpoint)
    if cpath.exists() and time.time() - cpath.stat().st_mtime < ttl_seconds:
        try:
            return json.loads(cpath.read_text())
        except Exception:
            pass

    try:
        req = urllib.request.Request(url, headers={'User-Agent':'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read().decode('utf-8'))
        cpath.write_text(json.dumps(data))
        return data
    except Exception as exc:
        if cpath.exists():
            return json.loads(cpath.read_text())
        raise RuntimeError(f"Failed to fetch {endpoint}: {exc}")


def fetch_understat(player_names: List[str]) -> Dict[str, dict]:
    """Try understatAPI. If unavailable/fails, return empty dict (fallback to FPL proxies)."""
    try:
        from understatapi import UnderstatClient  # type: ignore

        out = {}
        with UnderstatClient() as understat:
            league_players = understat.league(league="EPL").get_player_data(season="2025")
            index = {p.get("player_name", "").lower(): p for p in league_players}
            for name in player_names:
                p = index.get(name.lower())
                if p:
                    out[name] = p
        return out
    except Exception:
        return {}


def get_current_gw(bootstrap: dict) -> int:
    for ev in bootstrap["events"]:
        if ev.get("is_current"):
            return ev["id"]
    for ev in bootstrap["events"]:
        if ev.get("is_next"):
            return ev["id"]
    return max(ev["id"] for ev in bootstrap["events"] if not ev.get("finished", False))


def estimate_free_transfers(transfers: List[dict], current_gw: int) -> int:
    last_gw = current_gw - 1
    used_last = sum(1 for t in transfers if t.get("event") == last_gw)
    return 2 if used_last == 0 else 1


def build_squad(entry_id: int, current_gw: int, bootstrap: dict) -> dict:
    picks = fetch_fpl(f"entry/{entry_id}/event/{current_gw}/picks/")
    entry = fetch_fpl(f"entry/{entry_id}/")
    transfers = fetch_fpl(f"entry/{entry_id}/transfers/")

    element_map = {e["id"]: e for e in bootstrap["elements"]}
    squad = []
    for p in picks["picks"]:
        el = element_map[p["element"]]
        squad.append({
            "element": p["element"],
            "web_name": el["web_name"],
            "team": el["team"],
            "position": el["element_type"],
            "now_cost": el["now_cost"] / 10,
            "selling_price": p["selling_price"] / 10,
            "multiplier": p["multiplier"],
            "is_captain": p["is_captain"],
            "is_vice_captain": p["is_vice_captain"],
            "status": el["status"],
            "news": el.get("news", ""),
            "cop_this": el.get("chance_of_playing_this_round"),
            "cop_next": el.get("chance_of_playing_next_round"),
        })

    return {
        "squad": squad,
        "bank": picks["entry_history"]["bank"] / 10,
        "value": picks["entry_history"]["value"] / 10,
        "event_transfers_cost": picks["entry_history"].get("event_transfers_cost", 0),
        "entry_name": entry.get("name"),
        "player_name": entry.get("player_first_name", "") + " " + entry.get("player_last_name", ""),
        "free_transfers": estimate_free_transfers(transfers, current_gw),
    }


def weighted_avg(values: List[float]) -> float:
    if not values:
        return 0.0
    w = list(range(1, len(values) + 1))
    return sum(v * ww for v, ww in zip(values, w)) / sum(w)


def build_team_strengths(bootstrap: dict) -> Dict[int, dict]:
    strengths = {}
    for t in bootstrap["teams"]:
        strengths[t["id"]] = {
            "att": (t["strength_attack_home"] + t["strength_attack_away"]) / 2,
            "def": (t["strength_defence_home"] + t["strength_defence_away"]) / 2,
        }
    return strengths


def fixture_map(fixtures: List[dict], horizon: List[int]) -> Dict[Tuple[int, int], dict]:
    m = {}
    for f in fixtures:
        ev = f.get("event")
        if ev in horizon:
            m[(f["team_h"], ev)] = {"opp": f["team_a"], "is_home": True, "fdr": f["team_h_difficulty"]}
            m[(f["team_a"], ev)] = {"opp": f["team_h"], "is_home": False, "fdr": f["team_a_difficulty"]}
    return m


def minutes_confidence(player: dict, history: List[dict]) -> Tuple[float, float]:
    last6 = history[-6:]
    mins = [h.get("minutes", 0) for h in last6]
    base = min(1.0, weighted_avg(mins) / 90) if mins else 0.6
    starts = sum(1 for m in mins if m >= 60)
    start_rate = starts / max(1, len(mins))
    conf = 0.5 * base + 0.5 * start_rate

    status = player.get("status")
    if status in {"d", "i", "s", "u"}:
        cop = player.get("cop_this")
        if cop is not None:
            conf *= (cop / 100)
        else:
            conf *= 0.6

    exp_mins = 90 * conf
    return exp_mins, max(0.05, min(1.0, conf))


def variance_label(series: List[float]) -> str:
    if not series:
        return "Med"
    mean = sum(series) / len(series)
    if mean <= 0:
        return "High"
    var = sum((x - mean) ** 2 for x in series) / len(series)
    cv = math.sqrt(var) / mean
    if cv < 0.5:
        return "Low"
    if cv < 0.9:
        return "Med"
    return "High"


def project_points(
    players: List[dict],
    bootstrap: dict,
    fixtures: List[dict],
    target_gws: List[int],
    element_summaries: Dict[int, dict],
) -> Dict[int, Projection]:
    teams = build_team_strengths(bootstrap)
    f_map = fixture_map(fixtures, target_gws)
    projections: Dict[int, Projection] = {}

    for p in players:
        pid = p["element"]
        pos = p["position"]
        summary = element_summaries.get(pid, {})
        hist = summary.get("history", [])
        last6 = hist[-6:]

        xg6 = sum(float(h.get("expected_goals", 0) or 0) for h in last6)
        xa6 = sum(float(h.get("expected_assists", 0) or 0) for h in last6)
        xgc6 = sum(float(h.get("expected_goals_conceded", 0) or 0) for h in last6)
        shots6 = sum(h.get("shots", 0) for h in last6)
        cc6 = sum(h.get("creativity", 0) for h in last6) / 100 if last6 else 0

        exp_mins, min_conf = minutes_confidence(p, hist)

        gw_pts = {}
        gw_p25 = {}
        samples = []
        for gw in target_gws:
            fx = f_map.get((p["team"], gw))
            if not fx:
                gw_pts[gw] = 0.0
                gw_p25[gw] = 0.0
                continue
            opp = fx["opp"]
            is_home = fx["is_home"]
            fdr = fx["fdr"]

            att_adj = (teams[p["team"]]["att"] / max(1, teams[opp]["def"]))
            def_adj = (teams[p["team"]]["def"] / max(1, teams[opp]["att"]))
            ha = 1.08 if is_home else 0.92
            fdr_adj = 1 + (3 - fdr) * 0.08

            app = 1.0 + (1.0 if exp_mins >= 60 else exp_mins / 60)
            if pos in (3, 4):
                xgi90 = ((xg6 + xa6) / max(1, len(last6))) * (90 / max(30, exp_mins))
                base_returns = xgi90 * att_adj * ha * fdr_adj * (exp_mins / 90)
                goal_pts = 5 if pos == 3 else 4
                assist_pts = 3
                att_points = base_returns * (0.62 * goal_pts + 0.38 * assist_pts)
                bonus_proxy = min(1.2, (shots6 / max(1, len(last6))) * 0.08 + cc6 * 0.02)
                mean = app + att_points + bonus_proxy
            else:
                # DEF/GK
                opp_att = teams[opp]["att"]
                team_def = teams[p["team"]]["def"]
                cs_prob = max(0.05, min(0.65, 0.32 * (team_def / max(1, opp_att)) * ha * fdr_adj))
                cs_pts = 4 if pos == 2 else 4
                atk_threat = ((xg6 + xa6) / max(1, len(last6))) * 6 * (exp_mins / 90)
                gk_saves = 0.0
                if pos == 1:
                    saves = [h.get("saves", 0) for h in last6]
                    gk_saves = weighted_avg(saves) * 0.25
                concession_penalty = -0.4 * (xgc6 / max(1, len(last6))) * (1 / max(0.7, def_adj))
                mean = app + cs_prob * cs_pts + atk_threat + gk_saves + concession_penalty

            mean *= min_conf
            downside = max(0, mean * (0.72 if min_conf >= 0.75 else 0.58))
            gw_pts[gw] = round(mean, 2)
            gw_p25[gw] = round(downside, 2)
            samples.append(mean)

        total = round(sum(gw_pts.values()), 2)
        p25 = round(sum(gw_p25.values()), 2)
        projections[pid] = Projection(
            element=pid,
            gw_points=gw_pts,
            gw_p25=gw_p25,
            total_5gw=total,
            p25_5gw=p25,
            variance=variance_label(samples),
        )

    return projections


def optimize_transfers(
    squad: List[dict],
    bootstrap: dict,
    projections: Dict[int, Projection],
    bank: float,
    free_transfers: int,
    max_hit: int = DEFAULT_MAX_HIT,
) -> List[dict]:
    elements = bootstrap["elements"]
    by_id = {e["id"]: e for e in elements}

    squad_ids = {p["element"] for p in squad}
    team_counts = {}
    for p in squad:
        team_counts[p["team"]] = team_counts.get(p["team"], 0) + 1

    plans = []
    for out in squad:
        out_proj = projections[out["element"]].total_5gw
        candidates = [
            e for e in elements
            if e["element_type"] == out["position"] and e["id"] not in squad_ids and e["status"] in {"a", "d"}
        ]
        candidates.sort(key=lambda e: (e.get("form", 0), e.get("selected_by_percent", 0)), reverse=True)
        for inc in candidates[:80]:
            in_price = inc["now_cost"] / 10
            price_delta = in_price - out["selling_price"]
            if price_delta > bank + 1e-9:
                continue
            if team_counts.get(inc["team"], 0) >= 3:
                continue
            in_proj = projections.get(inc["id"])
            if not in_proj:
                continue
            gain = in_proj.total_5gw - out_proj
            if gain <= 0:
                continue
            hit = 0
            if free_transfers <= 0:
                hit = -4
            net_gain = gain + hit
            if hit < max_hit:
                continue
            plans.append({
                "out": out,
                "in": inc,
                "price_delta": round(price_delta, 1),
                "bank_after": round(bank - price_delta, 1),
                "gain": round(net_gain, 2),
                "raw_gain": round(gain, 2),
                "hit": hit,
                "minutes_conf_in": projections[inc["id"]].p25_5gw / max(0.1, projections[inc["id"]].total_5gw),
                "ownership": float(inc.get("selected_by_percent") or 0),
            })

    plans.sort(key=lambda x: x["gain"], reverse=True)
    if not plans:
        return []

    best_ev = plans[0]
    best_value = max(plans[:25], key=lambda x: x["gain"] / max(4.0, x["in"]["now_cost"] / 10))
    differentials = [p for p in plans if p["ownership"] < 12]
    best_diff = differentials[0] if differentials else plans[min(2, len(plans)-1)]
    return [best_ev, best_value, best_diff]


def pick_lineup(squad: List[dict], projections: Dict[int, Projection], current_gw: int) -> dict:
    by_pos = {1: [], 2: [], 3: [], 4: []}
    for p in squad:
        by_pos[p["position"]].append(p)

    gk_sorted = sorted(by_pos[1], key=lambda p: projections[p["element"]].gw_points[current_gw], reverse=True)
    start_gk = gk_sorted[0]
    bench_gk = gk_sorted[1]

    outfield = by_pos[2] + by_pos[3] + by_pos[4]
    sorted_out = sorted(outfield, key=lambda p: projections[p["element"]].gw_points[current_gw], reverse=True)

    best = None
    for d in range(3, 6):
        for m in range(2, 6):
            f = 10 - d - m
            if f < 1 or f > 3:
                continue
            chosen = []
            counts = {2: 0, 3: 0, 4: 0}
            for p in sorted_out:
                pos = p["position"]
                if counts[pos] < {2: d, 3: m, 4: f}[pos]:
                    chosen.append(p)
                    counts[pos] += 1
                if len(chosen) == 10:
                    break
            if len(chosen) == 10:
                score = sum(projections[p["element"]].gw_points[current_gw] for p in chosen)
                if not best or score > best[0]:
                    best = (score, chosen, (d, m, f))

    starters = [start_gk] + best[1]
    bench_out = [p for p in outfield if p not in best[1]]
    bench_out.sort(key=lambda p: projections[p["element"]].gw_points[current_gw], reverse=True)

    reliable = [p for p in starters if projections[p["element"]].gw_p25[current_gw] / max(0.1, projections[p["element"]].gw_points[current_gw]) >= 0.7]
    cands = reliable if reliable else starters
    cands.sort(key=lambda p: projections[p["element"]].gw_points[current_gw], reverse=True)

    captain = cands[0]
    vice = cands[1] if len(cands) > 1 else starters[1]

    return {
        "formation": f"{best[2][0]}-{best[2][1]}-{best[2][2]}",
        "starters": starters,
        "bench": bench_out,
        "bench_gk": bench_gk,
        "captain": captain,
        "vice": vice,
    }


def main():
    try:
        bootstrap = fetch_fpl("bootstrap-static/")
        fixtures = fetch_fpl("fixtures/")
    except RuntimeError as exc:
        print(json.dumps({"error": str(exc), "hint": "Network blocked and no cache present. Re-run in a network-enabled environment or pre-seed .cache with FPL endpoint JSON."}, indent=2))
        return
    current_gw = get_current_gw(bootstrap)
    target_gws = list(range(current_gw, current_gw + PLANNING_HORIZON))

    squad_state = build_squad(ENTRY_ID, current_gw, bootstrap)
    squad = squad_state["squad"]

    element_summaries = {}
    for p in squad:
        element_summaries[p["element"]] = fetch_fpl(f"element-summary/{p['element']}/", ttl_seconds=3600)

    top_targets = sorted(bootstrap["elements"], key=lambda e: float(e.get("form") or 0), reverse=True)[:120]
    for e in top_targets:
        if e["id"] not in element_summaries:
            try:
                element_summaries[e["id"]] = fetch_fpl(f"element-summary/{e['id']}/", ttl_seconds=3600)
            except Exception:
                continue

    projections = project_points(squad + [
        {
            "element": e["id"], "web_name": e["web_name"], "team": e["team"], "position": e["element_type"],
            "status": e["status"], "cop_this": e.get("chance_of_playing_this_round"), "news": e.get("news", "")
        }
        for e in top_targets
    ], bootstrap, fixtures, target_gws, element_summaries)

    plans = optimize_transfers(
        squad=squad,
        bootstrap=bootstrap,
        projections=projections,
        bank=squad_state["bank"],
        free_transfers=squad_state["free_transfers"],
    )

    lineup = pick_lineup(squad, projections, current_gw)

    result = {
        "current_gw": current_gw,
        "target_gws": target_gws,
        "squad_state": squad_state,
        "plans": plans,
        "lineup": lineup,
        "projections": {str(k): vars(v) for k, v in projections.items() if k in {p['element'] for p in squad}},
    }
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
