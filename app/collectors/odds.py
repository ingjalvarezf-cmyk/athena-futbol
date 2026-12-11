"""Momios de The Odds API para fútbol (decimal).

Presupuesto (plan gratis, 500 créditos/mes):
* Mercados principales h2h (1X2) + totals: 1 consulta por liga = 2 créditos por región,
  solo para ligas con partidos en las próximas ODDS_LOOKAHEAD_HOURS y como máximo cada
  ODDS_REFRESH_HOURS.
* Extras (doble oportunidad, ambos anotan): por partido, solo para los EXTRA_MAX_GAMES más
  prometedores del día. Si la API rechaza un mercado, se desactiva solo.
"""
import datetime as dt
import logging

import requests

from .. import config, db
from ..teams import match_pair

log = logging.getLogger("odds")
BASE = "https://api.the-odds-api.com/v4/sports"


def _params(markets):
    p = {"apiKey": config.ODDS_API_KEY, "regions": config.ODDS_REGIONS,
         "markets": markets, "oddsFormat": "decimal", "dateFormat": "iso"}
    if config.ODDS_BOOKMAKERS:
        p["bookmakers"] = config.ODDS_BOOKMAKERS
        p.pop("regions")
    return p


def _t(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")) if s else None


def _quota(con, r):
    if r.headers.get("x-requests-remaining") is not None:
        db.set_meta(con, "odds_quota", {"remaining": r.headers.get("x-requests-remaining"),
                                        "used": r.headers.get("x-requests-used")})


def remaining(con):
    try:
        return int((db.get_meta(con, "odds_quota") or {}).get("remaining"))
    except (TypeError, ValueError):
        return 10 ** 6


def match_game(con, league, home, away, commence):
    ct = _t(commence)
    cands = []
    for g in db.rows(con, "SELECT id, home, away, start_time FROM games WHERE league=? AND status='pre'", (league,)):
        st = _t(g["start_time"])
        if st and ct and abs((st - ct).total_seconds()) <= 3 * 3600:
            cands.append((g["id"], g["home"], g["away"]))
    return match_pair(home, away, cands)


def _store(con, gid, ev, now, home_name, away_name):
    """Normaliza los resultados a: Home/Draw/Away, 1X/X2/12, Over/Under, Yes/No."""
    def side(name):
        if name == ev.get("home_team"):
            return "Home"
        if name == ev.get("away_team"):
            return "Away"
        if name.lower() in ("draw", "empate", "tie"):
            return "Draw"
        return name
    for bk in ev.get("bookmakers", []):
        for m in bk.get("markets", []):
            for o in m.get("outcomes", []):
                key, out, pt = m["key"], o["name"], o.get("point")
                if key in ("h2h", "h2h_3_way"):
                    key, out = "h2h", side(out)
                elif key == "double_chance":
                    parts = [side(x.strip()) for x in out.replace(" or ", "/").split("/")]
                    code = {"Home": "1", "Draw": "X", "Away": "2"}
                    out = "".join(sorted((code.get(p, "?") for p in parts), key="1X2".index)) if len(parts) == 2 else out
                elif key in ("totals", "alternate_totals"):
                    key = "totals"
                    if pt not in config.TOTAL_LINES:
                        continue
                elif key == "btts":
                    out = "Yes" if out.lower().startswith(("y", "s")) else "No"
                db.upsert(con, "odds", {"game_id": gid, "book": bk["key"], "market": key, "outcome": out,
                                        "player": f"{pt}" if key == "totals" else "", "point": pt,
                                        "price": o.get("price"), "updated": now})


def collect_odds(con, force=False):
    if not config.ODDS_API_KEY:
        log.info("Sin ODDS_API_KEY: se omiten momios")
        return 0
    now = dt.datetime.utcnow()
    n = 0
    cost = len(config.ODDS_MARKETS.split(",")) * (1 if config.ODDS_BOOKMAKERS else len(config.ODDS_REGIONS.split(",")))
    for lg in config.ACTIVE:
        last = db.get_meta(con, f"odds_last:{lg}")
        if not force and last and (now - dt.datetime.fromisoformat(last)).total_seconds() < config.ODDS_REFRESH_HOURS * 3600:
            continue
        soon = con.execute("SELECT COUNT(*) FROM games WHERE league=? AND status='pre' AND start_time<=?",
                           (lg, (now + dt.timedelta(hours=config.ODDS_LOOKAHEAD_HOURS)).isoformat() + "Z")).fetchone()[0]
        if not soon:
            continue
        if remaining(con) - cost < config.ODDS_MIN_REMAINING:
            log.info("Cuota baja: se detienen las consultas de momios")
            break
        r = requests.get(f"{BASE}/{config.LEAGUES[lg][2]}/odds", params=_params(config.ODDS_MARKETS), timeout=30)
        _quota(con, r)
        db.set_meta(con, f"odds_last:{lg}", now.isoformat())
        if r.status_code != 200:
            log.warning("Odds %s %s: %s", lg, r.status_code, r.text[:200])
            continue
        for ev in r.json():
            gid = match_game(con, lg, ev["home_team"], ev["away_team"], ev["commence_time"])
            if gid:
                db.set_meta(con, f"oddsev:{gid}", [config.LEAGUES[lg][2], ev["id"]])
                _store(con, gid, ev, now.isoformat(), ev["home_team"], ev["away_team"])
                n += 1
    return n


def collect_extras(con, game_ids):
    """Doble oportunidad y ambos anotan para los partidos elegidos (cuida créditos)."""
    if not (config.ODDS_API_KEY and config.EXTRA_MARKETS):
        return 0
    markets = [m for m in config.EXTRA_MARKETS.split(",") if m and not db.get_meta(con, f"market_off:{m}")]
    n = 0
    for gid in game_ids[:config.EXTRA_MAX_GAMES]:
        info = db.get_meta(con, f"oddsev:{gid}")
        if not info or db.get_meta(con, f"extras_done:{gid}") or not markets:
            continue
        if remaining(con) - len(markets) < config.ODDS_MIN_REMAINING:
            break
        sport, evid = info
        r = requests.get(f"{BASE}/{sport}/events/{evid}/odds", params=_params(",".join(markets)), timeout=30)
        _quota(con, r)
        if r.status_code == 422 and len(markets) > 1:
            # algún mercado no existe para este deporte/región: se prueban uno por uno
            ok = []
            for m in markets:
                r2 = requests.get(f"{BASE}/{sport}/events/{evid}/odds", params=_params(m), timeout=30)
                _quota(con, r2)
                if r2.status_code == 422:
                    db.set_meta(con, f"market_off:{m}", True)
                elif r2.status_code == 200:
                    ok.append(r2.json())
            data = ok
        elif r.status_code == 200:
            data = [r.json()]
        else:
            log.warning("extras %s: %s", r.status_code, r.text[:150])
            continue
        now = dt.datetime.utcnow().isoformat()
        for ev in data:
            _store(con, gid, ev, now, ev.get("home_team"), ev.get("away_team"))
        db.set_meta(con, f"extras_done:{gid}", now)
        n += 1
    return n
