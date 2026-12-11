"""Recolector de ESPN para fútbol (endpoints públicos JSON): calendario y resultados por liga,
estadísticas de equipo (tiros, tiros a puerta, posesión), alineaciones y noticias."""
import datetime as dt
import logging
import time

import requests

from .. import config, db

log = logging.getLogger("espn")
BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"
HEAD = {"User-Agent": "Mozilla/5.0 (athena-futbol)"}


def _get(path, **params):
    for attempt in range(3):
        try:
            r = requests.get(f"{BASE}/{path}", params=params, headers=HEAD, timeout=25)
            if r.status_code == 200:
                time.sleep(config.HTTP_DELAY_SEC)
                return r.json()
            if r.status_code in (400, 404):
                return None
            log.warning("ESPN %s -> %s", path, r.status_code)
        except requests.RequestException as e:
            log.warning("ESPN error %s: %s", path, e)
        time.sleep(2 * (attempt + 1))
    return None


def _int(x):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None


def _local_date(iso):
    """Fecha del partido en la zona horaria configurada (México por defecto)."""
    try:
        from zoneinfo import ZoneInfo
        t = dt.datetime.fromisoformat(iso.replace("Z", "+00:00"))
        return t.astimezone(ZoneInfo(config.TIMEZONE)).date().isoformat()
    except Exception:
        return (iso or "")[:10]


def _color(team):
    c = (team.get("color") or "").strip("#")
    return f"#{c}" if len(c) == 6 else None


def collect_scoreboard(con, league, d1: dt.date, d2: dt.date = None):
    """ESPN solo acepta un día por consulta en fútbol: se recorre día por día."""
    n, d = 0, d1
    while d <= (d2 or d1):
        n += _scoreboard_day(con, league, d)
        d += dt.timedelta(days=1)
    return n


def _scoreboard_day(con, league, day: dt.date):
    slug = config.LEAGUES[league][1]
    data = _get(f"{slug}/scoreboard", dates=day.strftime("%Y%m%d"), limit=200)
    if not data:
        return 0
    n = 0
    for ev in data.get("events", []):
        comp = ev["competitions"][0]
        teams = {c.get("homeAway"): c for c in comp.get("competitors", [])}
        if "home" not in teams or "away" not in teams:
            continue
        st = ev.get("status", {}).get("type", {})
        state = st.get("state", "pre")
        if st.get("name") in ("STATUS_POSTPONED", "STATUS_CANCELED", "STATUS_ABANDONED"):
            state = "canceled"
        h, a = teams["home"], teams["away"]
        old = con.execute("SELECT boxed FROM games WHERE id=?", (ev["id"],)).fetchone()
        db.upsert(con, "games", {
            "id": ev["id"], "league": league, "date": _local_date(ev.get("date")), "start_time": ev.get("date"),
            "season": ev.get("season", {}).get("year"),
            "home": h["team"].get("displayName"), "away": a["team"].get("displayName"),
            "home_abbr": h["team"].get("abbreviation"), "away_abbr": a["team"].get("abbreviation"),
            "home_color": _color(h["team"]), "away_color": _color(a["team"]),
            "home_score": _int(h.get("score")) if state in ("in", "post") else None,
            "away_score": _int(a.get("score")) if state in ("in", "post") else None,
            "status": state, "boxed": old["boxed"] if old else 0,
        })
        n += 1
    return n


STATMAP = {"totalShots": "shots", "shotsOnTarget": "sot", "possessionPct": "possession", "wonCorners": "corners"}


def collect_summary(con, game_id, league):
    slug = config.LEAGUES[league][1]
    data = _get(f"{slug}/summary", event=game_id)
    if not data:
        con.execute("UPDATE games SET boxed=2 WHERE id=?", (game_id,))   # 2 = sin estadísticas
        return False
    g = con.execute("SELECT * FROM games WHERE id=?", (game_id,)).fetchone()
    got = False
    for t in data.get("boxscore", {}).get("teams", []):
        name = t.get("team", {}).get("displayName")
        stats = {STATMAP[x["name"]]: x.get("displayValue") for x in t.get("statistics", []) if x.get("name") in STATMAP}
        if not stats:
            continue
        got = True
        is_home = int(g is not None and name == g["home"])
        db.upsert(con, "team_box", {
            "game_id": game_id, "team": name, "is_home": is_home,
            "goals": (g["home_score"] if is_home else g["away_score"]) if g else None,
            "shots": _int(stats.get("shots")), "sot": _int(stats.get("sot")),
            "possession": float(stats["possession"]) if stats.get("possession") not in (None, "") else None,
            "corners": _int(stats.get("corners"))})
    now = dt.datetime.utcnow().isoformat()
    for r in data.get("rosters", []):
        team = r.get("team", {}).get("displayName", "")
        for p in r.get("roster", []):
            if p.get("starter"):
                db.upsert(con, "lineups", {"game_id": game_id, "team": team,
                                           "player": p.get("athlete", {}).get("displayName", "?"),
                                           "starter": 1, "updated": now})
    if g and g["status"] == "post":
        con.execute("UPDATE games SET boxed=? WHERE id=?", (1 if got else 2, game_id))
    return got


def collect_news(con, per_league=35):
    n = 0
    for lg in config.ACTIVE:
        data = _get(f"{config.LEAGUES[lg][1]}/news", limit=per_league)
        for a in (data or {}).get("articles", []):
            teams = [c.get("description") for c in a.get("categories", []) if c.get("type") == "team"]
            db.upsert(con, "news", {
                "id": str(a.get("id") or a.get("headline")), "published": a.get("published"),
                "headline": a.get("headline"), "description": a.get("description"),
                "link": a.get("links", {}).get("web", {}).get("href"),
                "teams": ", ".join([config.LEAGUES[lg][0]] + [t for t in teams if t])})
            n += 1
    return n


def refresh_window(con, days_back=3, days_fwd=7):
    today = dt.date.today()
    for lg in config.ACTIVE:
        collect_scoreboard(con, lg, today - dt.timedelta(days=days_back), today + dt.timedelta(days=days_fwd))
    fill_summaries(con)
    # alineaciones de los partidos de hoy (ESPN las publica ~1 h antes)
    for g in db.rows(con, "SELECT id, league FROM games WHERE date=? AND status='pre'", (today.isoformat(),)):
        collect_summary(con, g["id"], g["league"])


def fill_summaries(con, limit=None):
    limit = limit or config.SUMMARIES_PER_RUN
    pend = db.rows(con, "SELECT id, league FROM games WHERE status='post' AND boxed=0 ORDER BY date DESC LIMIT ?", (limit,))
    for g in pend:
        collect_summary(con, g["id"], g["league"])
    con.commit()
    return len(pend)


def backfill(con, start: dt.date, end: dt.date, deadline=None):
    """Histórico por semanas y por liga. Reanudable: guarda hasta dónde llegó cada liga."""
    for lg in config.ACTIVE:
        d = dt.date.fromisoformat(db.get_meta(con, f"backfill_v2:{lg}") or start.isoformat())
        while d <= end:
            if deadline and time.time() > deadline:
                log.info("tiempo agotado; el histórico continuará en la siguiente ejecución")
                return False
            d2 = min(d + dt.timedelta(days=6), end)
            n = collect_scoreboard(con, lg, d, d2)
            db.set_meta(con, f"backfill_v2:{lg}", (d2 + dt.timedelta(days=1)).isoformat())
            con.commit()
            log.info("backfill %s %s..%s: %s partidos", lg, d, d2, n)
            d = d2 + dt.timedelta(days=1)
    return True


def backfill_older(con, target: dt.date, first: dt.date, deadline=None):
    """Descarga temporadas anteriores HACIA ATRÁS (desde el inicio del histórico actual hasta
    `target`), por bloques semanales y por liga. Reanudable entre ejecuciones."""
    done_all = True
    for lg in config.ACTIVE:
        cur = dt.date.fromisoformat(db.get_meta(con, f"backfill_old:{lg}") or first.isoformat())
        while cur > target:
            if deadline and time.time() > deadline:
                return False
            d1 = max(cur - dt.timedelta(days=7), target)
            n = collect_scoreboard(con, lg, d1, cur - dt.timedelta(days=1))
            db.set_meta(con, f"backfill_old:{lg}", d1.isoformat())
            con.commit()
            log.info("histórico antiguo %s %s..%s: %s partidos", lg, d1, cur - dt.timedelta(days=1), n)
            cur = d1
        done_all = done_all and cur <= target
    return done_all
