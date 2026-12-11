"""Variables de partido para fútbol: historial, descanso, forma (puntos y goles recientes)."""
import datetime as dt

import numpy as np
import pandas as pd

from . import config, db


def load_history(con, before: str) -> pd.DataFrame:
    g = pd.DataFrame(db.rows(con, """SELECT * FROM games WHERE status='post' AND date<?
                                      AND home_score IS NOT NULL ORDER BY start_time""", (before,)))
    if g.empty:
        return g
    g["gd"] = g.home_score - g.away_score
    g["total"] = g.home_score + g.away_score
    return g


def load_box(con) -> pd.DataFrame:
    return pd.DataFrame(db.rows(con, "SELECT * FROM team_box"))


TUNED = {}   # vida media elegida por el backtest (se carga en pipeline.Models)


def decay_weights(dates: pd.Series, ref: str, half_life=None) -> np.ndarray:
    hl = half_life or TUNED.get("half_life") or config.DECAY_HALF_LIFE_DAYS
    age = (pd.Timestamp(ref) - pd.to_datetime(dates)).dt.days.clip(lower=0).to_numpy()
    return 0.5 ** (age / hl)


def team_log(hist, team):
    h = hist[hist.home == team].assign(gf=lambda d: d.home_score, ga=lambda d: d.away_score)
    a = hist[hist.away == team].assign(gf=lambda d: d.away_score, ga=lambda d: d.home_score)
    t = pd.concat([h, a]).sort_values("start_time")
    t["pts"] = np.where(t.gf > t.ga, 3, np.where(t.gf == t.ga, 1, 0))
    return t


def form(hist, team, n=6):
    t = team_log(hist, team).tail(n)
    if t.empty:
        return 1.35, 0.0
    return float(t.pts.mean()), float((t.gf - t.ga).mean())


def rest_days(hist, team, date):
    t = team_log(hist, team)
    if t.empty:
        return 7
    return int(min((pd.Timestamp(date) - pd.Timestamp(t["date"].iloc[-1])).days, 10))


def game_context(hist, home, away, date):
    ph, gdh = form(hist, home)
    pa, gda = form(hist, away)
    rh, ra = rest_days(hist, home, date), rest_days(hist, away, date)
    nh, na = len(team_log(hist, home)), len(team_log(hist, away))
    # cansancio: menos de 4 días de descanso (jornada de copa europea a mitad de semana)
    rest_adj = 0.12 * (int(rh < 4 <= ra) * -1 + int(ra < 4 <= rh))
    return {"form_pts_home": ph, "form_pts_away": pa, "form_gd_home": gdh, "form_gd_away": gda,
            "rest_home": rh, "rest_away": ra, "rest_adj": rest_adj, "games_home": nh, "games_away": na,
            "data_quality": float(min(1.0, min(nh, na) / 12))}


def today_str():
    try:
        from zoneinfo import ZoneInfo
        return dt.datetime.now(ZoneInfo(config.TIMEZONE)).date().isoformat()
    except Exception:
        return dt.date.today().isoformat()
