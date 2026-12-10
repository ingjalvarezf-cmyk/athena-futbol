"""Base de datos SIMULADA (clubes reales, partidos y momios ficticios) para probar sin conexión.
Uso: python scripts/demo_seed.py --db data/demo.db"""
import argparse
import datetime as dt
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
from scipy.stats import poisson  # noqa: E402

from app import db  # noqa: E402

CLUBS = {
    "ligamx": "América,Chivas,Cruz Azul,Pumas UNAM,Tigres UANL,Monterrey,Toluca,León,Pachuca,Santos Laguna,Atlas,Puebla,Necaxa,Querétaro,Tijuana,Mazatlán,FC Juárez,Atlético de San Luis",
    "epl": "Arsenal,Manchester City,Liverpool,Chelsea,Manchester United,Tottenham Hotspur,Newcastle United,Aston Villa,Brighton,West Ham United,Fulham,Brentford,Crystal Palace,Everton,Wolverhampton,Bournemouth,Nottingham Forest,Leeds United",
    "laliga": "Real Madrid,Barcelona,Atlético Madrid,Athletic Club,Real Sociedad,Villarreal,Real Betis,Sevilla,Valencia,Girona,Osasuna,Celta Vigo,Getafe,Mallorca,Rayo Vallecano,Alavés,Espanyol,Levante",
    "seriea": "Inter,Napoli,AC Milan,Juventus,Atalanta,Roma,Lazio,Fiorentina,Bologna,Torino,Udinese,Genoa,Como,Cagliari,Lecce,Parma,Verona,Sassuolo",
    "bundesliga": "Bayern Munich,Bayer Leverkusen,Borussia Dortmund,RB Leipzig,Eintracht Frankfurt,VfB Stuttgart,SC Freiburg,Wolfsburg,Mainz,Borussia Mönchengladbach,Union Berlin,Werder Bremen,Hoffenheim,Augsburg,Heidenheim,St. Pauli,Köln,Hamburg",
}
COLORS = ["C8102E", "1D428A", "006341", "552583", "F2A900", "111111", "E35205", "0077C8"]


def main(path, days=300, seed=11):
    rng = np.random.default_rng(seed)
    random.seed(seed)
    if os.path.exists(path):
        os.remove(path)
    db.init(path)
    teams = {lg: c.split(",") for lg, c in CLUBS.items()}
    att = {t: rng.normal(0, .28) for lg in teams for t in teams[lg]}
    de = {t: rng.normal(0, .22) for lg in teams for t in teams[lg]}
    base = {"ligamx": .30, "epl": .33, "laliga": .25, "seriea": .27, "bundesliga": .38}
    colors = {t: random.choice(COLORS) for lg in teams for t in teams[lg]}
    abbr = {t: "".join(w[0] for w in t.split())[:3].upper() if len(t.split()) > 1 else t[:3].upper() for lg in teams for t in teams[lg]}
    today = dt.date.today()
    gid = 700000
    with db.session(path) as con:
        d = today - dt.timedelta(days=days)
        while d <= today + dt.timedelta(days=3):
            for lg, tl in teams.items():
                if d.weekday() not in (5, 6) and not (lg == "ligamx" and d.weekday() == 4):
                    continue
                tl = tl[:]
                random.shuffle(tl)
                for i in range(0, len(tl) // 2 if d.weekday() == 5 else 3):
                    h, a = tl[2 * i], tl[2 * i + 1]
                    gid += 1
                    lh = math.exp(base[lg] + .25 + att[h] - de[a])
                    la = math.exp(base[lg] + att[a] - de[h])
                    post = d < today
                    hs, as_ = (int(rng.poisson(lh)), int(rng.poisson(la))) if post else (None, None)
                    st = dt.datetime.combine(d, dt.time(19, 0)).isoformat() + "Z"
                    db.upsert(con, "games", {"id": str(gid), "league": lg, "date": d.isoformat(), "start_time": st,
                                             "season": 2027, "home": h, "away": a, "home_abbr": abbr[h], "away_abbr": abbr[a],
                                             "home_color": "#" + colors[h], "away_color": "#" + colors[a],
                                             "home_score": hs, "away_score": as_, "status": "post" if post else "pre",
                                             "boxed": 1 if post else 0})
                    if post:
                        for team, g_, lam, ih in ((h, hs, lh, 1), (a, as_, la, 0)):
                            sot = int(rng.poisson(lam / .31 * .8 + g_ * .6))
                            db.upsert(con, "team_box", {"game_id": str(gid), "team": team, "is_home": ih, "goals": g_,
                                                        "shots": sot * 3, "sot": max(sot, g_), "possession": 50.0, "corners": 5})
                    else:
                        m = np.outer(poisson.pmf(range(11), lh), poisson.pmf(range(11), la))
                        ph, pd_, pa = np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()
                        noise = rng.normal(0, .02)
                        tot = np.add.outer(range(11), range(11))
                        po = m[tot > 2.5].sum()
                        pb = m[1:, 1:].sum()
                        for bk, vig in (("casa_demo_1", 1.05), ("casa_demo_2", 1.06)):
                            for o, p in (("Home", ph + noise), ("Draw", pd_), ("Away", pa - noise)):
                                db.upsert(con, "odds", {"game_id": str(gid), "book": bk, "market": "h2h", "outcome": o,
                                                        "player": "", "point": None, "price": round(1 / (max(p, .02) * vig), 2), "updated": ""})
                            for o, p in (("1X", ph + pd_), ("X2", pd_ + pa), ("12", ph + pa)):
                                db.upsert(con, "odds", {"game_id": str(gid), "book": bk, "market": "double_chance", "outcome": o,
                                                        "player": "", "point": None, "price": round(max(1.02, 1 / (p * vig)), 2), "updated": ""})
                            for o, p in (("Over", po), ("Under", 1 - po)):
                                db.upsert(con, "odds", {"game_id": str(gid), "book": bk, "market": "totals", "outcome": o,
                                                        "player": "2.5", "point": 2.5, "price": round(1 / (p * vig), 2), "updated": ""})
                            for o, p in (("Yes", pb), ("No", 1 - pb)):
                                db.upsert(con, "odds", {"game_id": str(gid), "book": bk, "market": "btts", "outcome": o,
                                                        "player": "", "point": None, "price": round(1 / (p * vig), 2), "updated": ""})
            d += dt.timedelta(days=1)
        for i, lg in enumerate(teams):
            db.upsert(con, "news", {"id": f"demo{i}", "published": today.isoformat(), "teams": lg,
                                    "headline": f"Nota de ejemplo ({lg})", "description": "Contenido simulado.",
                                    "link": "https://www.espn.com/futbol/"})
        print("demo listo:", con.execute("SELECT COUNT(*) FROM games").fetchone()[0], "partidos")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/demo.db")
    a = ap.parse_args()
    main(a.db)
