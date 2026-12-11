"""Orquestación: recolectar -> ajustar modelos -> predecir -> liquidar -> recalibrar."""
import datetime as dt
import json
import logging
import math
from collections import defaultdict

import numpy as np

from . import config, consensus, db, features
from .models.fuzzy import FuzzyGameModel
from .models.soccer_models import DixonColes, EloGoals, Probs, ShotsModel, implied_rates, score_matrix

log = logging.getLogger("pipeline")
MIN_HISTORY = 300
SELECTIONS = {"h2h": ["Home", "Draw", "Away"], "double_chance": ["1X", "X2", "12"], "btts": ["Yes", "No"]}


# ------------------------------------------------------------------ mercado
def market_book(con, gid):
    out = defaultdict(lambda: defaultdict(list))   # (market, point) -> outcome -> [(price, book)]
    for o in db.rows(con, "SELECT * FROM odds WHERE game_id=?", (gid,)):
        out[(o["market"], o["point"])][o["outcome"]].append((o["price"], o["book"]))
    return out


def fair_probs(outcomes: dict, n_win=1):
    """Prob. sin margen (proporcional, mediana entre casas). n_win=2 para doble oportunidad."""
    books = defaultdict(dict)
    for out, entries in outcomes.items():
        for price, bk in entries:
            books[bk][out] = price
    keys = list(outcomes)
    res = defaultdict(list)
    for bk, prices in books.items():
        if len(prices) != len(keys):
            continue
        inv = {k: 1 / prices[k] for k in keys}
        s = sum(inv.values())
        for k in keys:
            res[k].append(inv[k] / s * n_win)
    return {k: float(np.median(v)) for k, v in res.items() if v}


def best_price(entries):
    return max((p for p, _ in entries), default=None)


# ------------------------------------------------------------------ modelos
class Models:
    def __init__(self, con, hist, date, half_life=None):
        hl = half_life or db.get_meta(con, "decay_half_life")
        if hl:
            features.TUNED["half_life"] = float(hl)
        self.dc = DixonColes(hl).fit(hist, date)
        self.elo = EloGoals().fit(hist)
        self.shots = ShotsModel().fit(hist, features.load_box(con), date)
        self.fz = FuzzyGameModel()
        self.gd_scale = db.get_meta(con, "fuzzy_gd_scale") or 1.4

    def all(self, home, away, league, ctx):
        shift = ctx["rest_adj"]
        dc = self.dc.predict(home, away, league, shift)
        out = {"dixon_coles": dc, "elo": self.elo.predict(home, away, league, shift),
               "shots": self.shots.predict(home, away, league, shift)}
        base_gd = (dc.lh - dc.la) - shift
        _, adv, fired = self.fz.predict(base_gd * 8, (ctx["form_pts_home"] - ctx["form_pts_away"]) * 6,
                                        float(np.clip((ctx["rest_home"] - ctx["rest_away"]) / 2, -3, 3)), 0.0)
        tot = dc.lh + dc.la
        gd = adv * self.gd_scale
        lh, la = max((tot + gd) / 2, 0.1), max((tot - gd) / 2, 0.1)
        out["fuzzy"] = Probs(score_matrix(lh, la, self.dc.rho), lh, la)
        return {k: v for k, v in out.items() if v is not None}, adv, fired


def _row(con, g, market, selection, line, price, probs, dq, now):
    c = consensus.combine(con, market, probs, price, dq, line)
    if not c:
        return 0
    db.upsert(con, "predictions", {"game_id": g["id"], "market": market, "selection": selection,
                                   "player": "" if line is None else f"{line:g}", "line": line, "price": price,
                                   "created": now, "result": None, **c})
    return 1


def predict_date(con, date: str):
    hist = features.load_history(con, date)
    games = db.rows(con, "SELECT * FROM games WHERE date=? AND status='pre'", (date,))
    if len(hist) < MIN_HISTORY or not games:
        return {"games": len(games), "history": len(hist), "predictions": 0}
    M = Models(con, hist, date)
    now = dt.datetime.utcnow().isoformat()
    n = 0
    for g in games:
        ctx = features.game_context(hist, g["home"], g["away"], date)
        dists, adv, fired = M.all(g["home"], g["away"], g["league"], ctx)
        dc = dists["dixon_coles"]
        db.set_meta(con, f"ctx:{g['id']}", {**ctx, "fuzzy_adv": adv, "fuzzy_rules": fired[:6],
                                            "xg": {k: [round(d.lh, 2), round(d.la, 2)] for k, d in dists.items()},
                                            "top_scores": dc.top_scores(3)})
        con.execute("DELETE FROM predictions WHERE game_id=? AND result IS NULL", (g["id"],))
        book = market_book(con, g["id"])
        dq = ctx["data_quality"]
        no_fuzzy = {k: v for k, v in dists.items() if k != "fuzzy"}

        # 1X2
        h2h = book.get(("h2h", None), {})
        fair = fair_probs(h2h) if len(h2h) == 3 else {}
        # mercado implícito: goles esperados que reproducen el 1X2 (y el más/menos 2.5 si existe)
        implied = None
        if fair:
            o25 = book.get(("totals", 2.5), {})
            f25 = fair_probs(o25) if len(o25) == 2 else {}
            lh, la = implied_rates(fair, f25.get("Over"), M.dc.rho, dc.lh + dc.la)
            implied = Probs(score_matrix(lh, la, M.dc.rho), lh, la)
        for sel in SELECTIONS["h2h"]:
            probs = {k: d.p("h2h", sel) for k, d in dists.items()}
            if sel in fair:
                probs["market"] = fair[sel]
            n += _row(con, g, "h2h", sel, None, best_price(h2h.get(sel, [])), probs, dq, now)

        # doble oportunidad (precio propio si existe; prob. de mercado derivada del 1X2 si no)
        dcm = book.get(("double_chance", None), {})
        fair_dc = fair_probs(dcm, n_win=2) if len(dcm) == 3 else {}
        derived = {"1X": fair.get("Home", 0) + fair.get("Draw", 0), "X2": fair.get("Draw", 0) + fair.get("Away", 0),
                   "12": fair.get("Home", 0) + fair.get("Away", 0)} if fair else {}
        for sel in SELECTIONS["double_chance"]:
            probs = {k: d.p("double_chance", sel) for k, d in dists.items()}
            mk = fair_dc.get(sel) or derived.get(sel) or (implied.p("double_chance", sel) if implied else None)
            if mk:
                probs["market"] = mk
            n += _row(con, g, "double_chance", sel, None, best_price(dcm.get(sel, [])), probs, dq, now)

        # goles más / menos: siempre 1.5, 2.5 y 3.5 (momio propio si existe; si no, mercado implícito)
        for line in config.TOTAL_LINES:
            outs = book.get(("totals", line), {})
            fr = fair_probs(outs) if len(outs) == 2 else {}
            for sel in ("Over", "Under"):
                probs = {k: d.p("totals", sel, line) for k, d in no_fuzzy.items()}
                if sel in fr:
                    probs["market"] = fr[sel]
                elif implied:
                    probs["market"] = implied.p("totals", sel, line)
                n += _row(con, g, "totals", sel, line, best_price(outs.get(sel, [])), probs, dq, now)

        # ambos anotan
        bt = book.get(("btts", None), {})
        fr = fair_probs(bt) if len(bt) == 2 else {}
        for sel in SELECTIONS["btts"]:
            probs = {k: d.p("btts", sel) for k, d in no_fuzzy.items()}
            if sel in fr:
                probs["market"] = fr[sel]
            elif implied:
                probs["market"] = implied.p("btts", sel)
            n += _row(con, g, "btts", sel, None, best_price(bt.get(sel, [])), probs, dq, now)
    db.set_meta(con, "last_predict", {"date": date, "at": now, "n": n})
    return {"games": len(games), "history": len(hist), "predictions": n}


# ------------------------------------------------------------------ liquidación
def grade(market, sel, line, hs, as_):
    if market == "h2h":
        return "win" if sel == ("Home" if hs > as_ else "Draw" if hs == as_ else "Away") else "loss"
    if market == "double_chance":
        r = "1" if hs > as_ else "X" if hs == as_ else "2"
        return "win" if r in sel else "loss"
    if market == "totals":
        v = hs + as_ - line
        return "push" if v == 0 else ("win" if (v > 0) == (sel == "Over") else "loss")
    if market == "btts":
        return "win" if (hs > 0 and as_ > 0) == (sel == "Yes") else "loss"
    return None


def settle(con):
    pend = db.rows(con, """SELECT p.*, g.home_score hs, g.away_score as_, g.status gs FROM predictions p
                           JOIN games g ON g.id=p.game_id WHERE p.result IS NULL
                           AND (g.status='canceled' OR (g.status='post' AND g.home_score IS NOT NULL))""")
    for p in pend:
        res = "void" if p["gs"] == "canceled" else grade(p["market"], p["selection"], p["line"], p["hs"], p["as_"])
        con.execute("UPDATE predictions SET result=? WHERE game_id=? AND market=? AND selection=? AND player=?",
                    (res, p["game_id"], p["market"], p["selection"], p["player"]))
    update_performance(con)
    return len(pend)


def update_performance(con):
    now = dt.datetime.utcnow().isoformat()
    settled = db.rows(con, "SELECT market, line, model_probs, calibrated, consensus, result FROM predictions "
                           "WHERE result IN ('win','loss')")
    stats, calib = {}, {}
    for s in settled:
        mk = consensus.base_market(s["market"])
        y = 1.0 if s["result"] == "win" else 0.0
        if mk == "totals" and s.get("line") is not None:
            calib.setdefault(f"totals@{s['line']:g}", []).append((s["consensus"], y))
        for model, p in json.loads(s["model_probs"]).items():
            stats.setdefault((model, mk), []).append((p, y))
        stats.setdefault(("consensus", mk), []).append((s["calibrated"], y))
        calib.setdefault(mk, []).append((s["consensus"], y))
    for (model, mk), arr in stats.items():
        if len(arr) < 120:
            continue
        p = np.clip(np.array([a for a, _ in arr]), 1e-4, 1 - 1e-4)
        y = np.array([b for _, b in arr])
        db.upsert(con, "model_perf", {"model": model, "market": mk, "n": len(arr),
                                      "brier": float(np.mean((p - y) ** 2)),
                                      "logloss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
                                      "weight": None, "updated": now})
    for mk, arr in calib.items():
        if len(arr) >= 300:
            a, b = consensus.fit_platt([x for x, _ in arr], [y for _, y in arr])
            db.upsert(con, "calibration", {"market": mk, "a": a, "b": b, "n": len(arr), "updated": now})


def extras_targets(con, dates):
    """Partidos donde vale la pena pedir doble oportunidad/ambos anotan: favorito más claro."""
    rows = []
    for d in dates:
        rows += db.rows(con, """SELECT p.game_id, MAX(p.calibrated) m FROM predictions p JOIN games g ON g.id=p.game_id
                                WHERE g.date=? AND g.status='pre' AND p.market='double_chance' GROUP BY p.game_id""", (d,))
    return [r["game_id"] for r in sorted(rows, key=lambda r: -r["m"])]


# ------------------------------------------------------------------ ciclo completo
def run_cycle(collect=True, odds=True, date=None, force_odds=False):
    from . import ladder
    from .collectors import espn, odds as oddsc
    date = date or features.today_str()
    with db.session() as con:
        if collect:
            espn.refresh_window(con)
            espn.collect_news(con)
        if odds:
            oddsc.collect_odds(con, force=force_odds)
        settle(con)
        ladder.settle_steps(con)
        nxt = con.execute("SELECT MIN(date) d FROM games WHERE date>? AND status='pre'", (date,)).fetchone()["d"]
        out = {date: predict_date(con, date)}
        if nxt:
            out[nxt] = predict_date(con, nxt)
        if odds:
            dates = [d for d in (date, nxt) if d]
            if oddsc.collect_extras(con, extras_targets(con, dates)):
                for d in dates:
                    predict_date(con, d)
        if config.AUTO_LADDER:
            out["ladder"] = ladder.auto_play(con, date)
        try:
            from . import progol
            pg = progol.build(con)
            if pg:
                db.set_meta(con, "progol", pg)
                out["progol"] = len(pg["partidos"])
            ms = progol.build_media(con)
            if ms:
                db.set_meta(con, "media_semana", ms)
                out["media_semana"] = len(ms["partidos"])
        except Exception as e:  # el módulo Progol nunca debe tumbar el ciclo
            log.exception("progol: %s", e)
    log.info("ciclo %s: %s", date, out)
    return out
