"""Módulo Progol: probabilidades L/E/V de los 14 partidos de la quiniela y diseño de un
portafolio de 3 o 4 quinielas con máxima cobertura.

Fuente de la quiniela: el archivo progol.json (se edita una vez por semana; ver README).
Probabilidad de cada partido, en orden de preferencia:
  1. Modelos de ATHENA + consenso (si el partido es de una de las 7 ligas cubiertas).
  2. Momios L/E/V escritos en progol.json (se les quita el margen).
  3. Base genérica (local 45 %, empate 28 %, visita 27 %), marcada como "sin datos".

Optimización exacta (enumera los 4.8 millones de resultados posibles de la jornada):
  3 o 4 quinielas con dobles/triples, cada una dentro del presupuesto (por defecto $120 = 8
  combinaciones). Se eligen una a una para maximizar el índice de cobertura del portafolio:
  probabilidad de que la mejor combinación jugada llegue a 14, 13, 12, 11 o 10 aciertos,
  ponderada por el tamaño aproximado de cada premio. Partidos sin modelo: momios automáticos
  de The Odds API (1 crédito por partido) o momios escritos en progol.json.
"""
import itertools
import json
import logging
import math
from pathlib import Path

import numpy as np

from . import config, consensus, db, features
from .teams import similarity

log = logging.getLogger("progol")

OUT = ["L", "E", "V"]
PRICE = 15.0
PRIZES = {14: 5_000_000, 13: 60_000, 12: 3_000, 11: 500, 10: 130}   # aproximados (configurables en progol.json)
GENERIC = np.array([0.45, 0.28, 0.27])


def load_coupon(path=None):
    p = Path(path or config.BASE_DIR / "progol.json")
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _find_game(con, local, visita, around):
    rows = db.rows(con, "SELECT * FROM games WHERE date BETWEEN date(?, '-4 day') AND date(?, '+4 day')",
                   (around, around))
    best, score = None, 0
    for g in rows:
        sh, sa = similarity(local, g["home"]), similarity(visita, g["away"])
        if min(sh, sa) >= 0.6 and sh + sa > score:
            best, score = g, sh + sa
    return best


def match_probs(con, coupon):
    from .pipeline import Models, fair_probs
    around = coupon.get("cierre") or features.today_str()
    hist = features.load_history(con, features.today_str())
    M = Models(con, hist, features.today_str()) if len(hist) >= 300 else None
    rows = []
    for i, m in enumerate(coupon.get("partidos", []), 1):
        g = _find_game(con, m["local"], m["visita"], around)
        p, source, extra = None, "sin datos", {}
        if g and M:
            ctx = features.game_context(hist, g["home"], g["away"], g["date"])
            dists, _, _ = M.all(g["home"], g["away"], g["league"], ctx)
            fair = {}
            book = db.rows(con, "SELECT outcome, price, book FROM odds WHERE game_id=? AND market='h2h'", (g["id"],))
            if book:
                outs = {}
                for b in book:
                    outs.setdefault(b["outcome"], []).append((b["price"], b["book"]))
                if len(outs) == 3:
                    fair = fair_probs(outs)
            vals = []
            for sel in ("Home", "Draw", "Away"):
                probs = {k: d.p("h2h", sel) for k, d in dists.items()}
                if sel in fair:
                    probs["market"] = fair[sel]
                c = consensus.combine(con, "h2h", probs, None, ctx["data_quality"])
                vals.append(c["calibrated"])
            p = np.array(vals) / sum(vals)
            source = "modelo"
            extra = {"liga": config.LEAGUES[g["league"]][0], "game_id": g["id"], "fecha": g["date"],
                     "badge_l": [g["home_abbr"], g["home_color"]], "badge_v": [g["away_abbr"], g["away_color"]],
                     "status": g["status"], "marcador": [g["home_score"], g["away_score"]]}
        elif m.get("momios") and len(m["momios"]) == 3:
            inv = np.array([1 / float(x) for x in m["momios"]])
            p, source = inv / inv.sum(), "momios"
        if p is None:
            p = GENERIC.copy()
        rows.append({"n": i, "local": m["local"], "visita": m["visita"], "p": [round(float(x), 4) for x in p],
                     "fuente": source, "resultado": m.get("resultado"), **extra})
    return rows


# ------------------------------------------------------------------ momios automáticos (otras ligas)
def auto_odds(con, coupon, rows):
    """Para partidos sin modelo ni momios: busca el evento en The Odds API (listar deportes y
    eventos no gasta créditos) y descarga solo su 1X2 (1 crédito por partido, una vez por concurso)."""
    import datetime as dt
    import requests
    from .collectors.odds import remaining
    if not config.ODDS_API_KEY:
        return {}
    key = f"progol_odds:{coupon.get('concurso')}"
    cache = db.get_meta(con, key) or {}
    # los partidos no encontrados se vuelven a buscar cada 6 h (listar eventos no gasta créditos):
    # las casas publican los momios pocos días antes del partido
    miss_key = f"progol_miss:{coupon.get('concurso')}"
    miss = db.get_meta(con, miss_key) or {}
    now = dt.datetime.now(dt.timezone.utc)
    def _retry(n):
        t = miss.get(n)
        return t is None or (now - dt.datetime.fromisoformat(t)).total_seconds() > 6 * 3600
    todo = [r for r in rows if r["fuente"] == "sin datos"
            and (str(r["n"]) not in cache or (cache[str(r["n"])] is None and _retry(str(r["n"]))))]
    if not todo:
        return cache
    base = "https://api.the-odds-api.com/v4/sports"
    try:
        sports = requests.get(base, params={"apiKey": config.ODDS_API_KEY}, timeout=30).json()
    except Exception:
        return cache
    soccer = [x["key"] for x in sports if isinstance(x, dict) and x.get("group") == "Soccer"
              and x.get("active") and not x.get("has_outrights")]
    around = dt.date.fromisoformat(coupon.get("cierre") or features.today_str())
    t0 = (around - dt.timedelta(days=7)).isoformat() + "T00:00:00Z"
    t1 = (around + dt.timedelta(days=3)).isoformat() + "T23:59:59Z"
    events = []
    for sk in soccer:
        try:
            r = requests.get(f"{base}/{sk}/events", params={"apiKey": config.ODDS_API_KEY, "commenceTimeFrom": t0,
                                                            "commenceTimeTo": t1}, timeout=30)
            if r.status_code == 200:
                events += [(sk, e) for e in r.json()]
        except Exception:
            continue
    for row in todo:
        best, score = None, 0
        for sk, e in events:
            sh, sa = similarity(row["local"], e.get("home_team", "")), similarity(row["visita"], e.get("away_team", ""))
            if min(sh, sa) >= 0.6 and sh + sa > score:
                best, score = (sk, e), sh + sa
        if not best:
            cache[str(row["n"])] = None
            miss[str(row["n"])] = now.isoformat()
            continue
        if remaining(con) - 1 < config.ODDS_MIN_REMAINING:
            break
        sk, e = best
        r = requests.get(f"{base}/{sk}/events/{e['id']}/odds", params={"apiKey": config.ODDS_API_KEY, "regions": config.ODDS_REGIONS,
                                                                       "markets": "h2h", "oddsFormat": "decimal"}, timeout=30)
        if r.headers.get("x-requests-remaining") is not None:
            db.set_meta(con, "odds_quota", {"remaining": r.headers.get("x-requests-remaining"), "used": r.headers.get("x-requests-used")})
        if r.status_code != 200:
            continue
        probs = []
        for bk in r.json().get("bookmakers", []):
            for m in bk.get("markets", []):
                pr = {}
                for o in m.get("outcomes", []):
                    side = "L" if o["name"] == e["home_team"] else "V" if o["name"] == e["away_team"] else "E"
                    pr[side] = 1 / o["price"]
                if len(pr) == 3:
                    t = sum(pr.values())
                    probs.append([pr["L"] / t, pr["E"] / t, pr["V"] / t])
        cache[str(row["n"])] = {"p": np.median(np.array(probs), axis=0).round(4).tolist(), "liga": sk,
                                "casas": len(probs), "sport": sk, "event_id": e["id"], "home_team": e["home_team"],
                                "away_team": e["away_team"], "commence": e.get("commence_time")} if probs else None
    db.set_meta(con, key, cache)
    db.set_meta(con, miss_key, miss)
    return cache


def auto_scores(con, coupon, cache):
    """Resultados de los partidos de otras ligas (marcadores de The Odds API: 2 créditos por liga
    y consulta). Solo después de que terminan y como máximo cada 3 horas."""
    import datetime as dt
    import requests
    from .collectors.odds import remaining
    if not config.ODDS_API_KEY or not cache:
        return cache
    now = dt.datetime.now(dt.timezone.utc)
    last = db.get_meta(con, f"scores_last:{coupon.get('concurso')}")
    if last and (now - dt.datetime.fromisoformat(last)).total_seconds() < 3 * 3600:
        return cache
    pend = {}
    for n, c in cache.items():
        if not c or c.get("resultado") or not c.get("commence"):
            continue
        t = dt.datetime.fromisoformat(c["commence"].replace("Z", "+00:00"))
        if now - t > dt.timedelta(hours=2, minutes=30):
            pend.setdefault(c["sport"], []).append(n)
    if not pend:
        return cache
    db.set_meta(con, f"scores_last:{coupon.get('concurso')}", now.isoformat())
    for sport, ns in pend.items():
        if remaining(con) - 2 < config.ODDS_MIN_REMAINING:
            break
        ids = ",".join(cache[n]["event_id"] for n in ns)
        try:
            r = requests.get(f"https://api.the-odds-api.com/v4/sports/{sport}/scores",
                             params={"apiKey": config.ODDS_API_KEY, "daysFrom": 3, "eventIds": ids}, timeout=30)
        except Exception:
            continue
        if r.headers.get("x-requests-remaining") is not None:
            db.set_meta(con, "odds_quota", {"remaining": r.headers.get("x-requests-remaining"), "used": r.headers.get("x-requests-used")})
        if r.status_code != 200:
            continue
        by_id = {e["id"]: e for e in r.json()}
        for n in ns:
            e = by_id.get(cache[n]["event_id"])
            if not e or not e.get("completed") or not e.get("scores"):
                continue
            sc = {x["name"]: float(x["score"]) for x in e["scores"]}
            h, a = sc.get(cache[n]["home_team"]), sc.get(cache[n]["away_team"])
            if h is not None and a is not None:
                cache[n]["resultado"] = "L" if h > a else "E" if h == a else "V"
                cache[n]["marcador"] = [int(h), int(a)]
    db.set_meta(con, f"progol_odds:{coupon.get('concurso')}", cache)
    return cache


# ------------------------------------------------------------------ optimización (exacta)
SUBSETS = [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)]


class Space:
    """Enumera los 3^n resultados posibles de la jornada con su probabilidad exacta
    (14 partidos = 4.8 millones de combinaciones; sin ruido de simulación)."""

    def __init__(self, P):
        n = self.n = len(P)
        idx = np.arange(3 ** n, dtype=np.int64)
        self.OT = np.empty((n, 3 ** n), dtype=np.int8)       # una fila por partido
        for i in range(n - 1, -1, -1):
            self.OT[i] = idx % 3
            idx //= 3
        logp = np.zeros(3 ** n)
        for i in range(n):
            logp += np.log(np.asarray(P[i], float))[self.OT[i]]
        self.w = np.exp(logp)

    def col(self, i, subset):
        m = np.zeros(3, dtype=np.int8)
        m[list(subset)] = 1
        return m[self.OT[i]]

    def hits(self, ticket):
        """ticket: lista de subconjuntos por partido. Aciertos de la MEJOR combinación del boleto."""
        h = np.zeros(self.OT.shape[1], dtype=np.int8)
        for i, sub in enumerate(ticket):
            h += self.col(i, sub)
        return h

    def dist(self, best):
        return np.bincount(best, weights=self.w, minlength=self.n + 1)


def value(space, best, prizes):
    d = space.dist(best)
    return float(sum(v * d[k] for k, v in prizes.items() if 0 <= k <= space.n))


def combos(ticket):
    return math.prod(len(s) for s in ticket)


def metrics(space, tickets, prizes, price):
    best = np.max(np.stack([space.hits(t) for t in tickets]), axis=0)
    d = space.dist(best)
    n = space.n
    c = sum(combos(t) for t in tickets)
    return {"probs": [{"aciertos": n - j, "p": float(d[n - j:].sum())} for j in range(min(5, n))],
            "aciertos_esperados": round(float((d * np.arange(n + 1)).sum()), 2),
            "indice": round(value(space, best, prizes), 4), "combinaciones": c, "costo": price * c}


def _patterns(max_combos):
    """Formas de boleto que aprovechan el presupuesto: p. ej. 8 -> 3 dobles o 1 triple + 1 doble."""
    out = set()
    for nt in range(0, 5):
        for nd in range(0, 9):
            c = (3 ** nt) * (2 ** nd)
            if max_combos / 2 < c <= max_combos:
                out.add((3,) * nt + (2,) * nd)
    return sorted(out, key=lambda x: -math.prod(x)) or [()]


def _climb(space, P, t, best_so_far, prizes, max_combos, order):
    h = space.hits(t)
    cur = value(space, np.maximum(best_so_far, h), prizes)
    top = order[:9]
    for _ in range(5):
        improved = False
        # 1) cambiar la marca de un partido
        for i in order:
            old = space.col(i, t[i])
            best_move = None
            for sub in SUBSETS:
                if sub == t[i] or combos(t[:i] + [sub] + t[i + 1:]) > max_combos:
                    continue
                h2 = h - old + space.col(i, sub)
                v = value(space, np.maximum(best_so_far, h2), prizes)
                if v > cur * (1 + 1e-9):
                    cur, best_move = v, (sub, h2)
            if best_move:
                t[i], h, improved = best_move[0], best_move[1], True
        # 2) mover un doble/triple de un partido a otro (dos cambios a la vez)
        for i in [x for x in range(len(t)) if len(t[x]) > 1]:
            single_i = (int(np.argmax(P[i])),)
            for j in top:
                if j == i or len(t[j]) > 1:
                    continue
                for sub in SUBSETS:
                    if len(sub) != len(t[i]):
                        continue
                    t2 = t[:]
                    t2[i], t2[j] = single_i, sub
                    if combos(t2) > max_combos:
                        continue
                    h2 = h - space.col(i, t[i]) + space.col(i, single_i) - space.col(j, t[j]) + space.col(j, sub)
                    v = value(space, np.maximum(best_so_far, h2), prizes)
                    if v > cur * (1 + 1e-9):
                        t, h, cur, improved = t2, h2, v, True
                        break
                if len(t[i]) == 1:
                    break
        if not improved:
            break
    return t, h, cur


def optimize_portfolio(P, k, prizes, space, max_combos):
    """Boletos con dobles/triples (cada uno <= max_combos combinaciones), elegidos uno a uno para
    maximizar la cobertura del portafolio. Prueba varias formas de boleto (p. ej. 3 dobles o
    1 triple + 1 doble) y mejora cada una con búsqueda local exacta e incremental."""
    n = len(P)
    unc = np.argsort(np.max(P, axis=1))
    tickets, best_so_far = [], np.zeros(space.OT.shape[1], dtype=np.int8)
    used = np.zeros(n)
    for _ in range(k):
        order = sorted(range(n), key=lambda i: (used[i], list(unc).index(i)))
        best = None
        for pat in _patterns(max_combos):
            t = [(int(np.argmax(P[i])),) for i in range(n)]
            for size, i in zip(pat, order):
                t[i] = tuple(sorted(int(x) for x in np.argsort(-P[i])[:size]))
            t, h, v = _climb(space, P, t, best_so_far, prizes, max_combos, list(unc))
            if best is None or v > best[2]:
                best = (t, h, v)
        t, h, _ = best
        tickets.append(t)
        best_so_far = np.maximum(best_so_far, h)
        used += np.array([len(s) > 1 for s in t])
    return tickets


def describe(t, price=PRICE):
    d = sum(1 for s in t if len(s) == 2)
    tr = sum(1 for s in t if len(s) == 3)
    return {"dobles": d, "triples": tr, "combinaciones": combos(t), "costo": price * combos(t),
            "marcas": [[OUT[x] for x in s] for s in t]}


GAMES = {
    # tipo: (precio por combinación, premios relativos por aciertos exactos, presupuesto por quiniela)
    "progol": (15.0, PRIZES, 120),
    # Revancha y Media Semana: categoría única para el mayor número de aciertos
    "revancha": (5.0, {7: 1000, 6: 80, 5: 6}, 40),
    "media_semana": (15.0, {9: 1000, 8: 70, 7: 5}, 120),
}


def _results(rows):
    res = []
    for r in rows:
        if r.get("resultado") in OUT:
            res.append(OUT.index(r["resultado"]))
        elif r.get("status") == "post" and r.get("marcador") and None not in r["marcador"]:
            h, a = r["marcador"]
            res.append(0 if h > a else 1 if h == a else 2)
        else:
            res.append(None)
    return res


TIERS = {"progol": {14: "1er premio", 13: "2º premio", 12: "3er premio", 11: "4º premio", 10: "5º premio"}}


def validate(kind, n, tickets, res):
    """Califica cada boleto contra los resultados conocidos. Devuelve aciertos por combinación,
    premio alcanzado y, si faltan partidos, cuántos aciertos puede alcanzar todavía."""
    known = [x for x in res if x is not None]
    done = len(known) == n
    out = []
    for t in tickets:
        combos_hits = []
        for c in itertools.product(*t):
            combos_hits.append(sum(1 for o, x in zip(c, res) if x is not None and o == x))
        best = max(combos_hits)
        pending = sum(1 for x in res if x is None)
        dist = {}
        for h in combos_hits:
            dist[h] = dist.get(h, 0) + 1
        v = {"aciertos": best, "posibles": best + pending, "por_aciertos": {str(k): dist[k] for k in sorted(dist, reverse=True)}}
        if done:
            if kind == "progol":
                v["premios"] = [{"nivel": TIERS["progol"][h], "aciertos": h, "combinaciones": dist[h]}
                                for h in sorted(dist, reverse=True) if h in TIERS["progol"]]
                v["estado"] = (f"Ganador: {v['premios'][0]['nivel']} ({v['premios'][0]['aciertos']} aciertos)"
                               if v["premios"] else f"Sin premio ({best} aciertos)")
            else:
                v["estado"] = (f"Ganador ({n} aciertos)" if best == n else
                               f"{best} aciertos: cobra solo si nadie logró más (categoría única)")
        else:
            v["estado"] = f"En curso: {best} aciertos, puede llegar a {best + pending}"
        out.append(v)
    return done, out


def solve(con, kind, coupon, partidos, budget=None, prizes=None, ks=(3, 4), final=False, keep=False):
    """final=True: el concurso ya pasó; se valida y se guarda en el historial con los
    resultados que se conozcan aunque falte alguno."""
    price, default_prizes, default_budget = GAMES[kind]
    prizes = {int(k): float(v) for k, v in (prizes or default_prizes).items()}
    max_combos = max(1, int(float(budget or default_budget) // price))
    concurso = f"{kind}-{coupon.get('concurso')}"
    sub = {"partidos": partidos, "cierre": coupon.get("cierre"), "concurso": concurso}
    rows = match_probs(con, sub)
    auto = auto_scores(con, sub, auto_odds(con, sub, rows))
    for r in rows:
        a = auto.get(str(r["n"]))
        if r["fuente"] == "sin datos" and a:
            r["p"], r["fuente"], r["liga"] = a["p"], "momios automáticos", a["liga"].replace("soccer_", "").replace("_", " ").title()
        if a and a.get("resultado") and not r.get("resultado"):
            r["resultado"], r["marcador_auto"] = a["resultado"], a.get("marcador")
        r["pick"] = OUT[int(np.argmax(r["p"]))]
        r["dudoso"] = max(r["p"]) < 0.5
    P = np.array([r["p"] for r in rows])
    res = _results(rows)
    started = any(x is not None for x in res) or any(r.get("status") in ("in", "post") for r in rows)
    ck = json.dumps([P.round(3).tolist(), max_combos, prizes, max(ks)])
    cached = db.get_meta(con, f"progol_cache:{concurso}")
    if not cached:                                   # formato anterior (una caché por tipo de juego)
        old = db.get_meta(con, f"progol_cache:{kind}")
        cached = old if old and old.get("concurso") == concurso else None
    space = Space(P)
    if cached and (cached.get("key") == ck or (started and cached.get("concurso") == concurso)):
        tickets = [[tuple(x) for x in t] for t in cached["tickets"]]   # al iniciar el concurso los boletos se congelan
    else:
        tickets = optimize_portfolio(P, max(ks), prizes, space, max_combos)
        db.set_meta(con, f"progol_cache:{concurso}", {"key": ck, "concurso": concurso,
                                                  "tickets": [[list(x) for x in t] for t in tickets]})
    out = {"tipo": kind, "concurso": coupon.get("concurso"), "cierre": coupon.get("cierre"), "partidos": rows,
           "precio": price, "presupuesto_por_quiniela": max_combos * price, "estrategias": [],
           "congelado": started}
    done, val = validate(kind, len(rows), tickets, res) if any(x is not None for x in res) else (False, None)
    for k in ks:
        e = {"k": k, "boletos": [describe(t, price) for t in tickets[:k]], **metrics(space, tickets[:k], prizes, price)}
        if val:
            for b, v in zip(e["boletos"], val):
                b["validacion"] = v
                b["aciertos"] = v["aciertos"]
        out["estrategias"].append(e)
    if val:
        out["resultados"] = [OUT[x] if x is not None else None for x in res]
        out["validado"] = done
        out["resultados_conocidos"] = sum(1 for x in res if x is not None)
    if final and val:
        done = True
    if done or (keep and val):          # keep: concurso anterior, se guarda aunque vaya a medias
        hist = {"tipo": kind, "concurso": coupon.get("concurso"), "cierre": coupon.get("cierre"),
                "resultados": out["resultados"], "completo": out.get("resultados_conocidos") == len(rows), "partidos": [f"{r['local']} vs {r['visita']}" for r in rows],
                "boletos": [{"marcas": describe(t, price)["marcas"], "costo": describe(t, price)["costo"], **v}
                            for t, v in zip(tickets, val)]}
        db.set_meta(con, f"hist:{concurso}", hist)
        idx = [x for x in (db.get_meta(con, "quiniela_hist") or []) if x != concurso]
        db.set_meta(con, "quiniela_hist", ([concurso] + idx)[:30])
    return out


def _rotate(con, kind, coupon):
    """Si la guía oficial ya trae un concurso nuevo, el anterior se guarda para seguir
    validándolo hasta que terminen sus partidos."""
    cur = db.get_meta(con, f"coupon_cur:{kind}")
    if cur and coupon and cur.get("concurso") != coupon.get("concurso"):
        db.set_meta(con, f"coupon_prev:{kind}", cur)
    if coupon:
        db.set_meta(con, f"coupon_cur:{kind}", coupon)


def _finish_prev(con, kind, run):
    import datetime as dt
    prev = db.get_meta(con, f"coupon_prev:{kind}")
    if not prev:
        return
    end = prev.get("cierre") or features.today_str()
    expired = dt.date.fromisoformat(features.today_str()) > dt.date.fromisoformat(end) + dt.timedelta(days=4)
    try:
        outs = run(prev, expired)
    except Exception as e:  # noqa: BLE001
        log.warning("concurso anterior %s: %s", kind, e)
        outs = []
    if expired or (outs and all(o and o.get("validado") for o in outs)):
        con.execute("DELETE FROM meta WHERE k=?", (f"coupon_prev:{kind}",))


def build(con, coupon=None):
    """Progol (14) + Revancha (7) desde progol.json y Media Semana (9) desde media_semana.json."""
    coupon = coupon or load_coupon()

    def run(cp, final=False):        # final=None: concurso vigente (no se guarda a medias)
        res = [solve(con, "progol", cp, cp["partidos"], cp.get("presupuesto_por_quiniela"), cp.get("premios"),
                     final=final, keep=final is not None)]
        if cp.get("revancha"):
            res.append(solve(con, "revancha", cp, cp["revancha"], cp.get("presupuesto_revancha"),
                             final=final, keep=final is not None))
        return res
    _rotate(con, "progol", coupon)
    _finish_prev(con, "progol", run)
    out = {}
    if coupon and coupon.get("partidos"):
        out = solve(con, "progol", coupon, coupon["partidos"], coupon.get("presupuesto_por_quiniela"), coupon.get("premios"))
        if coupon.get("revancha"):
            out["revancha"] = solve(con, "revancha", coupon, coupon["revancha"], coupon.get("presupuesto_revancha"))
    return out or None


def build_media(con, coupon=None):
    coupon = coupon or load_coupon(config.BASE_DIR / "media_semana.json")
    _rotate(con, "media_semana", coupon)
    _finish_prev(con, "media_semana", lambda cp, final=False: [solve(
        con, "media_semana", cp, cp["partidos"], cp.get("presupuesto_por_quiniela"), cp.get("premios"),
        final=final, keep=True)])
    if not coupon or not coupon.get("partidos"):
        return None
    return solve(con, "media_semana", coupon, coupon["partidos"], coupon.get("presupuesto_por_quiniela"), coupon.get("premios"))
