"""Validación walk-forward: cada semana se reajustan los modelos SOLO con partidos previos y se
predicen los siguientes. Aprende pesos (Brier por mercado), la escala del modelo difuso, la
calibración del consenso y produce la curva de confiabilidad."""
import datetime as dt

import numpy as np
import pandas as pd

from . import consensus, db, features
from .pipeline import Models

from . import config as _cfg

# mercado lógico -> (mercado real, línea, selecciones). Las líneas de goles se evalúan por separado.
MARKETS = {"h2h": ("h2h", None, ["Home", "Draw", "Away"]),
           "double_chance": ("double_chance", None, ["1X", "X2", "12"]),
           **{f"totals@{l:g}": ("totals", l, ["Over", "Under"]) for l in _cfg.TOTAL_LINES},
           "btts": ("btts", None, ["Yes", "No"])}


def _outcome(key, sel, hs, as_):
    from .pipeline import grade
    mk, line, _ = MARKETS[key]
    return 1.0 if grade(mk, sel, line, hs, as_) == "win" else 0.0


def tune_half_life(con, hist_all, eval_from, candidates=(120, 200, 365), step=28):
    """Elige la vida media del decaimiento temporal de Dixon-Coles con la log-verosimilitud
    predictiva (1X2 y goles) en bloques de 4 semanas. Dixon y Coles (1997) usaron ~1 año."""
    from .models.soccer_models import DixonColes
    from .pipeline import grade
    dates = sorted(d for d in hist_all.date.unique() if d >= eval_from)
    if len(dates) < 20:
        return None, {}
    cuts = dates[::max(1, len(dates) // 18)][:18]
    scores = {}
    for hl in candidates:
        ll, n = 0.0, 0
        for c in cuts:
            train = hist_all[hist_all.date < c]
            test = hist_all[(hist_all.date >= c) & (hist_all.date < (pd.Timestamp(c) + pd.Timedelta(days=step)).date().isoformat())]
            if len(train) < 300 or test.empty:
                continue
            m = DixonColes(hl).fit(train, c)
            for g in test.itertuples():
                p = m.predict(g.home, g.away, g.league)
                y = 0 if g.home_score > g.away_score else 1 if g.home_score == g.away_score else 2
                po = p.p("totals", "Over", 2.5)
                yo = 1 if g.home_score + g.away_score > 2.5 else 0
                ll += -np.log(max([p.home, p.draw, p.away][y], 1e-4)) - np.log(max(po if yo else 1 - po, 1e-4))
                n += 1
        if n:
            scores[hl] = round(ll / n, 5)
    if not scores:
        return None, {}
    best = min(scores, key=scores.get)
    db.set_meta(con, "decay_half_life", best)
    db.set_meta(con, "decay_tuned_at", dt.datetime.utcnow().isoformat())
    return best, scores


def run(con, refit_every=7, warmup=400, eval_days=None):
    hist_all = features.load_history(con, "9999-12-31")
    if len(hist_all) < warmup + 100:
        return {"error": f"Se necesitan al menos {warmup + 100} partidos terminados (hay {len(hist_all)})."}
    from . import config
    eval_from = (pd.Timestamp.today() - pd.Timedelta(days=eval_days or config.BACKTEST_EVAL_DAYS)).date().isoformat()
    dates = sorted(d for d in hist_all.date.unique() if d >= eval_from)   # entrena con todo, evalúa lo reciente
    # vida media del decaimiento: se ajusta una vez por semana
    tuned = db.get_meta(con, "decay_tuned_at")
    hl_info = None
    if not tuned or (dt.datetime.utcnow() - dt.datetime.fromisoformat(tuned)).days >= 7:
        hl_info = tune_half_life(con, hist_all, eval_from)
    recs, M, last = [], None, None
    for d in dates:
        hist = hist_all[hist_all.date < d]
        if len(hist) < warmup:
            continue
        if M is None or (pd.Timestamp(d) - pd.Timestamp(last)).days >= refit_every:
            M, last = Models(con, hist, d), d
            M.gd_scale = 1.0   # se calibra abajo; aquí se guarda la ventaja difusa cruda
        for g in hist_all[hist_all.date == d].itertuples():
            ctx = features.game_context(hist, g.home, g.away, d)
            dists, adv, _ = M.all(g.home, g.away, g.league, ctx)
            rec = {"date": d, "hs": g.home_score, "as_": g.away_score, "adv": adv,
                   "lh_dc": dists["dixon_coles"].lh, "la_dc": dists["dixon_coles"].la}
            for name, pr in dists.items():
                if name == "fuzzy":
                    continue
                for key, (mk, line, sels) in MARKETS.items():
                    for s in sels:
                        rec[f"{name}|{key}|{s}"] = pr.p(mk, s, line)
            recs.append(rec)
    df = pd.DataFrame(recs)
    if df.empty:
        return {"error": "Sin datos para evaluar"}

    # escala del modelo difuso (ventaja -> diferencia de goles) por log-loss del 1X2
    from .models.soccer_models import Probs, score_matrix
    rho = M.dc.rho
    y1x2 = np.where(df.hs > df.as_, 0, np.where(df.hs == df.as_, 1, 2))
    best, best_ll = 1.4, 9
    for sc in np.arange(0.4, 2.61, 0.2):
        ll = 0
        for r, y in zip(df.itertuples(), y1x2):
            tot, gd = r.lh_dc + r.la_dc, r.adv * sc
            p = Probs(score_matrix(max((tot + gd) / 2, .1), max((tot - gd) / 2, .1), rho))
            ll -= np.log(max([p.home, p.draw, p.away][y], 1e-4))
        if ll < best_ll:
            best, best_ll = float(sc), ll
    db.set_meta(con, "fuzzy_gd_scale", round(best, 2))
    for r_i, r in enumerate(df.itertuples()):
        tot, gd = r.lh_dc + r.la_dc, r.adv * best
        p = Probs(score_matrix(max((tot + gd) / 2, .1), max((tot - gd) / 2, .1), rho))
        for mk in ("h2h", "double_chance"):
            for s in MARKETS[mk][2]:
                df.loc[df.index[r_i], f"fuzzy|{mk}|{s}"] = p.p(mk, s)

    now = dt.datetime.utcnow().isoformat()
    out = {"n": len(df), "from": df.date.min(), "to": df.date.max(), "models": {}, "fuzzy_gd_scale": best,
           "half_life": {"elegida": db.get_meta(con, "decay_half_life"), "log_loss": hl_info[1] if hl_info else None}}
    models = sorted({c.split("|")[0] for c in df.columns if "|" in c})
    for mk, (mk_real, line, sels) in MARKETS.items():
        ys = {s: np.array([_outcome(mk, s, a, b) for a, b in zip(df.hs, df.as_)]) for s in sels}
        perf_key = "totals" if mk == "totals@2.5" else (None if mk_real == "totals" else mk)
        for m in models:
            cols = [f"{m}|{mk}|{s}" for s in sels]
            if not all(c in df for c in cols):
                continue
            sub = df[cols].notna().all(axis=1)
            if sub.sum() < 100:
                continue
            P = np.clip(np.concatenate([df.loc[sub, c].to_numpy(float) for c in cols]), 1e-4, 1 - 1e-4)
            Y = np.concatenate([ys[s][sub.to_numpy()] for s in sels])
            brier = float(np.mean((P - Y) ** 2))
            ll = float(-np.mean(Y * np.log(P) + (1 - Y) * np.log(1 - P)))
            out["models"].setdefault(mk, {})[m] = {"n": int(sub.sum()), "brier": round(brier, 4), "logloss": round(ll, 4)}
            if perf_key:
                db.upsert(con, "model_perf", {"model": m, "market": perf_key, "n": int(sub.sum()), "brier": brier,
                                              "logloss": ll, "weight": None, "updated": now})
        # consenso sin mercado con los pesos aprendidos + calibración de Platt (por línea en goles)
        w = consensus.weights(con, mk_real)
        use = [m for m in models if f"{m}|{mk}|{sels[0]}" in df and m in w]
        P, Y = [], []
        for s in sels:
            L = np.zeros(len(df))
            W = np.zeros(len(df))
            for m in use:
                v = df[f"{m}|{mk}|{s}"].to_numpy(float)
                ok = ~np.isnan(v)
                L[ok] += w[m] * np.log(np.clip(v[ok], 1e-4, 1 - 1e-4) / (1 - np.clip(v[ok], 1e-4, 1 - 1e-4)))
                W[ok] += w[m]
            P.append(1 / (1 + np.exp(-L / np.maximum(W, 1e-9))))
            Y.append(ys[s])
        P, Y = np.concatenate(P), np.concatenate(Y)
        a, b = consensus.fit_platt(P.tolist(), Y.tolist())
        db.upsert(con, "calibration", {"market": mk, "a": a, "b": b, "n": len(P), "updated": now})
        if perf_key and perf_key != mk:
            db.upsert(con, "calibration", {"market": perf_key, "a": a, "b": b, "n": len(P), "updated": now})
        cal = 1 / (1 + np.exp(-(a * np.log(P / (1 - P)) + b)))
        out.setdefault("consensus", {})[mk] = {"brier": round(float(np.mean((cal - Y) ** 2)), 4), "platt": [round(a, 3), round(b, 3)]}
        if mk == "double_chance":   # curva de confiabilidad en el mercado clave de la escalera
            bins = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0]
            out["reliability"] = []
            for lo, hi in zip(bins[:-1], bins[1:]):
                msk = (cal >= lo) & (cal < hi)
                if msk.sum():
                    out["reliability"].append({"bin": f"{int(lo * 100)}-{int(hi * 100)}%", "n": int(msk.sum()),
                                               "predicted": round(float(cal[msk].mean()), 3),
                                               "observed": round(float(Y[msk].mean()), 3)})
    acc = np.mean(np.argmax(df[["dixon_coles|h2h|Home", "dixon_coles|h2h|Draw", "dixon_coles|h2h|Away"]].to_numpy(), 1) == y1x2)
    out["accuracy_1x2_dc"] = round(float(acc), 4)
    db.set_meta(con, "backtest", out)
    return out
