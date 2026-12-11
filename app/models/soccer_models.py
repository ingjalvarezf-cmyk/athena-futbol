"""Modelos de goles para fútbol. Todos producen una matriz de probabilidades de marcador
(goles local x goles visita), de donde salen 1X2, doble oportunidad, más/menos y ambos anotan.

1. Dixon-Coles: Poisson con ataque/defensa por equipo, ventaja local, nivel goleador por liga,
   decaimiento temporal, encogimiento (ridge) y corrección rho para marcadores bajos.
2. Elo-goles: Elo con margen de goles; la diferencia de Elo se traduce a diferencia esperada
   de goles (regresión sobre el historial) y se reparte con el promedio goleador de la liga.
3. Tiros (xG aproximado): tiros a puerta generados/concedidos ajustados por rival, convertidos
   a goles esperados con la tasa de conversión histórica.
"""
import math

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

from .. import config
from ..features import decay_weights

G = config.MAX_GOALS


def score_matrix(lh, la, rho=0.0):
    lh, la = max(lh, 0.05), max(la, 0.05)
    m = np.outer(poisson.pmf(np.arange(G + 1), lh), poisson.pmf(np.arange(G + 1), la))
    if rho:
        m[0, 0] *= 1 - lh * la * rho
        m[0, 1] *= 1 + lh * rho
        m[1, 0] *= 1 + la * rho
        m[1, 1] *= 1 - rho
        m = np.clip(m, 0, None)
    return m / m.sum()


class Probs:
    """Probabilidades derivadas de una matriz de marcador."""

    def __init__(self, m, lh=None, la=None):
        self.m, self.lh, self.la = m, lh, la
        self.home = float(np.tril(m, -1).sum())
        self.draw = float(np.trace(m))
        self.away = float(np.triu(m, 1).sum())
        tot = np.add.outer(np.arange(G + 1), np.arange(G + 1))
        self._tot = tot

    def p(self, market, sel, line=None):
        if market == "h2h":
            return {"Home": self.home, "Draw": self.draw, "Away": self.away}.get(sel)
        if market == "double_chance":
            return {"1X": self.home + self.draw, "X2": self.draw + self.away, "12": self.home + self.away}.get(sel)
        if market == "totals":
            over = float(self.m[self._tot > line].sum())
            push = float(self.m[self._tot == line].sum())  # líneas enteras: devolución
            if sel == "Over":
                return over / (1 - push) if push < 1 else None
            return (1 - over - push) / (1 - push) if push < 1 else None
        if market == "btts":
            yes = float(self.m[1:, 1:].sum())
            return yes if sel == "Yes" else 1 - yes
        return None

    def top_scores(self, k=3):
        idx = np.dstack(np.unravel_index(np.argsort(-self.m.ravel()), self.m.shape))[0][:k]
        return [(int(i), int(j), round(float(self.m[i, j]), 3)) for i, j in idx]


# ------------------------------------------------------------------ 1. Dixon-Coles
class DixonColes:
    name = "dixon_coles"

    def __init__(self, half_life=None):
        self.half_life = half_life

    def fit(self, hist: pd.DataFrame, ref_date):
        h = hist.copy()
        teams = sorted(set(h.home) | set(h.away))
        leagues = sorted(set(h.league))
        ti = {t: i for i, t in enumerate(teams)}
        li = {l: i for i, l in enumerate(leagues)}
        n, nl = len(teams), len(leagues)
        hi, ai = h.home.map(ti).to_numpy(), h.away.map(ti).to_numpy()
        lgi = h.league.map(li).to_numpy()
        gh, ga = h.home_score.to_numpy(float), h.away_score.to_numpy(float)
        w = decay_weights(h.date, ref_date, self.half_life)
        lam = config.RIDGE_LAMBDA

        def unpack(x):
            return x[:n], x[n:2 * n], x[2 * n], x[2 * n + 1:2 * n + 1 + nl]

        def nll(x):
            att, de, home, lg = unpack(x)
            lh = np.exp(lg[lgi] + home + att[hi] - de[ai])
            la = np.exp(lg[lgi] + att[ai] - de[hi])
            ll = w * (gh * np.log(lh) - lh + ga * np.log(la) - la)
            pen = lam * (np.sum(att ** 2) + np.sum(de ** 2)) / 2
            g = -(ll.sum()) + pen
            # gradiente analítico
            rh, ra = w * (gh - lh), w * (ga - la)
            gatt = -(np.bincount(hi, rh, n) + np.bincount(ai, ra, n)) + lam * att
            gde = (np.bincount(ai, rh, n) + np.bincount(hi, ra, n)) + lam * de
            ghome = -rh.sum()
            glg = -(np.bincount(lgi, rh, nl) + np.bincount(lgi, ra, nl))
            return g, np.concatenate([gatt, gde, [ghome], glg])

        x0 = np.concatenate([np.zeros(2 * n), [0.25], np.full(nl, math.log(1.35))])
        res = minimize(nll, x0, jac=True, method="L-BFGS-B")
        att, de, home, lg = unpack(res.x)
        self.att, self.de = dict(zip(teams, att)), dict(zip(teams, de))
        self.home_adv, self.lg = float(home), dict(zip(leagues, lg))
        # rho por máxima verosimilitud en malla
        lh = np.exp(lg[lgi] + home + att[hi] - de[ai])
        la = np.exp(lg[lgi] + att[ai] - de[hi])
        best, self.rho = -1e18, 0.0
        for rho in np.arange(-0.2, 0.051, 0.01):
            tau = np.ones_like(gh)
            m00, m01, m10, m11 = (gh == 0) & (ga == 0), (gh == 0) & (ga == 1), (gh == 1) & (ga == 0), (gh == 1) & (ga == 1)
            tau[m00] = 1 - lh[m00] * la[m00] * rho
            tau[m01] = 1 + lh[m01] * rho
            tau[m10] = 1 + la[m10] * rho
            tau[m11] = 1 - rho
            if (tau <= 0).any():
                continue
            ll = float(np.sum(w * np.log(tau)))
            if ll > best:
                best, self.rho = ll, float(rho)
        return self

    def rates(self, home, away, league, neutral=False):
        lg = self.lg.get(league, np.mean(list(self.lg.values())))
        lh = math.exp(lg + (0 if neutral else self.home_adv) + self.att.get(home, 0) - self.de.get(away, 0))
        la = math.exp(lg + self.att.get(away, 0) - self.de.get(home, 0))
        return lh, la

    def predict(self, home, away, league, shift=0.0):
        lh, la = self.rates(home, away, league)
        lh, la = max(lh + shift / 2, 0.1), max(la - shift / 2, 0.1)
        return Probs(score_matrix(lh, la, self.rho), lh, la)


# ------------------------------------------------------------------ 2. Elo-goles
class EloGoals:
    name = "elo"

    def __init__(self, k=22, hfa=65):
        self.k, self.hfa, self.r = k, hfa, {}

    def fit(self, hist: pd.DataFrame, ref_date=None):
        self.r, diffs, gds = {}, [], []
        for g in hist.itertuples():
            rh, ra = self.r.get(g.home, 1500), self.r.get(g.away, 1500)
            d = rh + self.hfa - ra
            diffs.append(d)
            gd = g.home_score - g.away_score
            gds.append(gd)
            exp = 1 / (1 + 10 ** (-d / 400))
            res = 1.0 if gd > 0 else 0.5 if gd == 0 else 0.0
            mult = 1 if abs(gd) <= 1 else (1.5 if abs(gd) == 2 else (11 + abs(gd)) / 8)
            delta = self.k * mult * (res - exp)
            self.r[g.home], self.r[g.away] = rh + delta, ra - delta
        x, y = np.array(diffs[len(diffs) // 4:]), np.array(gds[len(gds) // 4:], float)
        self.slope = float(np.sum(x * y) / max(np.sum(x * x), 1)) if len(x) > 50 else 1 / 280
        self.avg_goals = hist.groupby("league").apply(lambda d: (d.home_score + d.away_score).tail(300).mean()).to_dict()
        return self

    def predict(self, home, away, league, shift=0.0):
        d = self.r.get(home, 1500) + self.hfa - self.r.get(away, 1500)
        gd = d * self.slope + shift
        tot = self.avg_goals.get(league, 2.7)
        lh, la = max((tot + gd) / 2, 0.15), max((tot - gd) / 2, 0.15)
        return Probs(score_matrix(lh, la, -0.06), lh, la)


# ------------------------------------------------------------------ 3. Tiros (xG aproximado)
class ShotsModel:
    name = "shots"

    def fit(self, hist: pd.DataFrame, box: pd.DataFrame, ref_date):
        self.ok = False
        if box is None or box.empty:
            return self
        b = box.dropna(subset=["sot"])
        g = hist[["id", "date", "home", "away", "league", "home_score", "away_score"]]
        hb = b[b.is_home == 1][["game_id", "sot"]].rename(columns={"game_id": "id", "sot": "sot_h"})
        ab = b[b.is_home == 0][["game_id", "sot"]].rename(columns={"game_id": "id", "sot": "sot_a"})
        d = g.merge(hb, on="id").merge(ab, on="id")
        if len(d) < 150:
            return self
        self.ok = True
        w = decay_weights(d.date, ref_date)
        self.conv = float(np.sum(w * (d.home_score + d.away_score)) / max(np.sum(w * (d.sot_h + d.sot_a)), 1))
        self.lg_sot = float(np.average((d.sot_h + d.sot_a) / 2, weights=w))
        self.home_ratio = float(np.average(d.sot_h, weights=w) / max(np.average(d.sot_a, weights=w), 0.1))
        recs = pd.concat([
            pd.DataFrame({"team": d.home, "opp": d.away, "f": d.sot_h, "w": w}),
            pd.DataFrame({"team": d.away, "opp": d.home, "f": d.sot_a, "w": w})])
        F = {t: self.lg_sot for t in set(recs.team) | set(recs.opp)}
        A = dict(F)
        prior = 5.0
        for _ in range(10):
            recs["fa"] = recs.f * self.lg_sot / recs.opp.map(A)
            recs["aa"] = recs.f * self.lg_sot / recs.team.map(F)
            for t, grp in recs.groupby("team"):
                F[t] = (np.sum(grp.fa * grp.w) + prior * self.lg_sot) / (grp.w.sum() + prior)
            for t, grp in recs.groupby("opp"):
                A[t] = (np.sum(grp.aa * grp.w) + prior * self.lg_sot) / (grp.w.sum() + prior)
        self.F, self.A = F, A
        return self

    def predict(self, home, away, league, shift=0.0):
        if not self.ok:
            return None
        r = math.sqrt(self.home_ratio)
        sh = self.F.get(home, self.lg_sot) * self.A.get(away, self.lg_sot) / self.lg_sot * r
        sa = self.F.get(away, self.lg_sot) * self.A.get(home, self.lg_sot) / self.lg_sot / r
        lh, la = max(sh * self.conv + shift / 2, 0.1), max(sa * self.conv - shift / 2, 0.1)
        return Probs(score_matrix(lh, la, -0.06), lh, la)


def implied_rates(fair1x2, p_over25=None, rho=-0.06, total_hint=2.6):
    """Goles esperados (local, visita) implícitos en el mercado: se buscan las tasas cuya matriz
    de marcadores reproduce el 1X2 sin margen y, si existe, la probabilidad de más de 2.5 goles.
    Así el mercado aporta su opinión también en líneas o mercados sin momio propio."""
    target = np.array([fair1x2["Home"], fair1x2["Draw"], fair1x2["Away"]])

    def loss(x):
        lh, la = np.exp(x)
        p = Probs(score_matrix(lh, la, rho))
        err = np.sum((np.array([p.home, p.draw, p.away]) - target) ** 2)
        if p_over25 is not None:
            err += 2 * (p.p("totals", "Over", 2.5) - p_over25) ** 2
        else:
            err += 0.002 * (lh + la - total_hint) ** 2
        return err

    res = minimize(loss, np.log([total_hint * 0.55, total_hint * 0.45]), method="Nelder-Mead",
                   options={"xatol": 1e-4, "fatol": 1e-9, "maxiter": 400})
    lh, la = np.exp(res.x)
    return float(lh), float(la)
