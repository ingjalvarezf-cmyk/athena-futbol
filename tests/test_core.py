"""Pruebas básicas: python -m pytest -q"""
from app.consensus import fit_platt
from app.models.fuzzy import FuzzyGameModel
from app.models.soccer_models import Probs, score_matrix
from app.pipeline import fair_probs, grade
from app.teams import similarity


def test_score_matrix_sums():
    p = Probs(score_matrix(1.6, 1.1, -0.08))
    assert abs(p.home + p.draw + p.away - 1) < 1e-9
    assert abs(p.p("double_chance", "1X") - (p.home + p.draw)) < 1e-9
    assert abs(p.p("totals", "Over", 2.5) + p.p("totals", "Under", 2.5) - 1) < 1e-9
    assert abs(p.p("btts", "Yes") + p.p("btts", "No") - 1) < 1e-9
    assert p.home > p.away


def test_fair_probs_3way():
    f = fair_probs({"Home": [(1.8, "a")], "Draw": [(3.8, "a")], "Away": [(4.5, "a")]})
    assert abs(sum(f.values()) - 1) < 1e-9


def test_grade():
    assert grade("double_chance", "1X", None, 1, 1) == "win"
    assert grade("totals", "Under", 2.5, 2, 1) == "loss"
    assert grade("btts", "No", None, 2, 0) == "win"


def test_names():
    assert similarity("Manchester United", "Manchester Utd") == 1
    assert similarity("Internazionale", "Inter Milan") == 1


def test_fuzzy_monotonic():
    fz = FuzzyGameModel()
    ps = [fz.predict(m, 0, 0, 0)[0] for m in (-12, 0, 12)]
    assert ps[0] < ps[1] < ps[2]


def test_progol_space():
    import numpy as np
    from app.progol import Space, metrics, optimize_portfolio, combos
    P = np.array([[0.5, 0.3, 0.2]] * 6)
    prizes = {6: 1000, 5: 50, 4: 2}
    sp = Space(P)
    assert abs(sp.w.sum() - 1) < 1e-9
    t = optimize_portfolio(P, 3, prizes, sp, 8)
    assert all(combos(x) <= 8 for x in t)
    m1, m3 = metrics(sp, t[:1], prizes, 15), metrics(sp, t, prizes, 15)
    assert m3["probs"][0]["p"] >= m1["probs"][0]["p"] > 0.5 ** 6


def test_importar_guias():
    from pathlib import Path
    from app import importar
    fx = Path(__file__).parent / "fixtures"
    r = importar.parse((fx / "guia_2363.txt").read_text(encoding="utf-8"), [14, 7])
    assert r["valido"] and r["concurso"] == 2363
    assert r["bloques"][0][0] == {"local": "Guadalajara", "visita": "Cruz Azul"}
    assert r["bloques"][1][6] == {"local": "Rennes", "visita": "Monaco"}
    m = importar.parse((fx / "guiamedia_825.txt").read_text(encoding="utf-8"), [9])
    assert m["valido"] and m["concurso"] == 825 and m["bloques"][0][8]["local"] == "PSV"
