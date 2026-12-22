"""Importa la quiniela oficial desde la "Guía de la quiniela" (PDF) de la Lotería Nacional.

Progol + Revancha: .../progol_guia_quiniela/GUIA.pdf        (14 + 7 casilleros)
Media Semana:      .../progol_media_guia_quiniela/guiamedia.pdf (9 casilleros)

El PDF trae, para cada casillero, una descripción y luego "LOCAL VS / CASILLERO n / VISITA".
A veces el nombre del local queda desacomodado (p. ej. un "ATLAS" de la plantilla o el local
impreso al final de la hoja). Por eso el local se valida contra la descripción del partido y, si
no coincide, se toma de ahí (el primer equipo que se describe es el local).
Solo se escribe el JSON si el PDF trae exactamente los casilleros esperados y un concurso nuevo.
"""
import datetime as dt
import json
import logging
import re
import time
import unicodedata
from io import BytesIO
from pathlib import Path

import requests

from . import config

log = logging.getLogger("importar")
BASE = "https://www.loterianacional.gob.mx/Documentos/juegos/Concursosysorteos"
URLS = {"progol": f"{BASE}/progol_guia_quiniela/GUIA.pdf",
        "media_semana": f"{BASE}/progol_media_guia_quiniela/guiamedia.pdf"}
MESES = {m: i for i, m in enumerate(["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
                                     "septiembre", "octubre", "noviembre", "diciembre"], 1)}
# nombres del boleto -> nombre más parecido al de ESPN / The Odds API
TRADUCE = {"NAPOLES": "Napoli", "MILAN": "AC Milan", "INTER DE MILAN": "Internazionale", "MARSELLA": "Marseille",
           "BOLONIA": "Bologna", "NIZA": "Nice", "ESTRASBURGO": "Strasbourg", "MONACO": "Monaco",
           "ATHLETIC DE BILBAO": "Athletic Club", "BAYERN MUNICH": "Bayern Munich", "BAYERN MUNCHEN": "Bayern Munich",
           "SPORTING DE LISBOA": "Sporting CP", "OPORTO": "FC Porto", "C. AZUL": "Cruz Azul", "AGUILAS": "América",
           "AMERICA": "América", "S. LAGUNA": "Santos Laguna", "NOTTINGHAM": "Nottingham Forest",
           "LEVERKUSEN": "Bayer Leverkusen", "DORTMUND": "Borussia Dortmund", "TOTTENHAM": "Tottenham Hotspur",
           "WOLVERHAMPTON": "Wolverhampton Wanderers", "PSG": "Paris Saint-Germain", "PARIS SG": "Paris Saint-Germain",
           "BOCA JRS": "Boca Juniors", "ESTADOS UNIDOS": "United States", "E.U.A.": "United States"}
SUBJ = re.compile(r"(?:^|[.)]\s+|\n)([A-ZÁÉÍÓÚÑ][\wÁÉÍÓÚÑáéíóúñ./' ]{1,40}?)\s+(?:se encuentra|se ubica|enfrentó|clasificó|"
                  r"en su último|ganó|empató|perdió)")
CASILLA = re.compile(r"(?P<local>[^\n]*?)[ \t]*\bVS[ \t]*\n\s*CASILLERO\s+(?P<n>\d+)\s*\n(?P<visita>[^\n]+)")


def _plain(s):
    return unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().upper().strip()


KEEP = {"PSV", "PAOK", "AEK", "CD", "FC", "LASK", "AZ", "RB", "AC", "PSG", "LDU", "UNAM", "UANL"}
LOWER = {"DE", "LA", "DEL", "Y"}


def clean(name):
    name = re.sub(r"(?<=[A-Za-z])0(?=[A-Za-z])", "O", name or "")      # "R0sario" -> "ROsario"
    name = re.sub(r"\s+", " ", name).strip()
    fem = re.search(r"\s(F|FEMENIL)\.?$", name, re.I)
    base = name[:fem.start()] if fem else name
    out = TRADUCE.get(_plain(base))
    if not out:
        words = []
        for i, w in enumerate(base.split()):
            pw = _plain(w)
            words.append(w.upper() if pw in KEEP else w.lower() if (pw in LOWER and i) else w[:1].upper() + w[1:].lower())
        out = " ".join(words)
    return f"{out} Femenil" if fem else out


def parse(text, expected):
    """expected: lista de tamaños de bloque, p. ej. [14, 7] o [9]."""
    m = re.search(r"CONCURSO\s*\n?\s*(\d{3,5})", text)
    concurso = int(m.group(1)) if m else None
    found, last_end = [], 0
    for mt in CASILLA.finditer(text):
        desc = text[last_end:mt.start()]
        local, visita = mt.group("local").strip(), mt.group("visita").strip()
        subjects = [s.strip() for s in SUBJ.findall(desc)]
        pl = _plain(local)
        if not local or re.search(r"[\d()]", local) or not any(_plain(s)[:5] in pl or pl[:5] in _plain(s) for s in subjects if s):
            # local desacomodado: el primer equipo descrito que no sea el visitante
            cand = [s for s in subjects if _plain(s)[:5] not in _plain(visita)]
            if cand:
                local = cand[0]
        found.append((int(mt.group("n")), local, visita))
        last_end = mt.end()
    blocks, cur = [], []
    for n, l, v in found:
        if n == 1 and cur:
            blocks.append(cur)
            cur = []
        cur.append({"local": clean(l), "visita": clean(v)})
    if cur:
        blocks.append(cur)
    ok = [len(b) for b in blocks] == expected and all(p["local"] and p["visita"] for b in blocks for p in b)
    cierre = None
    # "CIERRE DE VENTA\nMartes, 22 de diciembre," / "Martes 8 de diciembre," ... La guía a veces trae
    # restos de plantillas viejas: se toma la fecha más cercana a hoy.
    today = dt.date.today()
    y = re.search(r"DE (20\d\d)", text)
    cands = []
    for mc in re.finditer(r"CIERRE DE VENTA[\s\S]{0,60}?(\d{1,2})\s+de\s+([a-záéíóú]+)", text, re.I):
        if mc.group(2).lower() not in MESES:
            continue
        for year in ({int(y.group(1))} if y else set()) | {today.year - 1, today.year, today.year + 1}:
            try:
                cands.append(dt.date(year, MESES[mc.group(2).lower()], int(mc.group(1))))
            except ValueError:
                pass
    if cands:
        cierre = min(cands, key=lambda d: abs((d - today).days) + (0 if not y or d.year == int(y.group(1)) else 400))
    return {"concurso": concurso, "bloques": blocks, "valido": ok, "cierre_venta": cierre.isoformat() if cierre else None}


def download(url):
    r = requests.get(url, params={"v": int(time.time())}, timeout=40,
                     headers={"User-Agent": "Mozilla/5.0 (athena-futbol)"})
    r.raise_for_status()
    from pypdf import PdfReader
    return "\n".join(p.extract_text() or "" for p in PdfReader(BytesIO(r.content)).pages)


def update(kind, text=None, path=None):
    """Actualiza progol.json o media_semana.json. Devuelve un mensaje con lo que hizo."""
    path = Path(path or config.BASE_DIR / ("progol.json" if kind == "progol" else "media_semana.json"))
    expected = [14, 7] if kind == "progol" else [9]
    try:
        text = text or download(URLS[kind])
    except Exception as e:
        return f"{kind}: no se pudo descargar la guía oficial ({e}); se conserva el archivo actual"
    res = parse(text, expected)
    if not res["valido"]:
        return f"{kind}: la guía no tiene el formato esperado {expected} (encontrado {[len(b) for b in res['bloques']]}); se conserva el archivo actual"
    cur = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if cur.get("bloquear_importacion"):
        return f"{kind}: importación desactivada en el archivo"
    extra = 3 if kind == "progol" else 2          # los partidos terminan unos días después del cierre de venta
    cierre = (dt.date.fromisoformat(res["cierre_venta"]) + dt.timedelta(days=extra)).isoformat() if res["cierre_venta"] else None
    if cur.get("concurso") == res["concurso"] and not any("EJEMPLO" in p.get("local", "") for p in cur.get("partidos", [])):
        if cierre and not cur.get("cierre"):        # completa la fecha si antes no se pudo leer
            cur["cierre"] = cierre
            path.write_text(json.dumps(cur, ensure_ascii=False, indent=1), encoding="utf-8")
            return f"{kind}: concurso {res['concurso']}: fecha de cierre completada ({cierre})"
        return f"{kind}: concurso {res['concurso']} ya cargado"
    new = {k: v for k, v in cur.items() if k.startswith("_") or k.startswith("presupuesto") or k == "premios"}
    new.update({"concurso": res["concurso"], "cierre": cierre, "fuente": "Guía oficial de la Lotería Nacional",
                "partidos": res["bloques"][0]})
    if kind == "progol":
        new["revancha"] = res["bloques"][1]
    path.write_text(json.dumps(new, ensure_ascii=False, indent=1), encoding="utf-8")
    return f"{kind}: concurso {res['concurso']} importado ({' + '.join(str(len(b)) for b in res['bloques'])} partidos)"
