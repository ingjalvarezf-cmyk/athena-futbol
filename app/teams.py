"""Emparejamiento de nombres de clubes entre ESPN y The Odds API (nombres muy variables)."""
import difflib
import re
import unicodedata

STOP = {"fc", "cf", "club", "de", "the", "ac", "ss", "sc", "afc", "cd", "ud", "sd", "rc", "rcd", "ca", "cfc",
        "calcio", "football", "futbol", "1", "bc", "sv", "vfb", "vfl", "tsg", "fsv", "sk", "as", "us", "real_"}

ALIASES = {
    "internazionale": "inter", "inter milan": "inter", "ac milan": "milan",
    "bayern munchen": "bayern munich", "fc bayern munchen": "bayern munich",
    "manchester utd": "manchester united", "man utd": "manchester united", "man city": "manchester city",
    "wolverhampton wanderers": "wolves", "tottenham hotspur": "tottenham", "nottingham forest": "nottm forest",
    "brighton and hove albion": "brighton", "west ham united": "west ham", "newcastle united": "newcastle",
    "atletico de madrid": "atletico madrid", "athletic bilbao": "athletic club",
    "paris saint germain": "psg", "paris sg": "psg", "borussia monchengladbach": "gladbach",
    "bayer leverkusen": "leverkusen", "bayer 04 leverkusen": "leverkusen",
    "club america": "america", "cf america": "america", "guadalajara": "chivas", "cd guadalajara": "chivas",
    "pumas unam": "pumas", "unam": "pumas", "tigres uanl": "tigres", "uanl": "tigres",
    "cf monterrey": "monterrey", "rayados": "monterrey", "deportivo toluca": "toluca",
    "atletico san luis": "san luis", "queretaro fc": "queretaro", "fc juarez": "juarez",
    "mazatlan fc": "mazatlan", "club tijuana": "tijuana", "xolos": "tijuana",
    "santos laguna": "santos", "club leon": "leon", "cruz azul": "cruz azul",
}


# abreviaturas típicas del boleto de Progol y de las casas de apuestas
ABBR = {"atl": "atletico", "atl.": "atletico", "man": "manchester", "utd": "united", "r": "real",
        "b": "borussia", "dep": "deportivo", "c": "cruz", "s": "sporting", "st": "saint", "u": "universidad",
        "gral": "general", "ind": "independiente", "inter": "inter", "psg": "psg"}


def norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s.replace("&", " and "))
    s = re.sub(r"\s+", " ", s).strip()
    s = " ".join(ABBR.get(t, t) for t in s.split())
    s = ALIASES.get(s, s)
    s = ALIASES.get(s, s)
    toks = [t for t in s.split() if t not in STOP]
    s = " ".join(toks) or s
    return ALIASES.get(s, s)


FEM = ("femenil", "femenino", "women", "woman", "fem", "w")


def similarity(a: str, b: str) -> float:
    fa = any(t in FEM for t in re.sub(r"[^a-z ]", " ", (a or "").lower()).split())
    fb = any(t in FEM for t in re.sub(r"[^a-z ]", " ", (b or "").lower()).split())
    if fa != fb:
        return 0.0      # nunca mezclar equipos femeniles con varoniles
    na, nb = norm(a), norm(b)
    if na == nb:
        return 1.0
    ta, tb = set(na.split()), set(nb.split())
    jac = len(ta & tb) / max(1, len(ta | tb))
    seq = difflib.SequenceMatcher(None, na, nb).ratio()
    contain = 0.9 if (na in nb or nb in na) and min(len(na), len(nb)) >= 4 else 0
    return max(jac, seq, contain)


def match_pair(home, away, candidates):
    """candidates: lista de (id, home, away). Devuelve el id con mejor similitud (>=0.55 en ambos)."""
    best, score = None, 0
    for gid, h, a in candidates:
        sh, sa = similarity(home, h), similarity(away, a)
        if min(sh, sa) >= 0.55 and sh + sa > score:
            best, score = gid, sh + sa
    return best
