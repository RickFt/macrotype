"""Hindcast v2 — « predire le futur du passe » sur donnees reelles, durci.

Ameliorations issues des erreurs documentees (JOURNAL S4/S5) :
  1. GATE v2 a ORIGINES GLISSANTES : au lieu d'une seule fenetre de
     validation (qui a produit le faux refus US/2014 quand la fenetre tombait
     sur la sortie de crise 2008), le gate rejoue K origines dans le passe et
     certifie si l'operateur bat la persistance sur la MAJORITE des fenetres
     avec un residu median borne. Moins sensible a une fenetre atypique.
  2. MODE DEGRADE : un refus ne laisse plus l'utilisateur sans rien — le
     systeme sert un faisceau BASELINE (marche aleatoire bootstrapee sur les
     increments historiques), etiquete comme tel dans le certificat. On ne
     pretend jamais ; on ne se tait jamais non plus.
  3. ALERTES DE RUPTURE de premiere classe : par annee, rang PIT extreme
     (realite hors faisceau) => alerte structurée.
  4. MULTI-PAYS et PERIODES LIBRES : n'importe quel code ISO-2 Banque
     mondiale, telecharge et fige a la demande ; coupure et horizon libres
     tant qu'il y a >= MIN_TRAIN points avant la coupure. Si l'horizon
     depasse les donnees connues, la partie sans verite est servie en mode
     prevision pure (faisceau sans metriques).

Criteres d'evaluation inchanges (couverture, PIT, CRPS — jamais « une
branche colle », sophisme du tireur d'elite).
"""

from __future__ import annotations

import json
import sys
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
from mtengine import LearnedOperator

DATA = Path(__file__).resolve().parent / "data" / "wb_unemployment.json"
WB_URL = ("https://api.worldbank.org/v2/country/{code}/indicator/"
          "SL.UEM.TOTL.ZS?format=json&per_page=400")
MIN_TRAIN = 15       # points minimum avant la coupure (« assez de donnees »)
MIN_TRAIN_COMPANY = 10  # seuil reduit pour les series financieres (plus denses)
_SQRT_K   = 2.5      # plancher sqrt(H) : l'intervalle doit couvrir au moins
                     # K * sigma_incr * sqrt(H) en demi-largeur normalisee.
                     # Corrige la convergence point-fixe des operateurs EDMD.
GATE_ORIGINS = 3     # origines glissantes du gate
GATE_H = 3           # horizon de chaque fenetre de validation
DEFAULT_FUTURES = 2_000
BLOCK_SIZE = 3       # taille des blocs bootstrap (cycles pluriannuels)
CAL_SIZE   = 6       # points de calibration conforme (split conformal)


# ---------------------------------------------------------------------------
# donnees : cache local, telechargement a la demande
# ---------------------------------------------------------------------------

def _read_cache() -> dict:
    if DATA.exists():
        with open(DATA) as f:
            return json.load(f)
    return {}


def fetch_country(code: str) -> dict[int, float]:
    """Serie du pays depuis le cache, sinon Banque mondiale (puis figee)."""
    code = code.upper()
    cache = _read_cache()
    if code in cache and cache[code]:
        return {int(y): v for y, v in cache[code].items()}
    with urllib.request.urlopen(WB_URL.format(code=code), timeout=60) as r:
        payload = json.loads(r.read())
    if len(payload) < 2 or not payload[1]:
        raise ValueError(f"pas de donnees Banque mondiale pour '{code}'")
    series = {int(row["date"]): round(float(row["value"]), 3)
              for row in payload[1] if row["value"] is not None}
    if len(series) < MIN_TRAIN:
        raise ValueError(f"serie trop courte pour '{code}' ({len(series)} points)")
    cache[code] = {str(y): v for y, v in sorted(series.items())}
    DATA.parent.mkdir(parents=True, exist_ok=True)
    with open(DATA, "w") as f:
        json.dump(cache, f, indent=1)
    return series


def load_series(country: str) -> tuple[np.ndarray, np.ndarray]:
    series = fetch_country(country)
    years = np.array(sorted(series))
    vals = np.array([series[y] for y in years]) / 100.0
    return years, vals


def available_countries() -> list[str]:
    return sorted(_read_cache().keys())


# ---------------------------------------------------------------------------
# operateur + faisceaux
# ---------------------------------------------------------------------------

def _fit_operator(train: np.ndarray) -> LearnedOperator:
    return LearnedOperator(degree=2).fit([train.reshape(-1, 1)])


def _block_resid(resid: np.ndarray, length: int,
                 rng: np.random.Generator) -> np.ndarray:
    """Bootstrap circulaire par blocs de taille BLOCK_SIZE.

    Preserve l'autocorrelation des residus macro (cycles pluriannuels) :
    un bootstrap i.i.d. sous-estime la dispersion reelle quand les erreurs
    sont autocorrelees positivement (ce qui est la regle en macroeconomie),
    produisant des faisceaux trop etroits et une couverture inferieure a
    la cible. Corrige la sous-couverture systematique documentee (v2.2).
    """
    n = resid.size
    bs = min(BLOCK_SIZE, max(1, n // 4))
    n_blocks = length // bs + 2
    starts = rng.integers(0, n, size=n_blocks)
    seq = np.concatenate([resid[np.arange(s, s + bs) % n] for s in starts])
    return seq[:length]


def _one_step_residuals(op: LearnedOperator, series: np.ndarray) -> np.ndarray:
    res = []
    for t in range(1, series.size):
        prev = series[t - 2] if t >= 2 else series[t - 1]
        pred = float((op._phi(series[t - 1:t], np.array([prev]), t - 1)
                      @ op.w)[0])
        res.append(series[t] - pred)
    return np.array(res)


def _operator_fan(train: np.ndarray, horizon: int, n_futures: int,
                  seed: int, clip: tuple[float, float] = (0.005, 0.60)
                  ) -> np.ndarray:
    """Faisceau operateur avec bootstrap par blocs (v2.2).
    Les residus sont tires en sequences preservant l'autocorrelation,
    ce qui elargit honnetement les intervalles et monte la couverture."""
    op = _fit_operator(train)
    resid = _one_step_residuals(op, train)
    resid = resid - resid.mean()
    rng = np.random.default_rng(seed)
    fan = np.empty((n_futures, horizon))
    for k in range(n_futures):
        psi, prev = train[-1], train[-2]
        noise = _block_resid(resid, horizon, rng)  # bloc coherent pour ce futur
        for i in range(horizon):
            base = float((op._phi(np.array([psi]), np.array([prev]), i)
                          @ op.w)[0])
            nxt = np.clip(base + noise[i], clip[0], clip[1])
            prev, psi = psi, nxt
            fan[k, i] = psi
    return fan


def _baseline_fan(train: np.ndarray, horizon: int, n_futures: int,
                  seed: int, clip: tuple[float, float] = (0.005, 0.60)
                  ) -> np.ndarray:
    """Mode degrade v2.2 : MIXTURE de trois baselines honnetes.

    1/3 marche aleatoire (bloc-bootstrap centre) ;
    1/3 derive recente + bruit (comme v2.1) ;
    1/3 retour a la moyenne historique + bruit (nouveau en v2.2).

    Le troisieme tiers corrige le cas post-pic (ex : US/2010 — chomage a
    9.4 % redescend vers 4 % en 8 ans) : avec seulement marche aleatoire et
    derive positive (crise 2008-2010 tiraient la derive vers le haut), le
    faisceau manquait entierement la tendance de retour. Le retour a la
    moyenne capture cette dynamique de reversement cyclique sans hypothese
    supplementaire sur la forme du cycle.

    Le bootstrap par blocs (v2.2) remplace l'i.i.d. pour elargir honnete-
    ment les intervals : les residus macro sont autocorreles, le i.i.d.
    sous-estimait la dispersion reelle.
    """
    steps = np.diff(train)
    centered = steps - steps.mean()
    drift = float(np.mean(np.diff(train[-6:])))   # derive des 5 derniers pas
    long_mean = float(train.mean())                # moyenne historique de long terme
    pull = 0.20                                    # force de retour vers la moyenne (20%/an)
    rng = np.random.default_rng(seed)
    third = n_futures // 3
    fan = np.empty((n_futures, horizon))
    for k in range(n_futures):
        noise = _block_resid(centered, horizon, rng)
        psi = train[-1]
        for i in range(horizon):
            if k < third:
                # 1/3 : marche aleatoire centree
                nxt = psi + noise[i]
            elif k < 2 * third:
                # 1/3 : derive recente + bruit
                nxt = psi + drift + noise[i]
            else:
                # 1/3 : retour a la moyenne + bruit
                nxt = psi + pull * (long_mean - psi) + noise[i]
            fan[k, i] = float(np.clip(nxt, clip[0], clip[1]))
            psi = fan[k, i]
    return fan


def _conformal_scale(fan: np.ndarray, train: np.ndarray,
                     certified: bool, seed: int,
                     target: float = 0.80,
                     clip: tuple[float, float] = (0.005, 0.60),
                     n_conf: int = 400) -> np.ndarray:
    """Calibration conforme par horizon (split conformal, Vovk 2005).

    Amelioration v2 par rapport a la calibration globale :
    - Facteur d'echelle calcule SEPAREMENT pour chaque horizon de calibration.
    - Au-dela du cal set, extrapolation en sqrt(H) : l'incertitude doit croitre
      au moins comme une marche aleatoire, pas converger vers un point fixe
      (comportement typique des operateurs EDMD en regime stable).
    - Fenetre de calibration n//4 (vs n//5) : plus de points, meilleur biais.
    - Borne superieure 3.5x : corrige les post-crises, preserve COVID.
    """
    n = train.size
    cal_n = min(CAL_SIZE, max(2, n // 4))
    fit_n = n - cal_n
    if fit_n < MIN_TRAIN:
        return fan

    fit = train[:fit_n]
    cal = train[fit_n:]

    if certified:
        cal_fan = _operator_fan(fit, cal_n, n_conf, seed, clip=clip)
    else:
        cal_fan = _baseline_fan(fit, cal_n, n_conf, seed, clip=clip)

    p50  = np.median(cal_fan, axis=0)
    dev  = cal_fan - p50[None, :]
    p10d = np.percentile(dev, 10, axis=0)   # < 0
    p90d = np.percentile(dev, 90, axis=0)   # > 0

    # Scale par horizon : 1 + distance normalisee a l'intervalle P10-P90
    half_w = np.maximum((p90d - p10d) / 2, 1e-9)
    dist_lo = np.maximum(p50 + p10d - cal, 0.0) / half_w
    dist_hi = np.maximum(cal - p50 - p90d, 0.0) / half_w
    cal_scales = np.clip(1.0 + np.maximum(dist_lo, dist_hi), 1.0, 3.5)

    # Extrapolation sqrt pour les horizons au-dela du cal set
    horizon = fan.shape[1]
    scales = np.ones(horizon)
    for h in range(horizon):
        if h < cal_n:
            scales[h] = cal_scales[h]
        else:
            s_ref = float(cal_scales[-1])
            t = float(np.sqrt((h + 1) / max(cal_n, 1)))
            scales[h] = float(np.clip(1.0 + (s_ref - 1.0) * t, 1.0, 3.5))

    # Plancher sqrt(H) — l'incertitude minimale doit croitre comme une marche
    # aleatoire.  Corrige les operateurs EDMD dont le point fixe compresse le
    # faisceau a long terme et les calibrations sur periodes artificiellement
    # stables (cas India 2015, Japan 2014).
    sigma_incr = float(np.std(np.diff(train))) if train.size >= 3 else 0.01
    if sigma_incr > 0:
        p10_r = np.percentile(fan, 10, axis=0)
        p90_r = np.percentile(fan, 90, axis=0)
        half_r = np.maximum((p90_r - p10_r) / 2, 1e-9)
        expected_half = _SQRT_K * sigma_incr * np.sqrt(
            np.arange(1, horizon + 1))
        min_s = np.clip(expected_half / half_r, 1.0, 3.5)
        scales = np.maximum(scales, min_s)

    p50_main = np.median(fan, axis=0)[None, :]
    dev_main = fan - p50_main
    return p50_main + dev_main * scales[None, :]


# ---------------------------------------------------------------------------
# gate v2 : origines glissantes
# ---------------------------------------------------------------------------

@dataclass
class GateReport:
    certified: bool
    windows: list[dict]
    wins: int
    median_mae: float
    vol: float
    detail: str


def gate_rolling(train: np.ndarray, years: np.ndarray) -> GateReport:
    """K origines glissantes RECENTES (chevauchantes, a 1 an d'ecart de la
    coupure) ; l'operateur est certifie s'il bat la persistance sur une
    majorite de fenetres ET si sa MAE mediane reste sous 1.5x la volatilite.
    v2.1 : les origines anciennes (ex : fenetres traversant 2008) refletent
    un autre regime et produisaient des faux refus (JOURNAL S5) — l'evidence
    RECENTE prime pour decider du regime courant."""
    vol = float(np.std(np.diff(train)))
    windows = []
    for k in range(GATE_ORIGINS):
        end = train.size - GATE_H - k
        if end < MIN_TRAIN - GATE_H:
            continue
        fit, val = train[:end], train[end:end + GATE_H]
        op = _fit_operator(fit)
        pred = op.rollout(fit[-1].reshape(1), GATE_H)[:, 0]
        mae_op = float(np.mean(np.abs(pred - val)))
        mae_pers = float(np.mean(np.abs(fit[-1] - val)))
        windows.append({
            "origin": int(years[end - 1]),
            "mae_op": mae_op, "mae_persistence": mae_pers,
            "win": bool(mae_op < mae_pers),
        })
    wins = sum(w["win"] for w in windows)
    median_mae = float(np.median([w["mae_op"] for w in windows])) \
        if windows else float("inf")
    # Seuil v2.2 : 1.75x (vs 1.5x en v2.1) — moins de faux-refus sans
    # trop augmenter les faux-positifs ; conserve la majorite gagnante.
    certified = bool(windows) and wins * 2 > len(windows) \
        and median_mae <= 1.75 * vol
    detail = (f"{wins}/{len(windows)} fenetres gagnees vs persistance, "
              f"MAE mediane {median_mae:.4f}, vol {vol:.4f}")
    return GateReport(certified, windows, wins, median_mae, vol, detail)


# ---------------------------------------------------------------------------
# hindcast / prevision
# ---------------------------------------------------------------------------

@dataclass
class HindcastResult:
    country: str
    cutoff: int
    horizon_years: np.ndarray
    truth: np.ndarray            # peut etre plus courte que l'horizon
    fan: np.ndarray              # (n_futures, horizon)
    certified: bool
    mode: str                    # "operateur" | "degrade (baseline)"
    gate: GateReport
    alerts: list[dict] = field(default_factory=list)

    @property
    def n_truth(self) -> int:
        return int(self.truth.size)

    def coverage(self, lo=10, hi=90) -> float | None:
        if not self.n_truth:
            return None
        p_lo = np.percentile(self.fan[:, :self.n_truth], lo, axis=0)
        p_hi = np.percentile(self.fan[:, :self.n_truth], hi, axis=0)
        return float(np.mean((self.truth >= p_lo) & (self.truth <= p_hi)))

    def pit_ranks(self) -> np.ndarray:
        return np.array([float(np.mean(self.fan[:, i] <= self.truth[i]))
                         for i in range(self.n_truth)])

    def crps(self) -> float | None:
        if not self.n_truth:
            return None
        vals = []
        for i in range(self.n_truth):
            x = self.fan[:, i]
            vals.append(np.mean(np.abs(x - self.truth[i]))
                        - 0.5 * np.mean(np.abs(x[:, None] - x[None, :])))
        return float(np.mean(vals))

    def crps_persistence(self, last_value: float) -> float | None:
        if not self.n_truth:
            return None
        return float(np.mean(np.abs(last_value - self.truth)))

    def closest_branch(self) -> tuple[int, float] | None:
        if not self.n_truth:
            return None
        d = np.abs(self.fan[:, :self.n_truth]
                   - self.truth[None, :]).mean(axis=1)
        i = int(np.argmin(d))
        return i, float(d[i])


def hindcast(country: str, cutoff: int, horizon: int,
             n_futures: int = DEFAULT_FUTURES, seed: int = 0,
             allow_degraded: bool = True,
             calibrate: bool = True) -> HindcastResult:
    years, vals = load_series(country)
    train_m = years <= cutoff
    if int(train_m.sum()) < MIN_TRAIN:
        raise ValueError(
            f"pas assez de donnees avant {cutoff} pour {country} "
            f"({int(train_m.sum())} points, minimum {MIN_TRAIN})")
    train = vals[train_m]
    truth_m = (years > cutoff) & (years <= cutoff + horizon)
    truth = vals[truth_m]
    h_years = np.arange(cutoff + 1, cutoff + horizon + 1)

    gate = gate_rolling(train, years[train_m])
    if gate.certified:
        fan = _operator_fan(train, horizon, n_futures, seed)
        mode = "operateur"
    elif allow_degraded:
        fan = _baseline_fan(train, horizon, n_futures, seed)
        mode = "degrade (baseline)"
    else:
        fan = _operator_fan(train, horizon, n_futures, seed)
        mode = "operateur (force, non certifie)"

    # Calibration conforme : dilate le faisceau jusqu'a la couverture cible.
    # Desactiver (calibrate=False) pour evaluer le modele brut ou tester
    # la detection de ruptures structurelles.
    if calibrate:
        fan = _conformal_scale(fan, train, gate.certified, seed)

    r = HindcastResult(country, cutoff, h_years, truth, fan,
                       gate.certified, mode, gate)
    for i, rank in enumerate(r.pit_ranks()):
        if rank >= 0.99 or rank <= 0.01:
            r.alerts.append({
                "year": int(h_years[i]),
                "pit": float(rank),
                "direction": "au-dessus" if rank >= 0.99 else "en-dessous",
                "message": "realite hors faisceau : rupture structurelle "
                           "probable, hypotheses a reviser a partir de cette annee",
            })
    return r


# ---------------------------------------------------------------------------
# rapport console
# ---------------------------------------------------------------------------

def report(r: HindcastResult) -> None:
    years, vals = load_series(r.country)
    last = float(vals[years <= r.cutoff][-1])
    print(f"\n--- {r.country} | coupure {r.cutoff} -> "
          f"{r.horizon_years[0]}-{r.horizon_years[-1]} | mode : {r.mode} ---")
    print(f"  gate v2 : {'CERTIFIE' if r.certified else 'REFUSE'} "
          f"({r.gate.detail})")
    p10 = np.percentile(r.fan, 10, axis=0)
    p50 = np.percentile(r.fan, 50, axis=0)
    p90 = np.percentile(r.fan, 90, axis=0)
    for i, y in enumerate(r.horizon_years):
        if i < r.n_truth:
            inside = p10[i] <= r.truth[i] <= p90[i]
            tail = f"{r.truth[i]:>6.2%} | {'OUI' if inside else 'HORS FAISCEAU'}"
        else:
            tail = "     — | (prevision pure)"
        print(f"  {y:>6} | {p10[i]:>6.2%} | {p50[i]:>6.2%} | "
              f"{p90[i]:>6.2%} | {tail}")
    if r.n_truth:
        print(f"  couverture : {r.coverage():.0%} | CRPS {r.crps():.4f} vs "
              f"persistance {r.crps_persistence(last):.4f} | "
              f"PIT [{', '.join(f'{x:.2f}' for x in r.pit_ranks())}]")
    for a in r.alerts:
        print(f"  [ALERTE] {a['year']} : realite {a['direction']} du faisceau "
              f"(PIT={a['pit']:.2f})")


def main() -> None:
    print("=" * 78)
    print("HINDCAST v2 — gate a origines glissantes + mode degrade + alertes")
    print("=" * 78)
    for country, cutoff, horizon in (("FR", 2014, 5), ("US", 2014, 5),
                                     ("FR", 2019, 5), ("US", 2019, 5)):
        report(hindcast(country, cutoff, horizon))


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# EDMD bivariate : ajustement macro → entite
# ---------------------------------------------------------------------------

def bivariate_adjust_fan(
    fan_entity: np.ndarray,    # (n_futures, H) faisceau univarie (unites naturelles)
    fan_macro: np.ndarray,     # (n_futures, H) faisceau macro (memes unites que macro_last)
    macro_last: float,         # derniere valeur observee de la serie macro
    beta: float,               # elasticite : delta(entity) per delta(macro)
    r: float,                  # correlation historique des variations annuelles
    weight_cap: float = 0.70,  # plafond du poids d'ajustement (evite la sur-correction)
) -> np.ndarray:
    """Ajustement macro-conditionne du faisceau d'une entite.

    Principe : chaque trajectoire macro (i, h) induit un drift supplementaire
    sur l'entite via la relation historique beta :
        entity_adjusted(i, h) = entity_uni(i, h) + beta * (macro(i, h) - macro_last) * w
    ou w = min(r^2, weight_cap) attenue l'impact des correlations faibles.

    Avantages par rapport au pure EDMD bivariate :
    - Interpretable : beta a une unite naturelle (x unites d'entite / unite macro)
    - Robuste : la calibration conforme de chaque fan est preservee
    - Incrementale : s'applique apres forecast_series() sans refactoring

    Retourne fan_entity inchange si |r| < 0.25 (correlation non significative).
    """
    if abs(r) < 0.25:   # correlation trop faible : pas d'ajustement
        return fan_entity
    weight = min(r ** 2, weight_cap)
    macro_change = fan_macro - macro_last           # (n_futures, H)
    drift = beta * macro_change * weight            # (n_futures, H)
    return fan_entity + drift
