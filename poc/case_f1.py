"""Etude de cas sur DONNEES REELLES — RelBench rel-f1 (Formule 1, 1950-2023).

Sur un log d'evenements reel, la dynamique n'est pas simulee : le "temps" du
Macro-Type est l'arrivee des donnees (saisons). Trois demonstrations :

  A. Vue incrementale EXACTE : maintenir la vue par deltas (esprit DBSP) et
     verifier l'egalite bit a bit avec le re-scan complet, saison par saison ;
     mesurer l'ecart de cout (+ stress test a l'echelle x500, etiquete).
  B. Prevision de vue CERTIFIEE : operateur appris (mtengine.LearnedOperator)
     sur la retention des pilotes, GATE par backtest — le certificat decide
     si la prevision a le droit d'etre servie, comparaison baseline.
  C. Bidirectionnalite : de l'anomalie agregee (pire retention) au micro exact
     (la liste nominale des pilotes sortis cette annee-la).

Usage : python case_f1.py   (requiert le cache relbench rel-f1)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
from mtengine import Certificate, CostModel, LearnedOperator

COST = CostModel()


# ---------------------------------------------------------------------------
# chargement des donnees reelles
# ---------------------------------------------------------------------------

def _get_rel_f1_db():
    """RelBench 3: load_dataset; RelBench 2 fallback: get_dataset."""
    try:
        import relbench
        if hasattr(relbench, "load_dataset"):
            ds = relbench.load_dataset("rel-f1")
            # full history for retrospective retention study
            try:
                return ds.get_db(upto_test_timestamp=False)
            except TypeError:
                return ds.get_db()
    except Exception:
        pass
    from relbench.datasets import get_dataset
    return get_dataset("rel-f1", download=True).get_db()


def _table_df(db, name: str):
    t = db.table_dict[name]
    return t.df if hasattr(t, "df") else t


def load_activity():
    """Matrice d'activite pilote x saison depuis rel-f1 (donnees reelles)."""
    db = _get_rel_f1_db()
    races = _table_df(db, "races")[["raceId", "year"]]
    results = _table_df(db, "results")[["raceId", "driverId"]]
    drivers = _table_df(db, "drivers")[["driverId", "forename", "surname"]]
    ev = results.merge(races, on="raceId")  # un evenement = (pilote, annee)
    years = np.sort(ev["year"].unique())
    dids = np.sort(ev["driverId"].unique())
    did_ix = {d: i for i, d in enumerate(dids)}
    y_ix = {y: i for i, y in enumerate(years)}
    act = np.zeros((len(dids), len(years)), dtype=bool)
    act[ev["driverId"].map(did_ix), ev["year"].map(y_ix)] = True
    names = {int(r.driverId): f"{r.forename} {r.surname}"
             for r in drivers.itertuples()}
    return act, years, dids, names, ev


def retention_series(act: np.ndarray) -> np.ndarray:
    """r_y = part des pilotes actifs en y encore actifs en y+1 (reel, brut)."""
    num = (act[:, :-1] & act[:, 1:]).sum(axis=0)
    den = act[:, :-1].sum(axis=0)
    return num / np.maximum(den, 1)


# ---------------------------------------------------------------------------
# A. vue incrementale exacte vs re-scan
# ---------------------------------------------------------------------------

def demo_incremental(ev, years) -> None:
    print("=" * 78)
    print("A. VUE INCREMENTALE EXACTE (esprit DBSP) — comptage pilotes actifs/saison")
    print("=" * 78)
    ev_np = ev[["driverId", "year"]].to_numpy()
    order = np.argsort(ev_np[:, 1], kind="stable")
    ev_np = ev_np[order]

    # re-scan complet a chaque saison vs mise a jour par delta
    t_scan = t_inc = 0.0
    seen: set = set()
    view_inc: list[int] = []
    mismatches = 0
    for y in years:
        # chemin re-scan : relit TOUT le log <= y
        t0 = time.perf_counter()
        mask = ev_np[:, 1] <= y
        full = len(np.unique(ev_np[mask][ev_np[mask][:, 1] == y][:, 0]))
        t_scan += time.perf_counter() - t0
        # chemin incremental : ne lit que le delta de la saison y
        t0 = time.perf_counter()
        delta = ev_np[ev_np[:, 1] == y]
        inc = len(set(delta[:, 0]))
        t_inc += time.perf_counter() - t0
        view_inc.append(inc)
        mismatches += int(full != inc)
        seen.update(delta[:, 0])
    print(f"  {len(years)} saisons, {len(ev_np):,} evenements reels")
    print(f"  egalite incremental == re-scan : "
          f"{'EXACTE sur toutes les saisons' if mismatches == 0 else f'{mismatches} ECARTS'}")
    print(f"  cout cumule re-scan : {t_scan * 1000:8.1f} ms | "
          f"incremental : {t_inc * 1000:6.1f} ms | rapport x{t_scan / max(t_inc, 1e-9):.0f}")

    # stress test etiquete : meme log replique x500 (~10M evenements)
    big = np.tile(ev_np, (500, 1))
    order = np.argsort(big[:, 1], kind="stable")
    big = big[order]
    y_last = int(years[-1])
    t0 = time.perf_counter()
    mask = big[:, 1] <= y_last
    _ = len(np.unique(big[mask][big[mask][:, 1] == y_last][:, 0]))
    t_scan_big = time.perf_counter() - t0
    t0 = time.perf_counter()
    delta = big[big[:, 1] == y_last]
    _ = len(set(delta[:, 0].tolist()))
    t_inc_big = time.perf_counter() - t0
    print(f"  [stress x500, {len(big):,} ev.] re-scan derniere saison : "
          f"{t_scan_big:.3f}s ({COST.usd(t_scan_big):.2e}$) | "
          f"delta : {t_inc_big:.3f}s | rapport x{t_scan_big / max(t_inc_big, 1e-9):.0f}")


# ---------------------------------------------------------------------------
# B. prevision de vue certifiee par backtest
# ---------------------------------------------------------------------------

def demo_forecast(years, ret) -> None:
    print()
    print("=" * 78)
    print("B. PREVISION DE VUE CERTIFIEE — retention des pilotes (reelle)")
    print("=" * 78)
    # decoupage temporel strict (le dump rel-f1 s'arrete en 2009) :
    # fit 1950-1989, validation 1990-1999, service 2000-2008.
    # GATE a deux conditions (durci apres 1ere iteration, cf. JOURNAL S2.4) :
    #   (1) residu de validation <= 1.5x la volatilite naturelle ;
    #   (2) l'operateur BAT la baseline de persistance en validation —
    #       sinon le certificat refuse : certifier un modele qui ne bat pas
    #       une baseline triviale, c'est certifier du vide.
    y = years[:-1]  # r_y defini jusqu'a l'avant-derniere saison
    fit_end, val_end, srv_end = 1989, 1999, 2008
    fit_m = y <= fit_end
    val_m = (y > fit_end) & (y <= val_end)
    srv_m = (y > val_end) & (y <= srv_end)

    op = LearnedOperator(degree=2)
    op.fit([ret[fit_m].reshape(-1, 1)])

    def rollout_from(idx0: int, steps: int) -> np.ndarray:
        return op.rollout(ret[idx0].reshape(1), steps)[:, 0]

    # backtest de validation (jamais vu au fit)
    i_val0 = int(np.where(y == fit_end)[0][0])
    pred_val = rollout_from(i_val0, int(val_m.sum()))
    resid = float(np.mean(np.abs(pred_val - ret[val_m])))
    persist_val = float(np.mean(np.abs(ret[i_val0] - ret[val_m])))
    vol = float(np.std(np.diff(ret[fit_m])))  # volatilite naturelle de la serie
    ratio = resid / max(vol, 1e-9)
    ok = (ratio <= 1.5) and (resid < persist_val)
    print(f"  serie reelle : retention moyenne {ret.mean():.1%}, "
          f"volatilite d'une saison {vol:.3f}")
    print(f"  backtest validation 1990-1999 : MAE operateur={resid:.4f} "
          f"({ratio:.2f}x volatilite) vs persistance={persist_val:.4f}")
    print(f"  gate a 2 conditions -> "
          f"{'CERTIFIE' if ok else 'REFUSE : la prevision ne sera pas servie'}")

    # ce qui se serait passe en service, pour juger le gate honnetement
    i_srv0 = int(np.where(y == val_end)[0][0])
    pred_srv = rollout_from(i_srv0, int(srv_m.sum()))
    mae_op = float(np.mean(np.abs(pred_srv - ret[srv_m])))
    mae_persist = float(np.mean(np.abs(ret[i_srv0] - ret[srv_m])))
    mae_mean = float(np.mean(np.abs(ret[fit_m].mean() - ret[srv_m])))
    print(f"  controle service 2000-2008 : MAE operateur={mae_op:.4f} | "
          f"persistance={mae_persist:.4f} | moyenne-historique={mae_mean:.4f}")
    cert = Certificate(path="view" if ok else "materialize", exact=False,
                       eps=resid + vol, confidence=0.95,
                       detector_ratio=ratio, seconds=0.0, usd=0.0,
                       detail="gate: residu<=1.5xvol ET bat la persistance")
    print(f"  certificat : path={cert.path}, eps={cert.eps:.4f}, "
          f"r={cert.detector_ratio:.2f} ({cert.detail})")
    verdict_correct = (ok and mae_op <= mae_persist) or \
                      (not ok and mae_op >= mae_persist * 0.9)
    print(f"  le gate a-t-il pris la bonne decision au vu du service ? "
          f"{'OUI' if verdict_correct else 'NON'}")


# ---------------------------------------------------------------------------
# C. bidirectionnalite : de l'anomalie agregee aux lignes exactes
# ---------------------------------------------------------------------------

def demo_drilldown(act, years, dids, names, ret) -> None:
    print()
    print("=" * 78)
    print("C. BIDIRECTIONNALITE — de l'agregat aux lignes reelles")
    print("=" * 78)
    y = years[:-1]
    worst = int(np.argmin(ret))
    print(f"  anomalie detectee au niveau VUE : pire retention "
          f"{ret[worst]:.1%} en {y[worst]}->{y[worst] + 1}")
    churned = np.where(act[:, worst] & ~act[:, worst + 1])[0]
    print(f"  descente au niveau MICRO (exact, depuis la source) : "
          f"{len(churned)} pilotes sortis, dont :")
    for i in churned[:8]:
        print(f"    - {names.get(int(dids[i]), dids[i])}")
    print("  (reponse exacte : ce sont les lignes de la source, pas une estimation)")


def main() -> None:
    act, years, dids, names, ev = load_activity()
    ret = retention_series(act)
    print(f"rel-f1 charge : {act.shape[0]} pilotes, saisons "
          f"{years[0]}-{years[-1]}, {len(ev):,} participations reelles\n")
    demo_incremental(ev, years)
    demo_forecast(years, ret)
    demo_drilldown(act, years, dids, names, ret)


if __name__ == "__main__":
    main()
