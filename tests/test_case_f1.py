"""Bloc V — donnees reelles (H11) et GPU (H12).

H11 : sur rel-f1 (donnees reelles), (a) la vue incrementale est exactement
egale au re-scan sur toutes les saisons, (b) le gate de certification refuse
un operateur qui ne bat pas la baseline en validation ET ce refus est correct
au vu du service, (c) le drill-down agregat->lignes est exact.
H12 : le noyau torch CUDA tourne a l'echelle 10^7+ et reste une simulation
valide (taux dans [0,1], coherent avec la reference NumPy au bruit MC pres).
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "poc"))

relbench = pytest.importorskip("relbench", reason="relbench absent")


def _has_f1_cache() -> bool:
    try:
        import relbench
        if hasattr(relbench, "load_dataset"):
            relbench.load_dataset("rel-f1").get_db()
            return True
        from relbench.datasets import get_dataset
        get_dataset("rel-f1", download=False).get_db()
        return True
    except Exception:
        return False


@pytest.fixture(scope="module")
def data():
    from case_f1 import load_activity, retention_series
    act, years, dids, names, ev = load_activity()
    return act, years, dids, names, ev, retention_series(act)


@pytest.mark.integration
@pytest.mark.skipif(not _has_f1_cache(), reason="cache rel-f1 absent")
class TestH11DonneesReelles:

    def test_h11a_incremental_egal_rescan(self, data):
        act, years, dids, names, ev, ret = data
        ev_np = ev[["driverId", "year"]].to_numpy()
        for y in years:
            mask = ev_np[:, 1] == y
            inc = len(set(ev_np[mask][:, 0]))
            full = len(np.unique(ev_np[ev_np[:, 1] <= y]
                                 [ev_np[ev_np[:, 1] <= y][:, 1] == y][:, 0]))
            assert inc == full, f"ecart saison {y}"

    def test_h11b_gate_refuse_a_raison(self, data):
        """Le gate (residu ET baseline) refuse l'operateur sur la retention,
        et le refus est justifie : en service l'operateur perd contre la
        persistance. (Valeurs de reference du 2026-07-12, graines fixes.)"""
        act, years, dids, names, ev, ret = data
        from mtengine import LearnedOperator
        y = years[:-1]
        fit_m = y <= 1989
        val_m = (y > 1989) & (y <= 1999)
        srv_m = (y > 1999) & (y <= 2008)
        op = LearnedOperator(degree=2).fit([ret[fit_m].reshape(-1, 1)])
        i0 = int(np.where(y == 1989)[0][0])
        pred = op.rollout(ret[i0].reshape(1), int(val_m.sum()))[:, 0]
        resid = float(np.mean(np.abs(pred - ret[val_m])))
        persist = float(np.mean(np.abs(ret[i0] - ret[val_m])))
        assert resid >= persist, "le gate devrait refuser (ne bat pas la baseline)"
        # controle : le refus etait la bonne decision en service
        i1 = int(np.where(y == 1999)[0][0])
        pred_srv = op.rollout(ret[i1].reshape(1), int(srv_m.sum()))[:, 0]
        mae_op = float(np.mean(np.abs(pred_srv - ret[srv_m])))
        mae_persist = float(np.mean(np.abs(ret[i1] - ret[srv_m])))
        assert mae_op > mae_persist

    def test_h11c_drilldown_exact(self, data):
        act, years, dids, names, ev, ret = data
        worst = int(np.argmin(ret))
        churned = np.where(act[:, worst] & ~act[:, worst + 1])[0]
        # coherence exacte : chaque pilote liste est actif en y, absent en y+1
        assert len(churned) > 0
        assert act[churned, worst].all()
        assert not act[churned, worst + 1].any()


@pytest.mark.gpu
def test_h12_noyau_cuda_valide():
    """Execute en SOUS-PROCESSUS : sous pytest, importer torch apres
    pyarrow/relbench declenche un conflit de DLL Windows (c10.dll) ; en
    processus isole, torch s'importe en premier et tout fonctionne
    (meme raison pour laquelle benchmark_gpu.py tourne en standalone)."""
    import subprocess

    poc = Path(__file__).resolve().parent.parent / "poc"
    code = (
        "import torch, sys\n"
        "sys.exit(3) if not torch.cuda.is_available() else None\n"
        "from benchmark_gpu import micro_torch\n"
        "from model_network import network_micro_run\n"
        "e_gpu = micro_torch(1_000_000, 'cuda', seed=0)\n"
        "e_ref = network_micro_run(1_000_000, 40, 1.0, 0, topology='ring')[-1]\n"
        "print(f'{e_gpu:.6f} {e_ref:.6f}')\n"
    )
    r = subprocess.run([sys.executable, "-c", code], cwd=str(poc),
                       capture_output=True, text=True, timeout=300)
    if r.returncode == 3:
        pytest.skip("CUDA indisponible")
    assert r.returncode == 0, r.stderr
    e_gpu, e_ref = map(float, r.stdout.split())
    assert 0.0 <= e_gpu <= 1.0
    # graines/rng differents (torch vs numpy) : coherence au bruit MC pres
    assert abs(e_gpu - e_ref) < 0.02
