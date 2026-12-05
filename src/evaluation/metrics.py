"""Spoločné hodnotenie všetkých modelov: ukladanie predikcií, MAE/RMSE s CI, blokový bootstrap,
Diebold–Mariano a porovnávacie tabuľky (po horizontoch, počasí a letiskách).

Predikcia = results/preds/preds_<model>_<split>[_s<seed>].npz s poľami y_true, y_pred, mask,
weather_cat [N, H, 6] a t0, H. Tabuľky -> results/tables/modely, obrázky -> results/figures/modely.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.data.config import NODES, load_config, path


# ========== ukladanie predikcií a metriky s CI
# Vyhodnotenie zo súborov preds_<model>_<variant>.npz (formát z dátového kontraktu).
#
# Kľúče: y_true, y_pred, mask, weather_cat [S, H, 6]; t0 [S]; voliteľne horizons [H].
# MAE/RMSE v minútach po horizontoch × kategóriách počasia × letiskách, s počtom testovacích
# hodín a 95 % bootstrap intervalom. Bootstrap je blokový po dňoch (deň podľa t0), aby
# rešpektoval autokoreláciu chýb v rámci dňa.
#
# Modul je nezávislý od modelov.

def save_predictions(file: Path, y_true, y_pred, mask, weather_cat, t0, horizons) -> None:
    np.savez_compressed(file, y_true=np.asarray(y_true, np.float32), y_pred=np.asarray(y_pred, np.float32),
                        mask=np.asarray(mask, np.uint8), weather_cat=np.asarray(weather_cat, np.int8),
                        t0=np.asarray(t0, np.int64), horizons=np.asarray(horizons, np.int64))


def load_predictions(files) -> dict:
    """Načíta jeden alebo viac npz (napr. 4 foldy) a spojí ich po osi S."""
    files = [files] if isinstance(files, (str, Path)) else list(files)
    parts = [dict(np.load(f)) for f in files]
    out = {k: np.concatenate([p[k] for p in parts]) for k in ("y_true", "y_pred", "mask", "weather_cat", "t0")}
    out["horizons"] = parts[0].get("horizons", np.array(load_config()["window"]["H"]))
    return out


def _boot(abs_e, sq_e, day, reps, rng, ci):
    """Blokový bootstrap po dňoch pre MAE a RMSE."""
    days, inv = np.unique(day, return_inverse=True)
    s_abs = np.bincount(inv, abs_e, len(days))
    s_sq = np.bincount(inv, sq_e, len(days))
    cnt = np.bincount(inv, minlength=len(days)).astype(float)
    w = rng.multinomial(len(days), np.full(len(days), 1 / len(days)), size=reps).astype(float)
    n = w @ cnt
    n[n == 0] = np.nan
    mae = (w @ s_abs) / n
    rmse = np.sqrt((w @ s_sq) / n)
    a = (1 - ci) / 2
    return np.nanquantile(mae, [a, 1 - a]), np.nanquantile(rmse, [a, 1 - a])


def metrics_table(p: dict, by=("horizon", "weather_cat"), reps: int | None = None, seed: int = 0) -> pd.DataFrame:
    """Tabuľka metrík zoskupená podľa `by` ⊆ {horizon, weather_cat, airport}."""
    cfg = load_config()
    reps = reps or cfg["eval"]["bootstrap_reps"]
    ci = cfg["eval"]["ci"]
    names = cfg["weather_categories"]
    rng = np.random.default_rng(seed)
    S, Hn, N = p["y_true"].shape
    hz = np.broadcast_to(np.asarray(p["horizons"])[None, :, None], (S, Hn, N))
    ap = np.broadcast_to(np.arange(N)[None, None, :], (S, Hn, N))
    day = np.broadcast_to((np.asarray(p["t0"]) // 24)[:, None, None], (S, Hn, N))
    m = p["mask"] > 0
    df = pd.DataFrame({
        "horizon": hz[m], "weather_cat": p["weather_cat"][m], "airport": ap[m], "day": day[m],
        "err": (p["y_pred"] - p["y_true"])[m],
    })
    df["abs"], df["sq"] = df["err"].abs(), df["err"] ** 2
    rows = []
    groups = df.groupby(list(by)) if by else [((), df)]
    for key, g in groups:
        key = key if isinstance(key, tuple) else (key,)
        (mae_lo, mae_hi), (rmse_lo, rmse_hi) = _boot(g["abs"].to_numpy(), g["sq"].to_numpy(), g["day"].to_numpy(),
                                                     reps, rng, ci)
        r = dict(zip(by, key))
        r.update(n=len(g), MAE=g["abs"].mean(), MAE_lo=mae_lo, MAE_hi=mae_hi,
                 RMSE=np.sqrt(g["sq"].mean()), RMSE_lo=rmse_lo, RMSE_hi=rmse_hi, bias=g["err"].mean())
        rows.append(r)
    out = pd.DataFrame(rows)
    if "weather_cat" in out:
        out["weather_cat"] = out["weather_cat"].map(dict(enumerate(names)))
    if "airport" in out:
        out["airport"] = out["airport"].map(dict(enumerate(NODES)))
    return out


# ========== párové porovnanie modelov: bootstrap, Diebold–Mariano
# Porovnanie modelov zo súborov preds_*.npz (osoba C, používa aj D).
#
# Nadväzuje na src/baselines/evaluate.py (A): formát súborov, MAE/RMSE + blokový bootstrap po dňoch.
# Tu pribúda to, čo treba na porovnanie DVOCH modelov:
#
#   * align(...)              – zarovná predikcie na spoločné t0 (rovnaké testovacie okná),
#   * paired_bootstrap(...)   – rozdiel MAE (A − B) s 95 % intervalom, blokový bootstrap po dňoch,
#                               párový (rovnaké dni pre oba modely); funguje aj na podmnožinách
#                               (kategória počasia, letisko), kde hodiny nie sú súvislé,
#   * diebold_mariano(...)    – DM test rovnakej presnosti na časovom rade rozdielov strát
#                               d_t = priemer cez platné letiská |e_A| − |e_B|; HAC (Newey–West)
#                               rozptyl a korekcia Harvey–Leybourne–Newbold (1997),
#   * compare_table(...)      – tabuľka metrík viacerých modelov naraz,
#   * pairwise_table(...)     – tabuľka dvojíc modelov: ΔMAE, CI, p (bootstrap), DM štatistika a p.
#
# Konvencia: záporné ΔMAE = model A je lepší ako model B.

CATS: list[str] = load_config()["weather_categories"]
KEYS = ("y_true", "y_pred", "mask", "weather_cat")


# ---------------------------------------------------------------------------
# načítanie a zarovnanie
# ---------------------------------------------------------------------------
def load(files_or_pred) -> dict:
    """Prijme dict (už načítané predikcie), cestu, alebo zoznam ciest (napr. 4 foldy)."""
    return files_or_pred if isinstance(files_or_pred, dict) else load_predictions(files_or_pred)


def average_seeds(files) -> dict:
    """Priemer predikcií z viacerých behov (seedov) toho istého modelu – rovnaké t0 sú podmienkou."""
    ps = [load(f) for f in files]
    out = dict(ps[0])
    for p in ps[1:]:
        assert np.array_equal(p["t0"], out["t0"]), "behy majú rôzne t0"
    out["y_pred"] = np.mean([p["y_pred"] for p in ps], axis=0)
    return out


def align(*preds: dict) -> list[dict]:
    """Ponechá iba spoločné t0; skontroluje, že y_true a maska sa zhodujú."""
    common = preds[0]["t0"]
    for p in preds[1:]:
        common = np.intersect1d(common, p["t0"])
    out = []
    for p in preds:
        idx = np.searchsorted(p["t0"], common) if np.all(np.diff(p["t0"]) > 0) else \
            np.array([np.flatnonzero(p["t0"] == t)[0] for t in common])
        q = {k: p[k][idx] for k in KEYS}
        q["t0"], q["horizons"] = common, p["horizons"]
        out.append(q)
    ref = out[0]
    for q in out[1:]:
        assert np.array_equal(q["mask"], ref["mask"]), "masky sa líšia – iné dáta/rozdelenie?"
        ok = ref["mask"] > 0
        assert np.allclose(q["y_true"][ok], ref["y_true"][ok], atol=1e-3), "y_true sa líši"
    return out


# ---------------------------------------------------------------------------
# výber podmnožiny buniek [S, H, 6]
# ---------------------------------------------------------------------------
def cell_mask(p: dict, horizon=None, weather_cat=None, airport=None, extra=None) -> np.ndarray:
    """Boolovská maska platných buniek podľa horizontu (h v hodinách), kategórie (int alebo názov),
    letiska (index alebo kód) a voliteľnej ďalšej masky [S, H, 6]."""
    m = p["mask"] > 0
    if horizon is not None:
        hz = np.asarray(p["horizons"])
        m = m & (hz == horizon)[None, :, None]
    if weather_cat is not None:
        cats = np.atleast_1d(weather_cat)
        cats = [CATS.index(c) if isinstance(c, str) else int(c) for c in cats]
        m = m & np.isin(p["weather_cat"], cats)
    if airport is not None:
        aps = np.atleast_1d(airport)
        aps = [NODES.index(a) if isinstance(a, str) else int(a) for a in aps]
        sel = np.zeros(len(NODES), bool)
        sel[aps] = True
        m = m & sel[None, None, :]
    if extra is not None:
        m = m & extra
    return m


def weather_at(p: dict, node, cats) -> np.ndarray:
    """Maska [S, H, 6]: na letisku `node` je v cieľovej hodine kategória z `cats` (pre všetky stĺpce).
    Príklad H4 (B): chyba SAN/LAX v hodinách, keď v SFO prší ->
        cell_mask(p, airport=["LAX","SAN"], extra=weather_at(p, "SFO", ["Dážď slabý","Dážď stredný/silný"]))"""
    j = NODES.index(node) if isinstance(node, str) else int(node)
    cats = [CATS.index(c) if isinstance(c, str) else int(c) for c in np.atleast_1d(cats)]
    hit = np.isin(p["weather_cat"][:, :, j], cats)                     # [S, H]
    return np.broadcast_to(hit[:, :, None], p["mask"].shape)


# ---------------------------------------------------------------------------
# párové testy
# ---------------------------------------------------------------------------
def _loss(e: np.ndarray, loss: str) -> np.ndarray:
    return np.abs(e) if loss == "abs" else e ** 2


def paired_bootstrap(pa: dict, pb: dict, sel: np.ndarray, reps: int | None = None, seed: int = 0,
                     loss: str = "abs") -> dict:
    """ΔMAE (alebo ΔMSE) = A − B na bunkách `sel`, blokový bootstrap po dňoch (dni podľa t0).
    p-hodnota: obojstranná, podiel replikácií na „druhej strane“ nuly × 2."""
    cfg = load_config()
    reps = reps or cfg["eval"]["bootstrap_reps"]
    ci = cfg["eval"]["ci"]
    la = _loss(pa["y_pred"] - pa["y_true"], loss)
    lb = _loss(pb["y_pred"] - pb["y_true"], loss)
    day = np.broadcast_to((pa["t0"] // 24)[:, None, None], sel.shape)[sel]
    d = (la - lb)[sel]
    n = d.size
    if n == 0:
        return dict(n=0, diff=np.nan, lo=np.nan, hi=np.nan, p_boot=np.nan)
    days, inv = np.unique(day, return_inverse=True)
    s = np.bincount(inv, d, len(days))
    c = np.bincount(inv, minlength=len(days)).astype(float)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(days), np.full(len(days), 1 / len(days)), size=reps).astype(float)
    cnt = w @ c
    cnt[cnt == 0] = np.nan
    bs = (w @ s) / cnt
    bs = bs[~np.isnan(bs)]
    a = (1 - ci) / 2
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return dict(n=int(n), n_days=len(days), diff=float(d.mean()), lo=float(np.quantile(bs, a)),
                hi=float(np.quantile(bs, 1 - a)), p_boot=float(min(p, 1.0)))


def diebold_mariano(pa: dict, pb: dict, sel: np.ndarray, h: int = 1, loss: str = "abs",
                    max_lag: int | None = None) -> dict:
    """DM test na rade d_t (t = t0), d_t = priemer rozdielu strát cez vybrané platné bunky v čase t.

    Hodiny bez vybranej bunky sa vynechajú (rad sa „zhustí“) – pri podmnožinách ako sneh je preto
    spoľahlivejší paired_bootstrap. Rozptyl priemeru: Newey–West s oneskorením
    max(h − 1, ⌊T^{1/3}⌋) (hodinové chyby sú autokorelované aj pri h = 1), korekcia HLN, t-rozdelenie
    s T − 1 stupňami voľnosti.
    """
    la = _loss(pa["y_pred"] - pa["y_true"], loss)
    lb = _loss(pb["y_pred"] - pb["y_true"], loss)
    S = sel.shape[0]
    num = ((la - lb) * sel).reshape(S, -1).sum(1)
    cnt = sel.reshape(S, -1).sum(1)
    ok = cnt > 0
    d = num[ok] / cnt[ok]
    T = d.size
    if T < 10:
        return dict(T=int(T), dm=np.nan, p_dm=np.nan, lag=0)
    lag = max_lag if max_lag is not None else max(h - 1, int(np.floor(T ** (1 / 3))))
    dc = d - d.mean()
    gamma0 = dc @ dc / T
    var = gamma0
    for k in range(1, lag + 1):
        gk = dc[k:] @ dc[:-k] / T
        var += 2 * (1 - k / (lag + 1)) * gk          # Bartlett váhy (Newey–West)
    if var <= 0:
        return dict(T=int(T), dm=np.nan, p_dm=np.nan, lag=lag)
    dm = d.mean() / np.sqrt(var / T)
    hln = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    dm_c = dm * hln
    p = 2 * stats.t.sf(abs(dm_c), df=T - 1)
    return dict(T=int(T), dm=float(dm_c), p_dm=float(p), lag=int(lag))


# ---------------------------------------------------------------------------
# tabuľky
# ---------------------------------------------------------------------------
def compare_table(models: dict, by=("horizon",), reps: int | None = None) -> pd.DataFrame:
    """metrics_table pre viac modelov naraz (po zarovnaní t0). models: {názov: dict | cesta | [cesty]}"""
    names = list(models)
    ps = align(*[load(models[k]) for k in names])
    rows = [metrics_table(p, by=by, reps=reps).assign(model=k) for k, p in zip(names, ps)]
    df = pd.concat(rows, ignore_index=True)
    return df[["model"] + [c for c in df.columns if c != "model"]]


def _groups(p: dict, by) -> list[tuple[dict, dict]]:
    """Kombinácie hodnôt pre `by` ⊆ {horizon, weather_cat, airport} -> (popis, kwargs pre cell_mask)."""
    levels = {"horizon": [int(h) for h in p["horizons"]],
              "weather_cat": list(range(len(CATS))),
              "airport": list(range(len(NODES)))}
    combos = [({}, {})]
    for b in by:
        combos = [({**lab, b: v}, {**kw, b: v}) for lab, kw in combos for v in levels[b]]
    return combos


def pairwise_table(models: dict, pairs=None, by=("horizon",), reps: int | None = None,
                   extra=None, loss: str = "abs") -> pd.DataFrame:
    """Párové porovnanie modelov. pairs: zoznam (A, B); predvolene všetky dvojice v poradí slovníka.
    Stĺpce: n, ΔMAE = A − B, 95 % CI (bootstrap), p_boot, DM, p_dm. Záporné ΔMAE = A je lepší."""
    names = list(models)
    ps = dict(zip(names, align(*[load(models[k]) for k in names])))
    pairs = pairs or [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    rows = []
    ref = ps[names[0]]
    for lab, kw in _groups(ref, by):
        sel = cell_mask(ref, extra=extra, **kw)
        if not sel.any():
            continue
        h = kw.get("horizon", 1)
        for a, b in pairs:
            bt = paired_bootstrap(ps[a], ps[b], sel, reps=reps, loss=loss)
            dm = diebold_mariano(ps[a], ps[b], sel, h=h, loss=loss)
            mae_a = _loss(ps[a]["y_pred"] - ps[a]["y_true"], loss)[sel].mean()
            mae_b = _loss(ps[b]["y_pred"] - ps[b]["y_true"], loss)[sel].mean()
            r = dict(lab)
            r.update(A=a, B=b, n=bt["n"], MAE_A=mae_a, MAE_B=mae_b, dMAE=bt["diff"], dMAE_lo=bt["lo"],
                     dMAE_hi=bt["hi"], p_boot=bt["p_boot"], DM=dm["dm"], p_dm=dm["p_dm"], T_dm=dm["T"])
            rows.append(r)
    out = pd.DataFrame(rows)
    if "weather_cat" in out:
        out["weather_cat"] = out["weather_cat"].map(dict(enumerate(CATS)))
    if "airport" in out:
        out["airport"] = out["airport"].map(dict(enumerate(NODES)))
    if loss != "abs":
        out = out.rename(columns={"MAE_A": "MSE_A", "MAE_B": "MSE_B", "dMAE": "dMSE",
                                  "dMAE_lo": "dMSE_lo", "dMAE_hi": "dMSE_hi"})
    return out


def tables_dir() -> Path:
    d = path("model_tables")
    d.mkdir(parents=True, exist_ok=True)
    return d


def figures_dir() -> Path:
    d = path("model_figures")
    d.mkdir(parents=True, exist_ok=True)
    return d

