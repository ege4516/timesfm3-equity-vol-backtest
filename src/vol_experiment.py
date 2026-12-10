"""Pre-registered volatility decision experiment. Spec: docs/vol_experiment_plan.md.

Question: does zero-shot TimesFM 3.0 forecast 5-day realised (GKYZ) variance better than
information-matched HAR benchmarks across the S&P 100? The decision rule, the validity checks
and the model set are fixed in the plan document; this module only executes them.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import plotting
from .aggregation import aggregate
from .backtest import VARIANT_SPEC, make_windows, run_forecasts
from .data import DataError, build_features, load_raw, resolve_date_range
from .market_calendar import build_calendar
from .metrics import qlike
from .model import describe_device
from .pipeline import safe_name
from .report import FOOTER_NOTE, img, table, to_jsonable, write_html, write_json
from .stats_tests import panel_dm
from .vol_models import (
    ewma_forecast,
    har_forecast,
    implied_variance,
    lognormal_mean_square,
    recalibrate,
)

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
PREREG_FILE = ROOT / "docs" / "vol_experiment_plan.md"
UNIVERSE_FILE = Path(__file__).parent / "static" / "sp100_tickers.csv"

MODELS = ("timesfm_full", "timesfm_full_implied", "timesfm_uni", "har_xv_long", "har_xv", "har_x", "har",
          "har_x_long", "ewma")
PRIMARY = ("timesfm_full", "har_xv_long")
# (model a, model b, ticker set): "primary" = data rules passed and earnings available; "all" = data rules passed.
SECONDARY = (
    ("timesfm_full", "har_xv", "primary"),
    ("timesfm_full", "har_x_long", "primary"),
    ("timesfm_full", "har_x", "primary"),
    ("timesfm_full", "ewma", "primary"),
    ("timesfm_full_implied", "har_xv_long", "primary"),
    ("timesfm_uni", "har", "all"),
    ("timesfm_uni", "ewma", "all"),
    ("har_xv_long", "har_x_long", "primary"),
    ("har_xv_long", "har_xv", "primary"),
)
CRITERIA = {"max_ratio": 0.97, "alpha": 0.05, "min_win_share": 0.60}
VALIDITY = {"max_earnings_fail_share": 0.10, "benchmark_bias_low": 0.5, "benchmark_bias_high": 2.0}


@dataclass
class VolExperimentConfig:
    tickers: list[str]
    years: int = 10
    end: str | None = None
    context_len: int = 256
    horizon: int = 5
    step: int = 5
    variants: tuple[str, ...] = ("full", "uni")
    warmup: int = 20
    min_windows: int = 100
    max_zero_range: float = 0.02
    har_long: int = 1000
    n_mc: int = 20000
    seed: int = 42
    cache_dir: str = "data/cache"
    out_dir: str = "outputs/vol_experiment"
    fresh: bool = False
    pause_s: float = 0.5
    time_budget_s: float | None = None  # stop cleanly after this long; a rerun resumes


def load_universe(path: Path = UNIVERSE_FILE) -> pd.DataFrame:
    return pd.read_csv(path)


def prereg_sha256(path: Path = PREREG_FILE) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def origin_grid(reference: pd.DatetimeIndex, horizon: int, step: int) -> pd.DatetimeIndex:
    """Common origin dates: the reference calendar, aligned from the end, every `step` sessions."""
    last = len(reference) - 1 - horizon
    return reference[np.arange(last, -1, -step)[::-1]]


# --------------------------------------------------------------------------- per ticker


def process_ticker(ticker: str, cfg: VolExperimentConfig, forecaster, grid: pd.DatetimeIndex,
                   raw: dict, out: Path) -> dict:
    """Forecast every grid origin for one ticker; writes per_ticker/<T>.csv and .json."""
    L, H = cfg.context_len, cfg.horizon
    dq: dict = {}
    feats = build_features(raw, drop_spy=(ticker == "SPY"), report=dq, rv_estimator="gkyz")
    meta = {"ticker": ticker, "rows": dq["rows"], "start": dq["start"], "end": dq["end"],
            "zero_range_share": dq["zero_range_share"], "ohlc_fallback_days": dq["ohlc_fallback_days"]}
    if dq["zero_range_share"] > cfg.max_zero_range:
        return {**meta, "status": "excluded", "reason": f"zero-range days {dq['zero_range_share']:.1%} > "
                                                        f"{cfg.max_zero_range:.0%}"}

    cal_ext, earnings_ok = build_calendar(feats.index, ticker, H, cfg.cache_dir)
    cal = cal_ext.reindex(feats.index)
    positions = feats.index.get_indexer(grid)
    positions = positions[positions >= 0]
    try:
        windows = make_windows(feats, L, H, cfg.step, calendar=cal, origin_positions=positions)
    except ValueError as exc:
        return {**meta, "status": "excluded", "reason": f"too short ({exc})"}
    if windows.n < cfg.min_windows:
        return {**meta, "status": "excluded", "reason": f"{windows.n} windows < {cfg.min_windows}"}

    var = feats["var_gk"].to_numpy(dtype=float)
    cs = np.concatenate([[0.0], np.cumsum(var)])
    realized = cs[windows.target_end_positions + 1] - cs[windows.origins + 1]
    rv5_end = feats["rv5"].to_numpy(dtype=float)[windows.target_end_positions] ** 2
    identity_ok = bool(np.allclose(realized, rv5_end, rtol=1e-6, atol=1e-14))

    forecasts: dict[str, np.ndarray] = {}
    timing = {}
    for variant in cfg.variants:
        if VARIANT_SPEC[variant]["use_pf"] and not earnings_ok:
            continue  # a full_noearn forecast must never enter the timesfm_full pool
        ret_q, rv_q, seconds = run_forecasts(windows, forecaster, variant, cache_dir=out / "cache")
        timing[variant] = seconds
        if variant == "full":
            forecasts["timesfm_full"] = lognormal_mean_square(rv_q[:, -1])
            cum = aggregate(ret_q, "mc", n=cfg.n_mc, seed=cfg.seed)
            forecasts["timesfm_full_implied"] = implied_variance(cum[:, -1])
        elif variant == "uni":
            forecasts["timesfm_uni"] = lognormal_mean_square(rv_q[:, -1])

    origins = windows.origins
    forecasts["har"] = har_forecast(var, origins, L, H)
    forecasts["ewma"] = ewma_forecast(var, origins, L, H)
    if earnings_ok:
        events = cal["earnings"].to_numpy(dtype=float)
        vix = feats["vix"].to_numpy(dtype=float)
        forecasts["har_x"] = har_forecast(var, origins, L, H, events=events)
        forecasts["har_xv"] = har_forecast(var, origins, L, H, events=events, vix=vix)
        forecasts["har_x_long"] = har_forecast(var, origins, L, H, events=events, max_train=cfg.har_long)
        forecasts["har_xv_long"] = har_forecast(var, origins, L, H, events=events, vix=vix, max_train=cfg.har_long)

    frame = pd.DataFrame({
        "ticker": ticker,
        "origin": windows.origin_dates,
        "target_end": windows.dates[windows.target_end_positions],
        "origin_pos": origins,
        "known_at": windows.target_end_positions,
        "realized_var": realized,
        **{m: forecasts.get(m, np.full(windows.n, np.nan)) for m in MODELS},
    })
    meta.update({"status": "ok", "earnings_ok": bool(earnings_ok), "identity_ok": identity_ok,
                 "windows": int(windows.n), "first_origin": str(windows.origin_dates[0].date()),
                 "forecast_seconds": timing})
    per = out / "per_ticker"
    per.mkdir(parents=True, exist_ok=True)
    frame.to_csv(per / f"{safe_name(ticker)}.csv", index=False)
    write_json(per / f"{safe_name(ticker)}.json", meta)
    return meta


def _load_cached(ticker: str, out: Path) -> tuple[pd.DataFrame | None, dict | None]:
    per = out / "per_ticker"
    meta_path = per / f"{safe_name(ticker)}.json"
    if not meta_path.exists():
        return None, None
    try:  # an interrupted write leaves a broken file: treat it as not done
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        frame = None
        if meta.get("status") == "ok":
            frame = pd.read_csv(per / f"{safe_name(ticker)}.csv", parse_dates=["origin", "target_end"])
    except (ValueError, OSError, KeyError):
        return None, None
    return frame, meta


# --------------------------------------------------------------------------- analysis


def prepare(frame: pd.DataFrame, warmup: int, models: tuple[str, ...] = MODELS) -> pd.DataFrame:
    """Add leak-free recalibrated columns and the evaluation mask (window index >= warmup)."""
    frame = frame.sort_values("origin").reset_index(drop=True)
    frame["eval"] = np.arange(len(frame)) >= warmup
    for m in models:
        f = frame[m].to_numpy(dtype=float)
        if np.isfinite(f).all():
            frame[f"{m}__recal"], _ = recalibrate(f, frame["realized_var"].to_numpy(), frame["origin_pos"].to_numpy(),
                                                  frame["known_at"].to_numpy(), warmup)
        else:
            frame[f"{m}__recal"] = np.nan
    return frame


def loss_matrix(frames: dict[str, pd.DataFrame], model: str, tickers: list[str], kind: str = "qlike",
                recal: bool = True) -> pd.DataFrame:
    """origin date x ticker matrix of per-window losses on evaluation windows."""
    col = f"{model}__recal" if recal else model
    data = {}
    for t in tickers:
        f = frames[t]
        ev = f[f["eval"] & np.isfinite(f[col])]
        if ev.empty:
            continue
        rv, fc = ev["realized_var"].to_numpy(), ev[col].to_numpy()
        loss = qlike(rv, fc) if kind == "qlike" else (rv - fc) ** 2
        data[t] = pd.Series(loss, index=pd.DatetimeIndex(ev["origin"]))
    return pd.DataFrame(data).sort_index()


def win_share(la: pd.DataFrame, lb: pd.DataFrame) -> tuple[float, int, pd.Series]:
    a, b = la.align(lb, join="outer")
    mask = a.notna() & b.notna()
    ma, mb = a.where(mask).mean(), b.where(mask).mean()
    valid = mask.any()
    better = (ma < mb)[valid]
    ratio = (ma / mb)[valid]
    return (float(better.mean()) if len(better) else float("nan")), int(valid.sum()), ratio


def decide(primary: dict, share: float, validity: dict) -> dict:
    checks = {
        f"QLIKE ratio <= {CRITERIA['max_ratio']}": primary["ratio"] <= CRITERIA["max_ratio"] + 1e-12,
        f"one-sided p < {CRITERIA['alpha']}": primary["p_less"] < CRITERIA["alpha"],
        f"win share >= {CRITERIA['min_win_share']:.0%}": share >= CRITERIA["min_win_share"] - 1e-12,
    }
    valid = {
        f"earnings failures <= {VALIDITY['max_earnings_fail_share']:.0%}":
            validity["earnings_fail_share"] <= VALIDITY["max_earnings_fail_share"] + 1e-12,
        "realized-variance identity": bool(validity["identity_ok"]),
        f"{PRIMARY[1]} raw bias in [{VALIDITY['benchmark_bias_low']}, {VALIDITY['benchmark_bias_high']}]":
            VALIDITY["benchmark_bias_low"] <= validity["benchmark_bias"] <= VALIDITY["benchmark_bias_high"],
    }
    if not all(valid.values()):
        verdict = "GECERSIZ"
    elif all(checks.values()):
        verdict = "DEVAM"
    else:
        verdict = "DUR"
    return {"verdict": verdict, "criteria": {k: bool(v) for k, v in checks.items()},
            "validity": {k: bool(v) for k, v in valid.items()}}


def analyze(frames: dict[str, pd.DataFrame], metas: dict[str, dict], cfg: VolExperimentConfig,
            sectors: dict[str, str]) -> dict:
    frames = {t: prepare(f, cfg.warmup) for t, f in frames.items()}
    ok = sorted(t for t, m in metas.items() if m.get("status") == "ok")
    primary_set = [t for t in ok if metas[t].get("earnings_ok")]
    sets = {"primary": primary_set, "all": ok}
    earnings_fail_share = (len(ok) - len(primary_set)) / len(ok) if ok else float("nan")

    def pooled_bias(model: str, tickers: list[str]) -> float:
        f_sum = rv_sum = 0.0
        for t in tickers:
            ev = frames[t][frames[t]["eval"] & np.isfinite(frames[t][model])]
            f_sum += ev[model].sum()
            rv_sum += ev["realized_var"].sum()
        return f_sum / rv_sum if rv_sum > 0 else float("nan")

    losses = {}

    def L(model: str, set_name: str, kind: str = "qlike", recal: bool = True) -> pd.DataFrame:
        key = (model, set_name, kind, recal)
        if key not in losses:
            losses[key] = loss_matrix(frames, model, sets[set_name], kind, recal)
        return losses[key]

    a, b = PRIMARY
    primary = panel_dm(L(a, "primary"), L(b, "primary"))
    share, n_share, ticker_ratio = win_share(L(a, "primary"), L(b, "primary"))
    validity = {
        "earnings_fail_share": earnings_fail_share,
        "identity_ok": all(metas[t].get("identity_ok") for t in ok),
        "benchmark_bias": pooled_bias(b, primary_set),
    }
    decision = decide(primary, share, validity)

    comparisons = {}

    def add_row(name: str, ma: str, mb: str, set_name: str, kind: str = "qlike", recal: bool = True):
        res = panel_dm(L(ma, set_name, kind, recal), L(mb, set_name, kind, recal))
        ws, nt, _ = win_share(L(ma, set_name, kind, recal), L(mb, set_name, kind, recal))
        comparisons[name] = {"model_a": ma, "model_b": mb, "tickers": nt, "dates": res["dates"], "loss": kind,
                             "recalibrated": recal, "ratio": res["ratio"], "stat": res["stat"],
                             "p_one_sided": res["p_less"], "win_share": ws}

    add_row(f"PRIMARY {a} vs {b}", a, b, "primary")
    add_row(f"{a} vs {b} (raw)", a, b, "primary", recal=False)
    add_row(f"{a} vs {b} (MSE)", a, b, "primary", kind="mse")
    for ma, mb, set_name in SECONDARY:
        add_row(f"{ma} vs {mb}", ma, mb, set_name)

    models = {}
    for m in MODELS:
        set_name = "all" if m in ("timesfm_uni", "har", "ewma") else "primary"
        lm = L(m, set_name)
        if lm.empty:
            continue
        models[m] = {"ticker_set": set_name, "tickers": int(lm.shape[1]),
                     "qlike_recal": float(lm.mean(axis=1).mean()),
                     "qlike_raw": float(L(m, set_name, recal=False).mean(axis=1).mean()),
                     "raw_bias_mean_F_over_mean_RV": pooled_bias(m, sets[set_name])}

    sector_rows = {}
    for sector in sorted({sectors.get(t, "?") for t in primary_set}):
        ts = [t for t in primary_set if sectors.get(t, "?") == sector]
        la, lb = L(a, "primary")[[t for t in ts if t in L(a, "primary")]], L(b, "primary")[[t for t in ts if t in L(b, "primary")]]
        if la.empty or lb.empty:
            continue
        res = panel_dm(la, lb)
        ws, nt, _ = win_share(la, lb)
        sector_rows[sector] = {"tickers": nt, "ratio": res["ratio"], "p_one_sided": res["p_less"], "win_share": ws}

    per_ticker = {}
    for t in ok:
        row = {"sector": sectors.get(t, "?"), "earnings_ok": metas[t].get("earnings_ok"),
               "eval_windows": int(frames[t]["eval"].sum())}
        for m in MODELS:
            col = frames[t].loc[frames[t]["eval"], f"{m}__recal"]
            if np.isfinite(col).all() and len(col):
                row[f"qlike_{m}"] = float(qlike(frames[t].loc[frames[t]["eval"], "realized_var"], col).mean())
        if t in ticker_ratio.index:
            row[f"ratio_{a}_vs_{b}"] = float(ticker_ratio[t])
        per_ticker[t] = row

    pa, pb = L(a, "primary").align(L(b, "primary"), join="outer")
    tickers_per_date = (pa.notna() & pb.notna()).sum(axis=1)
    return {
        "decision": decision,
        "primary": {k: v for k, v in primary.items() if k != "diff_series"},
        "primary_win_share": share,
        "primary_win_tickers": n_share,
        "validity_values": validity,
        "comparisons": comparisons,
        "models": models,
        "sectors": sector_rows,
        "per_ticker": per_ticker,
        "counts": {"ok": len(ok), "primary": len(primary_set)},
        "_diff_series": primary["diff_series"],
        "_tickers_per_date": tickers_per_date,
        "_ticker_ratio": ticker_ratio,
    }


# --------------------------------------------------------------------------- orchestration


def run_experiment(cfg: VolExperimentConfig, forecaster, sectors: dict[str, str] | None = None) -> dict:
    sectors = sectors or {}
    out = Path(cfg.out_dir)
    (out / "per_ticker").mkdir(parents=True, exist_ok=True)
    if cfg.fresh:
        for p in (out / "per_ticker").glob("*"):
            p.unlink()
    start, end = resolve_date_range(cfg.years, cfg.end)
    sha = prereg_sha256()
    log.info("pre-registration sha256: %s", sha)

    frames, metas, failures = {}, {}, {}
    grid = None
    t0 = time.perf_counter()
    for i, ticker in enumerate(cfg.tickers):
        frame, meta = _load_cached(ticker, out)
        if meta is not None:
            metas[ticker] = meta
            if frame is not None:
                frames[ticker] = frame
            log.debug("[%d/%d] %s: cached (%s)", i + 1, len(cfg.tickers), ticker, meta.get("status"))
            continue
        if cfg.time_budget_s is not None and time.perf_counter() - t0 > cfg.time_budget_s:
            done = len(metas)
            print(f"PARTIAL: time budget reached, {done}/{len(cfg.tickers)} tickers done. "
                  "Run the same command again to continue.")
            return {"status": "partial", "done": done, "total": len(cfg.tickers)}
        try:
            raw = load_raw(ticker, start, end, cfg.cache_dir)
            if grid is None:
                grid = origin_grid(raw["spy"].index, cfg.horizon, cfg.step)
            meta = process_ticker(ticker, cfg, forecaster, grid, raw, out)
        except DataError as exc:  # transient: not cached, retried on the next run
            failures[ticker] = str(exc)
            log.error("[%d/%d] %s: download failed: %s", i + 1, len(cfg.tickers), ticker, exc)
            continue
        metas[ticker] = meta
        if meta["status"] == "ok":
            frames[ticker] = pd.read_csv(out / "per_ticker" / f"{safe_name(ticker)}.csv",
                                         parse_dates=["origin", "target_end"])
        else:
            write_json(out / "per_ticker" / f"{safe_name(ticker)}.json", meta)
        log.info("[%d/%d] %s: %s %s", i + 1, len(cfg.tickers), ticker, meta["status"], meta.get("reason", ""))
        time.sleep(cfg.pause_s)

    if not frames:
        raise DataError(f"no ticker could be processed: {failures}")
    result = analyze(frames, metas, cfg, sectors)
    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "preregistration": {"file": str(PREREG_FILE.relative_to(ROOT)), "sha256": sha},
        "config": dataclasses.asdict(cfg) | {"tickers": len(cfg.tickers)},
        "criteria": CRITERIA,
        "validity_rules": VALIDITY,
        "model": describe_device(forecaster),
        "excluded": {t: m.get("reason") for t, m in metas.items() if m.get("status") != "ok"},
        "download_failures": failures,
        **{k: v for k, v in result.items() if not k.startswith("_")},
    }
    write_outputs(out, summary, result)
    print(terminal_summary(summary))
    return summary


# --------------------------------------------------------------------------- outputs


def write_outputs(out: Path, summary: dict, result: dict) -> None:
    write_json(out / "summary.json", summary)
    pd.DataFrame(summary["comparisons"]).T.rename_axis("comparison").to_csv(out / "comparisons.csv")
    pd.DataFrame(summary["models"]).T.rename_axis("model").to_csv(out / "models.csv")
    pd.DataFrame(summary["per_ticker"]).T.rename_axis("ticker").to_csv(out / "tickers.csv")
    pd.DataFrame(summary["sectors"]).T.rename_axis("sector").to_csv(out / "sectors.csv")

    plots = {}
    if len(result["_ticker_ratio"]):
        plots["ratio"] = plotting.ratio_dotplot(
            result["_ticker_ratio"], out / "ratio_by_ticker.png", threshold=CRITERIA["max_ratio"],
            title="QLIKE ratio per ticker: TimesFM 3.0 (full) / HAR-XV (1000d), recalibrated")
    diff = result["_diff_series"]
    if len(diff):
        plots["cumulative"] = plotting.cumulative_diff_plot(
            diff, result["_tickers_per_date"].reindex(diff.index), out / "cumulative_loss_diff.png",
            title="Cumulative pooled QLIKE difference, TimesFM 3.0 (full) - HAR-XV 1000d (below 0 = TimesFM better)")
    vol_experiment_html(out, summary, plots)


def _fmt(v, f=".3f"):
    return "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else format(v, f)


def terminal_summary(s: dict) -> str:
    p, d = s["primary"], s["decision"]
    lines = [
        "=" * 78,
        f"Volatility decision experiment | {s['counts']['ok']} tickers passed data rules, "
        f"{s['counts']['primary']} in the primary set",
        f"pre-registration sha256: {s['preregistration']['sha256']}",
        "-" * 78,
        f"PRIMARY: {PRIMARY[0]} vs {PRIMARY[1]} (recalibrated QLIKE, {p['dates']} origin dates, "
        f"tickers/date median {p.get('tickers_per_date', {}).get('median')})",
        f"  pooled QLIKE ratio   {_fmt(p['ratio'], '.4f')}   (needs <= {CRITERIA['max_ratio']})",
        f"  one-sided p          {_fmt(p['p_less'], '.4f')}   (needs < {CRITERIA['alpha']}; NW lags {p.get('lags')})",
        f"  win share            {_fmt(s['primary_win_share'], '.1%')}   (needs >= {CRITERIA['min_win_share']:.0%}, "
        f"{s['primary_win_tickers']} tickers)",
        "Validity:",
    ]
    lines += [f"  [{'ok' if v else 'FAIL'}] {k}" for k, v in d["validity"].items()]
    lines.append("Criteria:")
    lines += [f"  [{'ok' if v else 'no'}] {k}" for k, v in d["criteria"].items()]
    lines += ["-" * 78, "Comparisons (ratio < 1 = first model better; p one-sided)"]
    for name, c in s["comparisons"].items():
        lines.append(f"  {name:38s} ratio {_fmt(c['ratio'], '.4f')}  p {_fmt(c['p_one_sided'], '.4f')}  "
                     f"win {_fmt(c['win_share'], '.0%')}  n={c['tickers']}")
    lines += ["Raw bias mean(F)/mean(RV):"]
    lines += [f"  {m:22s} {_fmt(v['raw_bias_mean_F_over_mean_RV'], '.3f')}" for m, v in s["models"].items()]
    lines += ["-" * 78, f"VERDICT: {d['verdict']}", "=" * 78]
    return "\n".join(lines)


def vol_experiment_html(out: Path, s: dict, plots: dict) -> Path:
    d, p = s["decision"], s["primary"]
    verdict_tr = {"DEVAM": "DEVAM: volatilite yönünde projeye devam etmeye değer.",
                  "DUR": "DUR: TimesFM ön kayıtlı kriterleri sağlamadı; proje metodoloji çalışması olarak kapatılır.",
                  "GECERSIZ": "GEÇERSİZ: geçerlilik kontrollerinden biri başarısız; hata düzeltilip yeniden çalıştırılmalı."}
    checks = pd.DataFrame(
        {"sonuç": ["geçti" if v else "kaldı" for v in list(d["validity"].values()) + list(d["criteria"].values())]},
        index=pd.Index(list(d["validity"]) + list(d["criteria"]), name="kontrol"))
    prim = pd.DataFrame({"değer": [p["ratio"], p["p_less"], s["primary_win_share"], p["dates"], p["stat"]]},
                        index=pd.Index(["havuzlanmış QLIKE oranı", "tek yönlü p", "kazanma oranı (hisse)",
                                        "origin tarihi sayısı", "DM istatistiği"], name="birincil"))
    sections = [
        ("Karar", f"<p><b>{verdict_tr[d['verdict']]}</b></p>" + table(checks)),
        ("Ön kayıt", f"<p>Kriterler deneyden önce <code>{s['preregistration']['file']}</code> dosyasında sabitlendi. "
                     f"SHA-256: <code>{s['preregistration']['sha256']}</code></p>"),
        ("Birincil karşılaştırma: TimesFM (full) ve HAR-XV (1000 gün)", table(prim, "{:.4f}")
         + (img(plots["ratio"]) if "ratio" in plots else "") + (img(plots["cumulative"]) if "cumulative" in plots else "")),
        ("Tüm karşılaştırmalar", "<p>Oran &lt; 1: ilk model daha iyi. p tek yönlüdür (ilk model daha iyi).</p>"
         + table(pd.DataFrame(s["comparisons"]).T.drop(columns=["model_a", "model_b"]))),
        ("Modeller", "<p>Ham ortalama(F)/ortalama(RV) oranı birim kontrolüdür; HAR için 1'e yakın olmalı.</p>"
         + table(pd.DataFrame(s["models"]).T)),
        ("Sektörler (betimleyici)", table(pd.DataFrame(s["sectors"]).T) if s["sectors"] else "<p>-</p>"),
        ("Hisseler", table(pd.DataFrame(s["per_ticker"]).T)),
        ("Dışarıda kalanlar", table(pd.DataFrame({"neden": list(s["excluded"].values()) + list(s["download_failures"].values())},
                                                 index=pd.Index(list(s["excluded"]) + list(s["download_failures"]), name="hisse")))
         if (s["excluded"] or s["download_failures"]) else "<p>Yok.</p>"),
    ]
    return write_html(out / "report.html", "Volatilite karar deneyi: TimesFM 3.0 ve HAR", sections, FOOTER_NOTE)
