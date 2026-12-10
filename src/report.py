"""summary.json, ASCII terminal summary and the self-contained HTML report."""

from __future__ import annotations

import base64
import html
import json
import math
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd


def to_jsonable(obj):
    """Recursively convert numpy/pandas objects; NaN and inf become null."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json(path: Path, obj) -> Path:
    path.write_text(json.dumps(to_jsonable(obj), indent=2), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- terminal


def _f(value, fmt: str = ".3f") -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "n/a"
    return format(value, fmt)


def _pct(value) -> str:
    return _f(value, ".1%")


def terminal_summary(summary: dict) -> str:
    """ASCII-only text (safe on cp1254/cp857 consoles)."""
    fc = summary["forecast"]
    da = fc["directional_accuracy"]
    lines = [
        "=" * 78,
        f"{summary['ticker']} | TimesFM 3.0 [{summary['variant']}] | {summary['n_windows']} windows | "
        f"{summary['period']['first_origin']} -> {summary['period']['last_target']}",
        f"model: {summary['model'].get('backend')} on {summary['model'].get('device')}"
        f" | horizon {summary['horizon']}d, context {summary['context_len']}d, step {summary['step']}d",
        "-" * 78,
        "Forecast quality (5-day cumulative log return)",
        f"  Directional accuracy    {_pct(da['accuracy'])}  (n={da['n']}; random 50.0%, "
        f"always-up {_pct(da['base_rate_up'])}, momentum {_pct(fc.get('momentum_accuracy'))})",
        f"  p10-p90 coverage        {_pct(fc['coverage_cum'])}  (target 80.0%)",
        f"  VaR exceedance (<p10)   {_pct(fc['var_exceedance_cum'])}  (target 10.0%)",
        f"  Pinball loss            {_f(fc['pinball_cum'], '.5f')}",
    ]
    tests = summary.get("tests", {})
    if tests:
        lines.append("Statistical tests (p-values)")
        for key, label in (
            ("da_vs_random", "DA > 50% (binomial)"),
            ("da_vs_base_rate", "DA > always-up (binomial)"),
            ("kupiec", "Kupiec POF (VaR p10)"),
            ("christoffersen_cc", "Christoffersen CC"),
        ):
            if key in tests:
                lines.append(f"  {label:26s} p = {_f(tests[key].get('p_value'), '.4f')}")
        for name, res in tests.get("dm_pinball", {}).items():
            lines.append(f"  DM pinball vs {name:12s} stat {_f(res.get('stat'), '+.2f')}  p = {_f(res.get('p_value'), '.4f')}"
                         "  (negative stat = TimesFM better)")

    conf = summary.get("conformal")
    if conf:
        lines.append("Conformal calibration (after warm-up)")
        lines.append(f"  coverage raw {_pct(conf['coverage_raw'])} -> conformal {_pct(conf['coverage_conformal'])}; "
                     f"VaR exceedance raw {_pct(conf['var_raw'])} -> conformal {_pct(conf['var_conformal'])}")

    vol = summary.get("volatility")
    if vol:
        lines.append("Volatility forecast (5-day realized variance, QLIKE lower is better)")
        for name, res in vol["models"].items():
            lines.append(f"  {name:18s} QLIKE {_f(res['qlike'], '.4f')}  MZ b {_f(res['mz_b'], '.2f')}  R2 {_f(res['mz_r2'], '.2f')}")

    strat = summary["strategies"]
    first = next(iter(strat.values()))
    lines += [
        "-" * 78,
        f"Strategies ({summary['execution']}, {summary['cost_bps']:g} bps/side, {first['start']} -> {first['end']})",
        f"  {'name':22s} {'CAGR':>8s} {'Vol':>7s} {'Sharpe':>7s} {'MaxDD':>7s} {'Expo':>6s} {'Trades':>7s}",
    ]
    for name, s in strat.items():
        lines.append(
            f"  {name:22s} {_pct(s['cagr']):>8s} {_pct(s['ann_vol']):>7s} {_f(s['sharpe'], '.2f'):>7s} "
            f"{_pct(s['max_drawdown']):>7s} {_pct(s['exposure']):>6s} {s['rebalances']:>7d}"
        )
    boot = summary.get("tests", {}).get("sharpe_diff_signal_vs_buy_hold")
    if boot:
        lines.append(f"  Sharpe(signal) - Sharpe(buy_hold) = {_f(boot['diff'], '+.2f')}  "
                     f"95% CI [{_f(boot['ci_low'], '+.2f')}, {_f(boot['ci_high'], '+.2f')}] (stationary bootstrap)")
    live = summary.get("live")
    if live:
        lines += [
            "-" * 78,
            f"Live forecast from close {live['origin']} ({_f(live['close'], ',.2f')}) to {live['dates'][-1]}:",
            f"  p10 {_f(live['price_p10'][-1], ',.2f')}  p50 {_f(live['price_p50'][-1], ',.2f')}  "
            f"p90 {_f(live['price_p90'][-1], ',.2f')}  | signal: {live['signal']}",
        ]
    lines += ["-" * 78, f"Outputs: {summary['out_dir']}", "=" * 78]
    return "\n".join(lines)


# --------------------------------------------------------------------------- HTML


def _img(path: Path) -> str:
    data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return f'<img src="data:image/png;base64,{data}" alt="{html.escape(Path(path).stem)}">'


def _table(df: pd.DataFrame, float_format: str = "{:.4f}") -> str:
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "n/a" if not np.isfinite(v) else float_format.format(v)
        return html.escape(str(v))

    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in [df.index.name or ""] + list(df.columns))
    rows = "".join(
        "<tr><th>" + html.escape(str(idx)) + "</th>" + "".join(f"<td>{fmt(v)}</td>" for v in row) + "</tr>"
        for idx, row in zip(df.index, df.itertuples(index=False))
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>"


_CSS = """
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:#191919;background:#f9f9f9;margin:0}
main{max-width:1180px;margin:0 auto;padding:32px 24px 64px}
h1{font-size:24px;margin:0 0 4px} h2{font-size:18px;margin:36px 0 8px;border-bottom:1px solid #e7e7e7;padding-bottom:6px}
p,li{line-height:1.55;color:#333} .muted{color:#666666;font-size:13px}
section{background:#fff;border:1px solid rgba(11,11,11,.10);border-radius:8px;padding:16px 20px;margin:16px 0}
img{max-width:100%;height:auto;display:block;margin:12px 0}
table{border-collapse:collapse;font-size:13px;margin:8px 0;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid #e7e7e7;padding:4px 10px;text-align:right} th:first-child{text-align:left}
thead th{color:#666666;font-weight:600}
.note{background:#fff8e6;border:1px solid #f2d48a;border-radius:8px;padding:10px 14px;font-size:13px}
"""


def write_html(path: Path, title: str, sections: list[tuple[str, str]], footer_note: str) -> Path:
    """sections: (heading, inner HTML). Images are embedded, so the file stands alone."""
    body = "".join(f"<section><h2>{html.escape(h)}</h2>{inner}</section>" for h, inner in sections)
    doc = (
        "<!DOCTYPE html><html lang='tr'><head><meta charset='utf-8'>"
        f"<meta name='viewport' content='width=device-width,initial-scale=1'><title>{html.escape(title)}</title>"
        f"<style>{_CSS}</style></head><body><main><h1>{html.escape(title)}</h1>"
        f"<p class='muted'>Oluşturulma: {datetime.now():%Y-%m-%d %H:%M}</p>"
        f"{body}<div class='note'>{footer_note}</div></main></body></html>"
    )
    path.write_text(doc, encoding="utf-8")
    return path


def img(path: Path) -> str:
    return _img(path)


def table(df: pd.DataFrame, float_format: str = "{:.4f}") -> str:
    return _table(df, float_format)


FOOTER_NOTE = (
    "<b>Notlar.</b> Bu rapor araştırma amaçlıdır, <b>yatırım tavsiyesi değildir</b>. "
    "TimesFM 3.0 ağırlıkları <i>TimesFM Non-Commercial License v1.0</i> kapsamındadır: yalnızca ticari olmayan, "
    "üretim dışı kullanım (ticari kullanım Google Cloud BigQuery üzerinden). Grafiklerdeki fiyatlar split/temettü "
    "düzeltilmiş fiyatlardır. Sharpe oranı risksiz faiz 0 varsayımıyla hesaplanır. Veriler yfinance (resmi olmayan "
    "Yahoo Finance API) ile alınır. Bugünün büyük şirketlerini seçmek hayatta kalma yanlılığı yaratır ve "
    "al-ve-tut sonucunu olumlu yönde şişirir."
)


def _kv(rows: dict) -> pd.DataFrame:
    df = pd.DataFrame({"değer": list(rows.values())}, index=list(rows), dtype=object)
    df.index.name = ""
    return df


def _pctf(v) -> str:
    return "n/a" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.1%}"


def ticker_html(summary: dict, out: Path) -> Path:
    s = summary
    fc = s["forecast"]
    da = fc["directional_accuracy"]
    plots = {k: Path(v) for k, v in s.get("plots", {}).items()}
    sections = []

    overview = {
        "Hisse": s["ticker"],
        "Model varyantı": s["variant"],
        "Backend / cihaz": f"{s['model'].get('backend')} / {s['model'].get('device')} {s['model'].get('gpu') or ''}",
        "Pencere sayısı": s["n_windows"],
        "Dönem (ilk origin -> son hedef)": f"{s['period']['first_origin']} -> {s['period']['last_target']}",
        "Ufuk / context / adım": f"{s['horizon']} / {s['context_len']} / {s['step']} iş günü",
        "İcra / maliyet": f"{s['execution']} / {s['cost_bps']:g} bps (taraf başına)",
        "Yön doğruluğu": f"{_pctf(da['accuracy'])} (hep-yukarı baz oranı {_pctf(da['base_rate_up'])})",
        "p10-p90 kapsama (hedef %80)": _pctf(fc["coverage_cum"]),
        "VaR aşımı (hedef %10)": _pctf(fc["var_exceedance_cum"]),
    }
    sections.append(("Özet", _table(_kv(overview))))

    figs = ""
    if "fan_chart_last_window" in plots:
        figs += "<p>Son değerlendirilen pencere: gerçekleşen fiyat yolu ve tahmin yelpazesi.</p>" + _img(plots["fan_chart_last_window"])
    sections.append(("Son pencere", figs))

    live = s.get("live")
    if live:
        lt = pd.DataFrame({"p10": live["price_p10"], "p50": live["price_p50"], "p90": live["price_p90"]},
                          index=pd.Index(live["dates"], name="tarih"))
        inner = (f"<p>{live['origin']} kapanışından ({live['close']:,.2f}) itibaren önümüzdeki {len(live['dates'])} işlem günü. "
                 f"Strateji kuralına göre sinyal: <b>{live['signal']}</b>; beklenen yıllık volatilite "
                 f"{_pctf(live['expected_vol_annualised'])}.</p>")
        if "fan_chart_live" in plots:
            inner += _img(plots["fan_chart_live"])
        inner += _table(lt, "{:,.2f}")
        sections.append(("Canlı tahmin", inner))

    comp = pd.DataFrame(s["forecast_comparison"]).T
    comp.index.name = "model"
    tests = s.get("tests", {})
    trows = {}
    for key, lab in (("da_vs_random", "Yön doğruluğu > %50 (binom)"), ("da_vs_base_rate", "Yön doğruluğu > hep-yukarı (binom)"),
                     ("kupiec", "Kupiec POF (VaR p10)"), ("christoffersen_ind", "Christoffersen bağımsızlık"),
                     ("christoffersen_cc", "Christoffersen koşullu kapsama")):
        if key in tests:
            trows[lab] = {"istatistik": tests[key].get("stat", float("nan")), "p-değeri": tests[key].get("p_value")}
    for name, res in tests.get("dm_pinball", {}).items():
        trows[f"DM pinball: TimesFM vs {name}"] = {"istatistik": res["stat"], "p-değeri": res["p_value"]}
    ttab = pd.DataFrame(trows).T
    ttab.index.name = "test"
    sections.append(("Tahmin kalitesi", "<p>5 günlük kümülatif log-getiri üzerinde TimesFM ve klasik baseline'lar "
                     "(aynı pencereler). DM istatistiği negatifse TimesFM daha iyidir.</p>" + _table(comp) + _table(ttab)))

    inner = _img(plots["calibration"]) if "calibration" in plots else ""
    agg = pd.DataFrame(fc["aggregation"]).T
    agg.index.name = "birleştirme"
    inner += "<p>Adım başı kuantillerden kümülatif banda geçiş yöntemleri (naive toplam yalnızca karşılaştırma içindir):</p>" + _table(agg)
    conf = s.get("conformal")
    if conf:
        ct = pd.DataFrame({"ham": [conf["coverage_raw"], conf["var_raw"], conf["mean_width_raw"]],
                           "konformal": [conf["coverage_conformal"], conf["var_conformal"], conf["mean_width_conformal"]]},
                          index=pd.Index(["p10-p90 kapsama", "VaR aşımı", "ortalama bant genişliği"], name="metrik"))
        inner += f"<p>Adaptif konformal kalibrasyon (ısınma sonrası {conf['windows']} pencere):</p>" + _table(ct)
    sections.append(("Kalibrasyon", inner))

    vol = s.get("volatility")
    if vol:
        vt = pd.DataFrame(vol["models"]).T
        vt.index.name = "model"
        dm = vol["dm_qlike_timesfm_rv_vs_ewma"]
        inner = (_img(plots["volatility"]) if "volatility" in plots else "") + _table(vt)
        inner += f"<p>DM (QLIKE) TimesFM RV vs EWMA: istatistik {dm['stat']:+.2f}, p = {dm['p_value']:.4f}.</p>"
        sections.append(("Volatilite tahmini", inner))

    st = pd.DataFrame(s["strategies"]).T.drop(columns=["start", "end"], errors="ignore")
    st.index.name = "strateji"
    inner = (_img(plots["equity_curves"]) if "equity_curves" in plots else "") + _table(st)
    boot = tests.get("sharpe_diff_signal_vs_buy_hold")
    if boot:
        inner += (f"<p>Sharpe(signal) - Sharpe(buy_hold) = {boot['diff']:+.2f}, %95 GA [{boot['ci_low']:+.2f}, "
                  f"{boot['ci_high']:+.2f}] (stationary bootstrap, {boot['reps']} tekrar).</p>")
    sens = s.get("threshold_sensitivity")
    if sens:
        sens_df = pd.DataFrame(sens).T
        sens_df.index.name = "eşik yüzdeliği"
        inner += "<p>Eşik duyarlılığı (yalnızca şeffaflık için; ana parametre önceden sabitlendi):</p>" + _table(sens_df)
    sections.append(("Strateji", inner))

    abl = s.get("ablation")
    if abl:
        at = pd.DataFrame(abl["variants"]).T
        at.index.name = "model"
        cs = pd.DataFrame(abl["context_sweep"]).T
        cs.index.name = "context"
        inner = (f"<p>{abl['common_windows']} ortak pencere ({abl['first_origin']} sonrası). DM referansı: "
                 f"{abl['reference']}.</p>")
        inner += (_img(plots["ablation"]) if "ablation" in plots else "") + _table(at)
        inner += (_img(plots["context_sweep"]) if "context_sweep" in plots else "") + _table(cs)
        sections.append(("Ablasyon", inner))

    dq = s.get("data_quality", {})
    dq_flat = {k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in dq.items()}
    sections.append(("Veri kalitesi", _table(_kv(dq_flat))))
    return write_html(out / "report.html", f"{s['ticker']} - TimesFM 3.0 walk-forward backtest", sections, FOOTER_NOTE)


def universe_html(table_df: pd.DataFrame, plot: Path | None, out: Path, notes: str) -> Path:
    links = "".join(f"<li><a href='../{html.escape(t)}/report.html'>{html.escape(t)}</a></li>" for t in table_df.index)
    sections = [("Hisse bazında özet", f"<p>{notes}</p>" + _table(table_df))]
    if plot is not None:
        sections.append(("Karşılaştırma", _img(plot)))
    sections.append(("Hisse raporları", f"<ul>{links}</ul>"))
    return write_html(out / "report.html", "TimesFM 3.0 - çoklu hisse özeti", sections, FOOTER_NOTE)
