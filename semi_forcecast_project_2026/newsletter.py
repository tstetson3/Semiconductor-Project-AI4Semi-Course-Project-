"""

Flow: facts JSON -> headlines -> LLM draft -> number/citation check -> .md/.html draft for human review.
Uses a plain template if there is no API key or the call fails.

LLM backends (choose with --backend or the LLM_BACKEND environment variable):
  anthropic (default)  needs ANTHROPIC_API_KEY (paid)
  ollama               free, local. Needs `ollama serve` running and a pulled model.
                       Optional env vars: OLLAMA_MODEL (default llama3.1:8b), OLLAMA_URL
                       (default http://localhost:11434)

Usage: python newsletter.py [--asof 2022-06-01] [--no-llm] [--backend ollama] [--news-file headlines.json]
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import config as C
import evaluate as E
import models as M

DISCLAIMER = "This newsletter is a model-generated summary, not investment advice."

PLAIN = {  # feature-name prefix -> plain English
    "gscpi": "global supply-chain pressure", "inv_to_sales": "the inventory-to-sales ratio",
    "book_to_bill": "new orders relative to shipments", "new_orders": "manufacturers' new orders",
    "ip_semis": "semiconductor industrial production", "ppi_semis": "semiconductor producer prices",
    "mfg_inventory": "manufacturing inventories", "mfg_sales": "manufacturing shipments",
    "chip_sales": "recent chip sales momentum", "trade_": "regional chip trade flows",
    "tsmc": "TSMC signals", "micron": "Micron signals", "intel": "Intel signals", "nxp": "NXP signals",
    "season": "seasonal timing",
}


def plain_name(feat: str) -> str:
    for k, v in PLAIN.items():
        if feat.startswith(k):
            return v
    return feat.replace("__", " ").replace("_", " ")


# --------------------------------------------------------------------------- facts
def merge_drivers(contrib: pd.Series, top_n: int = 5) -> list[dict]:
    """Turn per-feature SHAP values into at most `top_n` drivers, one per plain-English name.

    Several features share a name (e.g. chip_sales lag3 / mom / z36). SHAP values add up, so they are summed per
    name; otherwise the list repeats itself and can say 'upward' and 'downward' for the same thing.
    """
    top_feat = contrib.abs().groupby(plain_name).idxmax()      # strongest single feature within each group
    g = contrib.groupby(plain_name).sum()
    g = g.reindex(g.abs().sort_values(ascending=False).index).head(top_n)
    return [dict(rank=k + 1, feature=top_feat[name], description=name,
                 direction="upward" if v > 0 else "downward", shap=round(float(v), 3))
            for k, (name, v) in enumerate(g.items())]


def build_facts(asof: str | None = None, h_list=C.HORIZONS) -> dict:
    """Fit on data public at `asof` and collect every number the LLM may cite (forecasts, stress, drivers, indicators)."""
    raw, X, Xr, Y = E.load_panel()
    idx = raw.index
    i = len(idx) - 1 if asof is None else idx.get_loc(pd.Timestamp(asof))
    origin = idx[i]
    params = json.loads((C.RESULTS / "best_params.json").read_text()) if (C.RESULTS / "best_params.json").exists() else {}
    cols = E.cols_without(X)
    preds_wf = pd.read_csv(C.RESULTS / "predictions_walk_forward.csv", parse_dates=["origin"]) \
        if (C.RESULTS / "predictions_walk_forward.csv").exists() else None
    base = Y["log_sales_now"].iloc[i]
    fc, drivers = {}, []
    for h in h_list:
        last_train = i - (h + C.TARGET_LAG)
        tr = slice(E.WARMUP, last_train + 1)
        d = (Y[f"y{h}"] - Y["log_sales_now"]).iloc[tr]
        m = M.make_lgbm(params.get(str(h))).fit(X.iloc[tr][cols], d)
        mid = base + float(m.predict(X.iloc[[i]][cols])[0])
        # 90% interval from past walk-forward errors already observable at `origin`
        lo_e, hi_e = -0.15, 0.15
        if preds_wf is not None:
            e = preds_wf[(preds_wf.h == h) & (preds_wf.model == "lgbm") &
                         (preds_wf.origin + pd.DateOffset(months=h + C.TARGET_LAG) <= origin)]
            if len(e) >= 20:
                err = (e.y_pred - e.y_true).to_numpy()
                lo_e, hi_e = np.quantile(-err, 0.05), np.quantile(-err, 0.95)
        fc[f"h{h}"] = dict(point=round(float(np.exp(mid)), 1), low=round(float(np.exp(mid + lo_e)), 1),
                           high=round(float(np.exp(mid + hi_e)), 1), interval="90%",
                           rel_width_pct=round(100 * (np.exp(hi_e) - np.exp(lo_e)), 1),
                           target_month=str((origin + pd.DateOffset(months=h)).strftime("%Y-%m")),
                           months_ahead=h,
                           # direction is computed here so a model never has to guess it from two numbers
                           change_vs_latest_pct=round(100 * (float(np.exp(mid - base)) - 1), 1),
                           direction_vs_latest="higher" if mid > base else "lower")
        if h == 6:
            contrib = m.predict(X.iloc[[i]][cols], pred_contrib=True)[0][:-1]
            drivers = merge_drivers(pd.Series(contrib, index=cols))
    # stress probability now vs last month (3-month horizon)
    stress = {}
    for lab, j in (("now", i), ("prev", i - 1)):
        h = 3
        yv = Y[f"stress{h}"]
        tr = slice(E.WARMUP, j - (h + C.GSCPI_LAG) + 1)
        yt = yv.iloc[tr].to_numpy()
        if len(np.unique(yt)) == 2:
            p = float(M.make_lgbm_clf().fit(X.iloc[tr][cols], yt).predict_proba(X.iloc[[j]][cols])[0, 1])
        else:
            p = float(yt.mean())
        stress[lab] = p
    avail = E.F.shift_by_release(raw)
    ind = {}
    for c in ("chip_sales", "gscpi", "new_orders", "ip_semis", "ppi_semis"):
        v = avail[c].iloc[i]
        ent = dict(latest=round(float(v), 2))
        if c != "gscpi":
            ent["mom_pct"] = round(100 * float(v / avail[c].iloc[i - 1] - 1), 1)
            ent["yoy_pct"] = round(100 * float(v / avail[c].iloc[i - 12] - 1), 1)
        ind[c] = ent
    inv = avail["mfg_inventory"].iloc[i] / avail["mfg_sales"].iloc[i]
    ind["inventory_to_sales"] = dict(latest=round(float(inv), 2))
    return dict(
        run_id=hashlib.sha1(f"{origin}{datetime.now(timezone.utc).isoformat()}".encode()).hexdigest()[:10],
        origin_month=str(origin.strftime("%Y-%m")),
        data_vintage=(C.PROCESSED / "data_kind.txt").read_text() if (C.PROCESSED / "data_kind.txt").exists() else "unknown",
        forecasts=fc,
        stress=dict(probability_pct=round(100 * stress["now"], 0),
                    change_vs_last_month_pts=round(100 * (stress["now"] - stress["prev"]), 0),
                    definition="probability GSCPI stays above 1.0 SD for each of the next 3 months"),
        drivers=drivers, indicators=ind, units="USD billions per month (chip sales)")


# --------------------------------------------------------------------------- news
def fetch_news(n=15, news_file: str | None = None) -> list[dict]:
    """Deduplicated headlines from RSS or a JSON file; returns [] if offline."""
    if news_file:
        items = json.loads(open(news_file).read())
    else:
        items = []
        try:
            import feedparser
            feeds = ["https://news.google.com/rss/search?q=semiconductor+supply+chain+OR+chip+shortage+OR+export+controls+fab"]
            for f in feeds:
                for e in feedparser.parse(f).entries:
                    items.append(dict(title=e.get("title", ""), summary=re.sub("<[^>]+>", "", e.get("summary", ""))[:300],
                                      date=e.get("published", "")))
        except Exception:  # noqa: BLE001
            pass
    seen, out = set(), []
    for it in items:
        key = re.sub(r"\W+", " ", it["title"].lower()).strip()
        if key and key not in seen:
            seen.add(key)
            out.append(it)
    out = out[:n]
    for k, it in enumerate(out, 1):
        it["id"] = f"N{k}"
    return out


# --------------------------------------------------------------------------- LLM
TEMPLATE = """# <Headline>
**Takeaway:** <one sentence>

## Market snapshot
## Outlook (3- and 6-month, with uncertainty)
## What's driving it
## News watch (3 items; cite headline IDs like [N2])
## Risks and caveats
## Methodology
*Not investment advice.*"""

SYSTEM = """You are a semiconductor market analyst writing a monthly newsletter.
Use ONLY the numbers in FACTS and the headlines in NEWS. Never invent, compute or recall figures.
If something is missing, say so. Do not predict beyond the provided forecasts.
Every news claim must cite a headline ID in square brackets, e.g. [N3].
Hedge claims in proportion to the stated uncertainty (rel_width_pct). Follow the TEMPLATE headings.
Forecasts: FACTS.forecasts has one entry per horizon. 'h3' is the 3-month-ahead forecast and 'h6' the 6-month-ahead
one; use `months_ahead` and `target_month` to label each, and give units (USD billions per month).
Say whether a forecast is higher or lower than the latest value ONLY by using `direction_vs_latest` and
`change_vs_latest_pct`; never work out a direction yourself. Do not call the market 'declining' or 'rising'
unless those fields say so, and if 3- and 6-month directions differ, say that.
Fields ending in `_pts` are percentage POINTS (write 'points', not '%').
In 'Methodology' mention the data vintage (`data_vintage`) and `run_id`. In 'Risks and caveats' write real caveats
(wide intervals, small sample, revisions, structural breaks), not a list of statistics.
End with: 'Not investment advice.'"""


def _llm_backend() -> str:
    """'anthropic' (default) or 'ollama', from the LLM_BACKEND environment variable. A typo raises."""
    b = os.environ.get("LLM_BACKEND", "anthropic").strip().lower()
    if b not in ("anthropic", "ollama"):
        raise ValueError(f"LLM_BACKEND must be 'anthropic' or 'ollama', got {b!r}")
    return b


def _clean_local_output(text: str) -> str:
    """Local models often add <think> blocks or wrap the draft in a code fence; strip both."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()
    m = re.match(r"^```(?:markdown|md)?[ \t]*\n(.*?)\n```\s*$", text, flags=re.S)
    return (m.group(1) if m else text).strip()


def _ollama_chat(system: str, user: str) -> str:
    """Call a local Ollama server (free, no API key). Raises if it is not running or the model is missing."""
    import requests
    url = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
    model = os.environ.get("OLLAMA_MODEL", "llama3.1:8b")
    r = requests.post(f"{url}/api/chat", timeout=600, json=dict(
        model=model, stream=False,
        options=dict(temperature=0.2, num_ctx=8192),   # low temperature; room for facts + headlines
        messages=[dict(role="system", content=system), dict(role="user", content=user)]))
    r.raise_for_status()
    return r.json()["message"]["content"]


NEWSLETTER_HORIZONS = (3, 6)   # the newsletter reports these; other horizons (e.g. 1) only confuse a model


def llm_view(facts: dict) -> dict:
    """The facts a model is shown (and validated against): only the horizons the newsletter reports."""
    v = dict(facts)
    v["forecasts"] = {k: x for k, x in facts["forecasts"].items() if x.get("months_ahead") in NEWSLETTER_HORIZONS}
    return v


def generate_newsletter(facts, news, template=TEMPLATE, model=C.LLM_MODEL, extra=""):
    user = (f"TEMPLATE:\n{template}\n\nFACTS:\n{json.dumps(llm_view(facts))}"
            f"\n\nNEWS:\n{json.dumps(news)}{extra}")
    if _llm_backend() == "ollama":
        return _clean_local_output(_ollama_chat(SYSTEM, user))
    import anthropic
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
    msg = client.messages.create(
        model=model, max_tokens=2000, system=SYSTEM,
        messages=[{"role": "user", "content": user}])
    return msg.content[0].text


# --------------------------------------------------------------------------- validator
NUM = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def _numbers(obj) -> set[float]:
    """Every number appearing anywhere in the facts JSON."""
    vals = set()
    for n in NUM.findall(json.dumps(obj)):
        vals.add(float(n.replace(",", "")))
    return vals


def validate(text: str, facts: dict, news: list[dict] | None = None, tol=0.05) -> dict:
    """Check a draft against the facts. Returns {'bad_numbers': [...], 'bad_citations': [...]}; empty lists mean pass.

    A number passes if it matches any number in the facts within `tol` (rounding), ignoring sign.
    Ignored: years/dates, list numbering, [N#] headline IDs, '3-month' labels, and the horizons 1/3/6/12.
    """
    allowed = _numbers(facts)
    allowed |= {abs(v) for v in allowed}                      # match regardless of sign ("down 4.2" vs -4.2)
    allowed |= {v for h in C.HORIZONS for v in (h,)} | {3, 6, 12, 1}
    clean = re.sub(r"\[N\d+\]", " ", text)                    # ignore headline IDs
    clean = re.sub(r"\b(19|20)\d{2}(-\d{2})?(-\d{2})?\b", " ", clean)  # ignore years/dates
    clean = re.sub(r"(?m)^\s*\d+[.)]\s", " ", clean)         # ignore list numbering
    clean = re.sub(r"\b\d+[- ]month\b", " ", clean)           # ignore '3-month' style labels
    clean = re.sub(r"(?m)^#+\s", " ", clean)
    bad = []
    for n in NUM.findall(clean):
        v = float(n.replace(",", ""))
        if not any(abs(abs(v) - a) <= tol for a in allowed):
            bad.append(n)
    ids = {it["id"] for it in (news or [])}
    cited = set(re.findall(r"\[(N\d+)\]", text))
    return dict(bad_numbers=bad, bad_citations=sorted(cited - ids))


def fallback_newsletter(facts, news) -> str:
    """Template newsletter built only from facts (no LLM)."""
    f = facts["forecasts"]
    ind = facts["indicators"]
    s = facts["stress"]
    lines = [f"# Semiconductor Supply Chain Outlook: {facts['origin_month']}",
             f"**Takeaway:** Chip sales are forecast at {f['h3']['point']} (3-month) and {f['h6']['point']} (6-month), "
             f"USD billions per month, with a {s['probability_pct']:.0f}% chance of supply-chain stress.",
             "\n## Market snapshot",
             f"Latest chip sales: {ind['chip_sales']['latest']} ({ind['chip_sales']['yoy_pct']}% year over year). "
             f"Supply-chain pressure index: {ind['gscpi']['latest']}.",
             "\n## Outlook"]
    for h in (3, 6):
        x = f[f"h{h}"]
        lines.append(f"- {h}-month ({x['target_month']}): {x['point']} (90% range {x['low']} to {x['high']}).")
    lines += ["\n## What's driving it"] + [f"- {d['description']} pushing {d['direction']}" for d in facts["drivers"]]
    lines += ["\n## News watch"] + ([f"- {n['title']} [{n['id']}]" for n in news[:3]] or ["- No headlines were supplied."])
    lines += ["\n## Risks and caveats",
              "Small sample, data release lags and revisions, and structural breaks limit accuracy.",
              f"\n## Methodology\nGradient-boosted models, walk-forward validated. Data: {facts['data_vintage']}. Run {facts['run_id']}.",
              f"\n*{DISCLAIMER}*"]
    return "\n".join(lines)


def run(facts, news, retries=2, use_llm=True) -> tuple[str, str, dict]:
    """Return (text, source, validation). Retry the LLM if validation fails, then fall back to the template."""
    backend = _llm_backend() if use_llm else None            # a mistyped LLM_BACKEND raises here, on purpose
    if use_llm and (backend == "ollama" or os.environ.get("ANTHROPIC_API_KEY")):
        extra = ""
        for _ in range(retries + 1):
            try:
                draft = generate_newsletter(facts, news, extra=extra)
            except Exception as e:  # noqa: BLE001 (API/server down -> template)
                print(f"[newsletter] LLM call failed ({e}); using template fallback")
                break
            v = validate(draft, llm_view(facts), news)       # only numbers the model was actually shown
            if not v["bad_numbers"] and not v["bad_citations"]:
                return draft, "llm", v
            extra = f"\n\nYour previous draft failed validation: {v}. Rewrite using ONLY numbers in FACTS."
        else:
            print(f"[newsletter] {backend} drafts failed validation {retries + 1} times; using template fallback")
    text = fallback_newsletter(facts, news)
    return text, "template", validate(text, facts, news)


# --------------------------------------------------------------------------- render
def render(text: str, facts: dict, source: str, validation: dict, outdir=C.NEWSLETTERS):
    outdir.mkdir(parents=True, exist_ok=True)
    stem = f"outlook_{facts['origin_month']}_{facts['run_id']}"
    header = (f"<!-- run_id={facts['run_id']} origin={facts['origin_month']} vintage={facts['data_vintage']} "
              f"source={source} status=DRAFT-pending-human-review validation={json.dumps(validation)} -->\n")
    (outdir / f"{stem}.md").write_text(header + text)
    (outdir / f"{stem}.facts.json").write_text(json.dumps(facts, indent=2))
    body = html.escape(text).replace("\n", "<br>\n")
    (outdir / f"{stem}.html").write_text(
        f"<!doctype html><meta charset=utf-8><title>{stem}</title><body style='font-family:sans-serif;max-width:720px;margin:2em auto'>"
        f"<p><b>DRAFT</b>, pending review. Run {facts['run_id']}, vintage {facts['data_vintage']}.</p>{body}</body>")
    return outdir / f"{stem}.md"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", default=None, help="origin month for a backtest issue, e.g. 2022-06-01")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--backend", choices=["anthropic", "ollama"], default=None,
                    help="LLM backend (default: $LLM_BACKEND, else anthropic)")
    ap.add_argument("--news-file", default=None)
    a = ap.parse_args(argv)
    if a.backend:
        os.environ["LLM_BACKEND"] = a.backend
    facts = build_facts(a.asof)
    news = fetch_news(news_file=a.news_file)
    text, source, v = run(facts, news, use_llm=not a.no_llm)
    path = render(text, facts, source, v)
    print(f"[newsletter] source={source} validation={v}\n[newsletter] draft saved -> {path}")


if __name__ == "__main__":
    main()