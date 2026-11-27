"""Build a chart from rows. Plotly by default (interactive); Matplotlib returns a PNG."""
from __future__ import annotations

import base64
import io

import pandas as pd

from src.tools.base import error

CHART_TYPES = {"bar", "line", "scatter", "pie", "histogram", "box"}


def make_chart(rows: list[dict], spec: dict, engine: str = "plotly") -> dict:
    if not rows:
        return error("No rows to chart.")
    kind = str(spec.get("type", "bar")).lower()
    if kind not in CHART_TYPES:
        return error(f"Unsupported chart type '{kind}'. Use one of {sorted(CHART_TYPES)}.")
    df = pd.DataFrame(rows)
    x, y = spec.get("x"), spec.get("y")
    for col in (x, y):
        if col and col not in df.columns:
            return error(f"Column '{col}' not in data. Available: {list(df.columns)}")
    title = spec.get("title", "")
    try:
        if engine == "matplotlib":
            return _matplotlib(df, kind, x, y, title)
        return _plotly(df, kind, x, y, title)
    except Exception as exc:
        return error(f"Chart failed: {type(exc).__name__}: {str(exc)[:300]}")


def _plotly(df, kind, x, y, title):
    import plotly.express as px

    if kind == "bar":
        fig = px.bar(df, x=x, y=y, title=title)
    elif kind == "line":
        fig = px.line(df, x=x, y=y, title=title, markers=True)
    elif kind == "scatter":
        fig = px.scatter(df, x=x, y=y, title=title)
    elif kind == "pie":
        fig = px.pie(df, names=x, values=y, title=title)
    elif kind == "box":
        fig = px.box(df, x=x, y=y, title=title)
    else:
        fig = px.histogram(df, x=x or y, title=title)
    fig.update_layout(template="plotly_white", margin=dict(l=20, r=20, t=50, b=20))
    return {"ok": True, "figure_json": fig.to_json(), "engine": "plotly"}


def _matplotlib(df, kind, x, y, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    if kind == "bar":
        ax.bar(df[x].astype(str), df[y])
    elif kind == "line":
        ax.plot(df[x], df[y], marker="o")
    elif kind == "scatter":
        ax.scatter(df[x], df[y])
    elif kind == "pie":
        ax.pie(df[y], labels=df[x].astype(str), autopct="%1.0f%%")
    elif kind == "box":
        df.boxplot(column=y, by=x, ax=ax)
    else:
        ax.hist(df[x or y], bins=20)
    ax.set_title(title)
    fig.autofmt_xdate()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return {"ok": True, "png_base64": base64.b64encode(buf.getvalue()).decode(), "engine": "matplotlib"}
