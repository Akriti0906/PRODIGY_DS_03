"""Shared look and helpers for every page of the dashboard."""
import html as _html

import pandas as pd
import streamlit as st

from core import datasource, metrics

GREEN = "#1F5C4D"
AMBER = "#E8A317"
SOFT = "#B9D3CB"
GREY = "#8A9A95"

CSS = """
<style>
  .block-container {padding-top: 4rem; padding-bottom: 3rem; max-width: 1150px;}
  h1, h2, h3 {color: #1F5C4D;}
  .page-title {font-size: 2.1rem; font-weight: 700; color: #1F5C4D; margin-bottom: 0; line-height: 1.25;}
  .page-sub {color: #5F6F6A; margin-top: 0.2rem; margin-bottom: 1.4rem; font-size: 1.05rem;}
  .card {background: #FFFFFF; border: 1px solid #DCE8E4; border-radius: 12px;
         padding: 1rem 1.2rem; height: 100%; min-height: 128px; box-shadow: 0 1px 3px rgba(31,92,77,0.06);}
  .card .label {color: #5F6F6A; font-size: 0.85rem; text-transform: uppercase; letter-spacing: .04em;}
  .card .value {color: #1F5C4D; font-size: 2rem; font-weight: 700; line-height: 1.2;}
  .card .note {color: #5F6F6A; font-size: 0.85rem;}
  .result-call {background: #E3F3EC; border: 2px solid #1F5C4D; border-radius: 14px; padding: 1.2rem 1.5rem;}
  .result-skip {background: #F1F3F2; border: 2px solid #8A9A95; border-radius: 14px; padding: 1.2rem 1.5rem;}
  .result-big {font-size: 2.2rem; font-weight: 800; margin: 0;}
  .step {background: #EAF3F0; border-radius: 12px; padding: 0.9rem 1rem; height: 100%;}
  .step b {color: #1F5C4D;}
  [data-testid="stSidebar"] {border-right: 1px solid #DCE8E4;}
  .hbar {margin: 0.2rem 0 0.6rem 0;}
  .hrow {display: flex; align-items: center; gap: 10px; margin: 5px 0;}
  .hlab {flex: 0 0 150px; text-align: right; color: #3c4b46; font-size: 0.88rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;}
  .htrack {position: relative; flex: 1; height: 22px; background: #EEF3F1; border-radius: 4px;}
  .hfill {height: 100%; border-radius: 4px;}
  .hrule {position: absolute; top: -3px; bottom: -3px; border-left: 2px dashed #E8A317;}
  .hval {flex: 0 0 64px; color: #22302C; font-size: 0.88rem; font-weight: 600;}
  .haxis {color: #5F6F6A; font-size: 0.8rem; margin-left: 160px;}
  .gblock {display: flex; gap: 10px; margin: 12px 0; align-items: center;}
  .glab {flex: 0 0 190px; text-align: right; font-size: 0.88rem; color: #3c4b46;}
  .gbars {flex: 1;}
  .gser {flex: 0 0 62px; color: #5F6F6A; font-size: 0.75rem;}
  .legend {display: flex; gap: 18px; margin-bottom: 6px; font-size: 0.85rem; color: #3c4b46;}
  .legend span.sw {display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 6px;}
  .tbl-wrap {overflow: auto; border: 1px solid #DCE8E4; border-radius: 10px; background: #FFFFFF;}
  table.tbl {border-collapse: collapse; width: 100%; font-size: 0.88rem;}
  table.tbl th {position: sticky; top: 0; background: #EAF3F0; color: #1F5C4D; text-align: left; padding: 8px 12px; white-space: nowrap;}
  table.tbl td {padding: 7px 12px; border-top: 1px solid #EDF2F0; color: #22302C;}
  table.tbl td.num, table.tbl th.num {text-align: right;}
  .cellbar {display: inline-block; height: 8px; border-radius: 4px; background: #1F5C4D; margin-left: 8px; vertical-align: middle;}
  .tag-call {color: #1F5C4D; font-weight: 700;}
  .tag-skip {color: #8A9A95; font-weight: 700;}
  .cm {border-collapse: separate; border-spacing: 6px; margin: 0 auto;}
  .cm td {width: 150px; height: 84px; text-align: center; border-radius: 10px; font-size: 1.9rem; font-weight: 800;}
  .cm td small {display: block; font-size: 0.72rem; font-weight: 500; opacity: 0.9;}
  .cm th {color: #5F6F6A; font-weight: 600; font-size: 0.85rem; padding: 2px;}
</style>
"""


def setup_page():
    st.markdown(CSS, unsafe_allow_html=True)


def header(title, subtitle):
    st.markdown(f"<div class='page-title'>{title}</div><div class='page-sub'>{subtitle}</div>",
                unsafe_allow_html=True)


def card(label, value, note=""):
    st.markdown(f"<div class='card'><div class='label'>{label}</div>"
                f"<div class='value'>{value}</div><div class='note'>{note}</div></div>",
                unsafe_allow_html=True)


# ---------- cached access to the real project data ----------
@st.cache_resource(show_spinner="Preparing the model (first start can take about 20 seconds)...")
def get_model_service():
    from core.model_service import get_service
    return get_service()


def get_source():
    """The data behind Home, Insights and Model results: your database or bank.csv (core/datasource.py)."""
    return datasource.choose(get_model_service(), st.session_state.get("use_database", True))


def source_note(source):
    """One line that says which data the page shows, plus the reason when bank.csv is shown."""
    where = "your database" if source.using_database else "the original bank.csv"
    st.caption(f"Data shown: **{source.label}**" if source.using_database
               else f"Data shown: **{source.label}** (the dataset the model was trained on)")
    if source.note:
        st.info(source.note)
    return where


@st.cache_data(show_spinner=False)
def model_table():
    return pd.DataFrame(metrics.model_comparison())


@st.cache_data(show_spinner=False)
def importance():
    return pd.DataFrame(metrics.feature_importance(get_model_service()))


# ---------- charts and tables ----------
# These are drawn with plain HTML and CSS. They do not need pyarrow or altair,
# which some Windows security policies block.
def _esc(value):
    return _html.escape(str(value))


def _fmt(value):
    if isinstance(value, float) and not float(value).is_integer():
        return f"{value:,.3g}"
    return f"{value:,.0f}"


def _order(df, key, sort):
    if isinstance(sort, list):
        rank = {name: i for i, name in enumerate(sort)}
        return df.assign(_o=df[key].map(lambda v: rank.get(v, len(rank)))).sort_values("_o").drop(columns="_o")
    if sort == "-x":
        return df
    return df


def bar_h(df, y, x, x_title, color=GREEN, sort="-x", rule=None, tooltip=None, height=None, faint=None):
    """Horizontal bar chart as HTML. `rule` is a dashed marker line, `faint` lists labels drawn lighter."""
    data = df.copy()
    if sort == "-x":
        data = data.sort_values(x, ascending=False)
    else:
        data = _order(data, y, sort)
    top = float(max(data[x].max(), rule or 0)) or 1.0
    top *= 1.05
    rows = []
    for _, row in data.iterrows():
        pct = max(float(row[x]) / top * 100, 0.4)
        shade = SOFT if faint and row[y] in faint else color
        marker = f"<div class='hrule' style='left:{rule / top * 100:.2f}%'></div>" if rule is not None else ""
        rows.append(f"<div class='hrow'><div class='hlab' title='{_esc(row[y])}'>{_esc(row[y])}</div>"
                    f"<div class='htrack'><div class='hfill' style='width:{pct:.2f}%;background:{shade}'></div>{marker}</div>"
                    f"<div class='hval'>{_fmt(row[x])}</div></div>")
    return f"<div class='hbar'>{''.join(rows)}<div class='haxis'>{_esc(x_title)}</div></div>"


def grouped_bars(df, label, series, colors, top=None):
    """One block per row of `df`, with one small bar for each column in `series`."""
    top = top or float(df[series].to_numpy().max()) * 1.1 or 1.0
    legend = "".join(f"<div><span class='sw' style='background:{c}'></span>{_esc(s)}</div>" for s, c in zip(series, colors))
    blocks = []
    for _, row in df.iterrows():
        bars = "".join(
            f"<div class='hrow' style='margin:2px 0'><div class='gser'>{_esc(s)}</div>"
            f"<div class='htrack' style='height:14px'><div class='hfill' style='width:{max(float(row[s]) / top * 100, 0.4):.2f}%;background:{c}'></div></div>"
            f"<div class='hval' style='flex-basis:50px'>{row[s]:.3f}</div></div>" for s, c in zip(series, colors))
        blocks.append(f"<div class='gblock'><div class='glab'>{_esc(row[label])}</div><div class='gbars'>{bars}</div></div>")
    return f"<div class='legend'>{legend}</div>{''.join(blocks)}"


def _mix(value, top):
    """Colour between very light green and dark green."""
    t = 0 if top == 0 else min(value / top, 1)
    light, dark = (0xEA, 0xF3, 0xF0), (0x1F, 0x5C, 0x4D)
    rgb = tuple(round(a + (b - a) * t) for a, b in zip(light, dark))
    return "#%02X%02X%02X" % rgb, t


def confusion_html(tn, fp, fn, tp):
    top = max(tn, fp, fn, tp)
    cells = [[(tn, "True negative"), (fp, "False positive")], [(fn, "False negative"), (tp, "True positive")]]
    body = ""
    for name, row in zip(("No", "Yes"), cells):
        tds = ""
        for value, text in row:
            bg, t = _mix(value, top)
            fg = "#FFFFFF" if t > 0.5 else "#22302C"
            tds += f"<td style='background:{bg};color:{fg}'>{value:,}<small>{text}</small></td>"
        body += f"<tr><th>Actual: {name}</th>{tds}</tr>"
    return ("<table class='cm'><tr><th></th><th>Predicted: No</th><th>Predicted: Yes</th></tr>" + body + "</table>")


def table(df, decimals=None, bars=None, max_rows=500, max_height=420):
    """Show a DataFrame as an HTML table. `bars` = {column: (low, high)} draws a small bar next to values."""
    decimals, bars = decimals or {}, bars or {}
    shown = df.head(max_rows)
    head = "".join(f"<th class='{'num' if pd.api.types.is_numeric_dtype(df[c]) else ''}'>{_esc(c)}</th>" for c in shown.columns)
    body = []
    for _, row in shown.iterrows():
        cells = []
        for c in shown.columns:
            v = row[c]
            if pd.api.types.is_numeric_dtype(df[c]):
                text = f"{v:,.{decimals[c]}f}" if c in decimals else (f"{v:,.0f}" if float(v).is_integer() else f"{v:,.3g}")
                if c in bars:
                    low, high = bars[c]
                    text += f"<span class='cellbar' style='width:{max(0, min((v - low) / (high - low), 1)) * 60:.0f}px'></span>"
                cells.append(f"<td class='num'>{text}</td>")
            elif str(v) in ("CALL", "SKIP"):
                cells.append(f"<td class='tag-{str(v).lower()}'>{_esc(v)}</td>")
            else:
                cells.append(f"<td>{_esc(v)}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    note = f"<div class='haxis' style='margin:4px 0 0 0'>Showing the first {max_rows:,} of {len(df):,} rows.</div>" if len(df) > max_rows else ""
    return (f"<div class='tbl-wrap' style='max-height:{max_height}px'><table class='tbl'><thead><tr>{head}</tr></thead>"
            f"<tbody>{''.join(body)}</tbody></table></div>{note}")


def show(markup):
    """Display one of the HTML pieces above."""
    st.markdown(markup, unsafe_allow_html=True)
