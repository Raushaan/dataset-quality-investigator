"""Look and motion for the Streamlit app: CSS, small HTML blocks, and problem-cell styling.

Everything here is presentation only. Animations are switched off for people who ask their
system for reduced motion.
"""

from __future__ import annotations

import html

import pandas as pd

INK, SURFACE, RAISED, LINE = "#10151F", "#182030", "#1D2738", "#283550"
TEXT, MUTED = "#E4E9F2", "#8F9BB3"
BLUE, GREEN, RED, AMBER, VIOLET, ORANGE = ("#7AA2F7", "#4FD1A5", "#F7768E", "#E0AF68",
                                           "#BB9AF7", "#FF9E64")

# one colour per check, used in the legend, chart, findings and highlighted cells
CHECK_COLORS = {"missing_values": AMBER, "unusual_values": RED, "duplicates": BLUE,
                "categories": VIOLET, "rules": ORANGE}
CHECK_LABELS = {"missing_values": "Missing values", "unusual_values": "Unusual values",
                "duplicates": "Duplicates", "categories": "Inconsistent categories",
                "rules": "Rule breaks"}

# cells that light up red as the scan line in the header passes over them: (row, column)
_FLAGGED = {(0, 3), (1, 9), (2, 5), (2, 12), (3, 1), (4, 7), (4, 10)}
_ROWS, _COLS, _SWEEP = 5, 16, 3.6

CSS = f"""
<style>
@property --n {{ syntax: '<integer>'; initial-value: 0; inherits: false; }}

.block-container {{ padding-top: 1.6rem; max-width: 1180px; }}
[data-testid="stSidebar"] {{ border-right: 1px solid {LINE}; }}

/* header: a small table being scanned column by column */
.dqi-hero {{ display: flex; align-items: center; gap: 28px; padding: 18px 22px;
  border: 1px solid {LINE}; border-radius: 16px; background: {SURFACE}; margin-bottom: 6px; }}
.dqi-hero h1 {{ font-size: 1.7rem; line-height: 1.15; margin: 0 0 4px; padding: 0;
  letter-spacing: -0.01em; color: {TEXT}; }}
.dqi-hero p {{ margin: 0; color: {MUTED}; font-size: 0.95rem; max-width: 52ch; }}
.scan {{ position: relative; flex: none; display: grid;
  grid-template-columns: repeat({_COLS}, 9px); gap: 4px; padding: 6px; }}
.scan i {{ width: 9px; height: 9px; border-radius: 2px; background: {LINE}; }}
.scan i.bad {{ background: {RED}; }}
.scan b {{ position: absolute; top: 0; bottom: 0; left: 6px; width: 2px; border-radius: 2px;
  background: {BLUE}; box-shadow: 0 0 14px 2px {BLUE}99; opacity: 0; }}

/* a whole result appears with one short stamp; later re-renders stay still */
.verdict {{ display: flex; gap: 14px; align-items: center; padding: 14px 16px;
  border-radius: 14px; border: 1px solid; margin: 2px 0 10px; }}
.verdict .mark {{ flex: none; width: 34px; height: 34px; border-radius: 50%; display: grid;
  place-items: center; font-weight: 700; font-size: 1.05rem; color: {INK}; }}
.verdict strong {{ display: block; font-size: 1.02rem; color: {TEXT}; }}
.verdict span {{ color: {MUTED}; font-size: 0.88rem; }}
.verdict.pass {{ background: {GREEN}14; border-color: {GREEN}66; }}
.verdict.pass .mark {{ background: {GREEN}; }}
.verdict.fail {{ background: {RED}14; border-color: {RED}66; }}
.verdict.fail .mark {{ background: {RED}; }}

.stats {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px;
  margin: 4px 0 8px; }}
.stat {{ background: {RAISED}; border: 1px solid {LINE}; border-radius: 12px; padding: 10px 14px; }}
.stat .num {{ font-size: 1.55rem; font-weight: 700; color: {TEXT}; line-height: 1.2;
  --n: var(--to); counter-reset: n var(--n); }}
.stat .num::after {{ content: counter(n); }}
.stat .lbl {{ color: {MUTED}; font-size: 0.8rem; }}

.legend {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 2px 0 8px; }}
.chip {{ display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px 3px 8px;
  border-radius: 999px; background: {RAISED}; border: 1px solid {LINE}; font-size: 0.8rem;
  color: {TEXT}; }}
.chip i {{ width: 9px; height: 9px; border-radius: 3px; display: inline-block; }}

.steps {{ list-style: none; margin: 4px 0; padding: 0 0 0 4px; }}
.steps li {{ position: relative; padding: 0 0 12px 22px; color: {TEXT}; font-size: 0.9rem; }}
.steps li::before {{ content: ""; position: absolute; left: 0; top: 5px; width: 10px; height: 10px;
  border-radius: 50%; background: var(--dot, {BLUE}); }}
.steps li::after {{ content: ""; position: absolute; left: 4.5px; top: 17px; bottom: 0; width: 1px;
  background: {LINE}; }}
.steps li:last-child::after {{ display: none; }}
.steps code {{ background: {RAISED}; color: {BLUE}; padding: 1px 6px; border-radius: 6px; }}
.steps small {{ color: {MUTED}; }}

[data-testid="stChatMessage"] {{ border-radius: 14px; }}

@media (prefers-reduced-motion: no-preference) {{
  [data-testid="stChatMessage"] {{ animation: rise .35s ease-out both; }}
  .scan b {{ animation: sweep {_SWEEP}s linear infinite; }}
  .scan i {{ animation: pass {_SWEEP}s linear infinite; animation-delay: var(--d); }}
  .scan i.bad {{ background: {LINE}; animation-name: flag; }}
  .anim .verdict {{ animation: stamp .45s cubic-bezier(.2, .9, .3, 1.3) both; }}
  .anim .stat .num {{ animation: count 1s ease-out both; }}
  .anim .steps li {{ animation: rise .3s ease-out both; animation-delay: calc(var(--i) * 70ms); }}
}}
@keyframes rise {{ from {{ opacity: 0; transform: translateY(6px); }} to {{ opacity: 1; transform: none; }} }}
@keyframes sweep {{ 0% {{ left: 6px; opacity: 0; }} 4% {{ opacity: 1; }} 92% {{ opacity: 1; }}
  100% {{ left: calc(100% - 8px); opacity: 0; }} }}
@keyframes pass {{ 0% {{ background: {BLUE}aa; }} 12%, 100% {{ background: {LINE}; }} }}
@keyframes flag {{ 0% {{ background: {RED}; box-shadow: 0 0 10px {RED}; }}
  60% {{ background: {RED}cc; box-shadow: none; }} 85%, 100% {{ background: {LINE}; }} }}
@keyframes stamp {{ from {{ opacity: 0; transform: scale(1.04); }} to {{ opacity: 1; transform: none; }} }}
@keyframes count {{ from {{ --n: 0; }} to {{ --n: var(--to); }} }}
</style>
"""


def hero() -> str:
    cells = []
    for r in range(_ROWS):
        for c in range(_COLS):
            delay = c / _COLS * _SWEEP
            bad = ' class="bad"' if (r, c) in _FLAGGED else ""
            cells.append(f'<i{bad} style="--d:{delay:.2f}s"></i>')
    return (f'<div class="dqi-hero"><div class="scan" aria-hidden="true">{"".join(cells)}<b></b></div>'
            '<div><h1>Dataset Quality Investigator</h1>'
            '<p>Ask a question about any CSV. Every answer is checked by independent code '
            'before you see it, and your file is never changed.</p></div></div>')


def verdict(passed: bool, detail: str, animate: bool) -> str:
    kind, mark, title = (("pass", "✓", "Verified") if passed
                         else ("fail", "!", "Verification failed"))
    return (f'<div class="{"anim" if animate else ""}"><div class="verdict {kind}">'
            f'<div class="mark">{mark}</div><div><strong>{title}</strong>'
            f'<span>{html.escape(detail)}</span></div></div></div>')


def stats(items: list[tuple[int, str]], animate: bool) -> str:
    cards = "".join(f'<div class="stat"><div class="num" style="--to:{int(n)}"></div>'
                    f'<div class="lbl">{html.escape(label)}</div></div>' for n, label in items)
    return f'<div class="{"anim" if animate else ""}"><div class="stats">{cards}</div></div>'


def legend(checks: list[str]) -> str:
    chips = "".join(f'<span class="chip"><i style="background:{CHECK_COLORS.get(c, MUTED)}"></i>'
                    f'{CHECK_LABELS.get(c, c)}</span>' for c in checks)
    return f'<div class="legend">{chips}</div>'


def steps(tool_calls: list[dict], notes: list[str], animate: bool) -> str:
    items = []
    for i, c in enumerate(tool_calls):
        args = html.escape(str(c.get("args") or ""))
        items.append(f'<li style="--i:{i}"><code>{html.escape(c["name"])}</code> '
                     f'<small>step {c["step"]} {args}</small></li>')
    for j, n in enumerate(notes, start=len(tool_calls)):
        items.append(f'<li style="--i:{j};--dot:{AMBER}">{html.escape(n)}</li>')
    return f'<div class="{"anim" if animate else ""}"><ul class="steps">{"".join(items)}</ul></div>'


def problem_cells(findings: list[dict], df: pd.DataFrame, only: str | None = None) -> dict:
    """{(row, column): check} for every flagged cell; a whole-row finding marks every column."""
    cells: dict = {}
    for f in findings:
        check = f.get("check")
        if only and check != only:
            continue
        col = f.get("column")
        targets = [col] if col in df.columns else list(df.columns)
        for row in f.get("rows", []):
            if row in df.index:
                for t in targets:
                    cells.setdefault((row, t), check)
    return cells


def highlight(df: pd.DataFrame, cells: dict):
    """A pandas Styler that colours each flagged cell by the check that found it."""
    def paint(frame: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame("", index=frame.index, columns=frame.columns)
        for (row, col), check in cells.items():
            if row in out.index and col in out.columns:
                color = CHECK_COLORS.get(check, MUTED)
                out.loc[row, col] = (f"background-color: {color}38; color: {TEXT}; "
                                     f"font-weight: 600; border: 1px solid {color}")
        return out
    return df.style.apply(paint, axis=None)
