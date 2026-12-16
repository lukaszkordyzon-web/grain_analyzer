"""HTML snippets for the UI theme (pure functions returning strings; no Streamlit import).

Single-line strings only: a blank line or 4-space indent would turn Markdown HTML into a code block."""
from html import escape

LOGO = ('<svg viewBox="0 0 20 20" width="20" height="20" fill="none" stroke="currentColor" '
        'stroke-width="1.8" stroke-linecap="round"><circle cx="6" cy="6" r="2.6"/>'
        '<circle cx="14" cy="7" r="1.8"/><circle cx="10" cy="14" r="3.4"/></svg>')


def topbar(title: str, motto: str) -> str:
    return (f'<div class="glass topbar"><div class="logo">{LOGO}</div><div class="tb-text">'
            f'<span class="motto">{escape(motto)}</span><b>{escape(title)}</b></div></div>')


def rail(steps) -> str:
    """steps: [(label, state, anchor)] with state 'done' | 'active' | 'todo'."""
    items = "".join(
        f'<a class="step {s}" href="#{escape(a)}"><b></b>{escape(lab)}</a>' for lab, s, a in steps)
    return f'<nav class="glass steps">{items}</nav>'


def tile(label: str, value: str, unit: str = "", state: str = "", sub: str = "") -> str:
    """state: '' | 'ok' | 'caution' | 'alert' (colours the value and the status dot)."""
    dot = f'<i class="dot {state}"></i>' if state else ""
    small = f"<small>{escape(unit)}</small>" if unit else ""
    sub_html = f'<span class="hsub">{escape(sub)}</span>' if sub else ""
    return (f'<div class="hud-chip {state}"><span class="hk">{dot}{escape(label)}</span>'
            f'<span class="hv">{escape(value)}{small}</span>{sub_html}</div>')


def tiles(items) -> str:
    return '<div class="hud">' + "".join(items) + "</div>"
