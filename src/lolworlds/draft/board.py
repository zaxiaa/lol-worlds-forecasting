"""Accessible draft tiles, ordered by side and by the professional draft sequence."""
from html import escape

from lolworlds.chart_theme import TOKENS, current_mode
from .ddragon import champion_mapping, icon_url
from .sequence import ORDER


def board_html(g, team_name, catalog):
    t = TOKENS[current_mode()]
    mapping = champion_mapping([c for c in g.actions if c], catalog)
    sides = []
    for side, team, color in (("Blue", g.blue, t["series"][0]),
                              ("Red", g.second if g.blue == g.first else g.first, t["series"][1])):
        name = escape(team_name(team))
        actor = "F" if team == g.first else "S"
        rows = []
        for kind in ("ban", "pick"):
            tiles = []
            for step, (code, k, slot) in enumerate(ORDER):
                if code != actor or k != kind:
                    continue
                filled = step < len(g.actions)
                champion = g.actions[step] if filled else None
                current = step == len(g.actions)
                label = champion or ("Skipped" if filled else "Up next" if current else "—")
                url = icon_url(champion, catalog, mapping) if champion else None
                image = f'background-image:url("{escape(url, quote=True)}");' if url else ""
                tiles.append(f'<div class="draft-slot {"active" if current else ""}" '
                             f'aria-label="{name}, {kind} {slot}, step {step+1}: {escape(label)}" '
                             f'style="{image}"><small>{kind.title()} {slot} · step {step+1}</small>'
                             f'<strong>{escape(label)}</strong></div>')
            rows.append(f'<div class="draft-row">{"".join(tiles)}</div>')
        sides.append(f'<section style="--side:{color}"><h3>{name} <small>{side} side'
                     f'{" · first pick" if actor == "F" else ""}</small></h3>{"".join(rows)}</section>')
    return f'''<style>
    .draft-board {{display:grid;grid-template-columns:1fr 1fr;gap:24px;color:{t['ink']};margin:8px 0 16px}}
    .draft-board h3 {{border-left:4px solid var(--side);padding-left:10px;margin:0 0 10px;font-size:18px}}
    .draft-board h3 small {{font-size:12px;color:{t['ink2']};font-weight:400}}
    .draft-row {{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:6px;margin-bottom:8px}}
    .draft-slot {{background-color:{t['surface']};background-position:center;background-size:cover;
        border:1px solid {t['axis']};border-radius:8px;min-height:90px;display:flex;
        flex-direction:column;justify-content:space-between;overflow:hidden}}
    .draft-slot small,.draft-slot strong {{background:{t['surface']};padding:4px 5px;line-height:1.2}}
    .draft-slot small {{font-size:10px;color:{t['ink2']}}}
    .draft-slot strong {{font-size:12px;overflow-wrap:anywhere}}
    .draft-slot.active {{outline:3px solid var(--side);outline-offset:1px}}
    @media(max-width:700px) {{.draft-board {{gap:12px;grid-template-columns:1fr}}}}
    </style><div class="draft-board">{''.join(sides)}</div>'''
