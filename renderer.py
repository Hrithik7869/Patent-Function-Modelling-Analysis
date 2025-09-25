# renderer.py
"""
Renderer that creates a single high-resolution PNG for the TRIZ model.
Legend generation removed per user request.
"""

import os
from graphviz import Digraph
from pathlib import Path

ARROW_STYLES = {
    "useful":      {"style":"solid",  "color":"black",  "arrowhead":"normal"},
    "harmful":     {"style":"dashed", "color":"red",    "arrowhead":"tee"},
    "insufficient":{"style":"dotted", "color":"orange","arrowhead":"diamond"}
}

def render(model: dict, tag: str, output_dir="outputs", dpi: int = 300) -> str:
    comps = model.get("components") or []
    inters = model.get("interactions") or []

    if not comps or not inters:
        raise ValueError(f"No data to render '{tag}' model")

    out_dir = os.path.join(output_dir)
    os.makedirs(out_dir, exist_ok=True)
    basepath = os.path.join(out_dir, f"triz_{tag}")

    # Build graphviz graph (SVG first)
    dot = Digraph(format='svg', comment=tag)
    dot.attr(rankdir='LR')
    dot.attr('node', shape='box', style='rounded,filled', fillcolor='lightgrey', fontsize='10')
    dot.attr('graph', splines='true')

    # Add nodes
    for c in comps:
        dot.node(str(c), label=str(c))

    # Add edges with styles
    for e in inters:
        src = str(e.get("source"))
        dst = str(e.get("target"))
        lbl = str(e.get("label", ""))
        t = e.get("type", "useful")
        attrs = ARROW_STYLES.get(t, ARROW_STYLES["useful"])
        dot.edge(src, dst, label=lbl, style=attrs["style"], color=attrs["color"], arrowhead=attrs["arrowhead"], fontsize='9')

    # Note: Legend generation removed (user requested no legends)

    # Render SVG then convert to PNG using cairosvg (if available)
    svg_path = dot.render(basepath + ".svg", cleanup=True)
    png_path = f"{basepath}.png"
    try:
        import cairosvg
        cairosvg.svg2png(url=svg_path, write_to=png_path, dpi=dpi)
        # remove svg after conversion
        try:
            os.remove(svg_path)
        except Exception:
            pass
        return png_path
    except Exception:
        # fallback: render PNG directly using graphviz
        try:
            dot2 = Digraph(format='png', comment=tag)
            dot2.attr(rankdir='LR')
            dot2.attr('node', shape='box', style='rounded,filled', fillcolor='lightgrey')
            for c in comps:
                dot2.node(str(c), label=str(c))
            for e in inters:
                dot2.edge(str(e.get("source")), str(e.get("target")), label=str(e.get("label","")))
            png_path = dot2.render(basepath, cleanup=True)
            return png_path
        except Exception:
            # last resort: return svg path
            return svg_path
