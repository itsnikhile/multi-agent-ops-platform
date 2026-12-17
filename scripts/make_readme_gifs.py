"""Generate the animated README GIFs.

Style: dark diagram with glowing agent nodes. A supervisor lights up,
workers fan out in parallel, pulses flow along the edges, completed
nodes stay lit with a check, and the reviewer loop sends weak work back.

Run: python scripts/make_readme_gifs.py
"""

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets"

# Logical canvas, rendered at 2x and downscaled for smooth glow.
W, H = 1200, 600
S = 2
FINAL = (960, 480)

BG_TOP = (7, 11, 24)
BG_BOTTOM = (13, 20, 38)
GRID = (30, 42, 66)
CARD = (17, 25, 43)
CARD_DIM = (13, 19, 34)
TEXT = (235, 242, 252)
MUTED = (148, 163, 188)
FAINT = (100, 116, 145)
GREEN = (52, 211, 153)
AMBER = (251, 191, 36)
RED = (248, 113, 113)
CYAN = (56, 199, 248)
VIOLET = (167, 139, 250)
BLUE = (96, 165, 250)
PINK = (244, 114, 182)
TEAL = (45, 212, 191)
ORANGE = (251, 146, 60)

FONT_DIRS = ["/usr/share/fonts/truetype/noto/", "/usr/share/fonts/truetype/dejavu/"]


def font(size, bold=False):
    names = ["NotoSans-Bold.ttf" if bold else "NotoSans-Regular.ttf",
             "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"]
    for folder in FONT_DIRS:
        for name in names:
            try:
                return ImageFont.truetype(folder + name, int(size * S))
            except OSError:
                continue
    return ImageFont.load_default()


def mix(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def rgba(color, alpha):
    return color + (int(alpha),)


def glow_layer(size, painter, blur):
    """Paint a glow on a quarter-size layer, blur it, scale back up.

    Full-canvas Gaussian blurs per node per frame are far too slow;
    glow is soft by nature, so quarter resolution loses nothing.
    """
    factor = 4
    small = Image.new("RGBA", (size[0] // factor, size[1] // factor), (0, 0, 0, 0))
    painter(ImageDraw.Draw(small), S / factor)
    small = small.filter(ImageFilter.GaussianBlur(max(blur / factor, 1)))
    return small.resize(size, Image.BILINEAR)


def background():
    column = Image.new("RGB", (1, H * S))
    px = column.load()
    for y in range(H * S):
        px[0, y] = mix(BG_TOP, BG_BOTTOM, y / (H * S))
    img = column.resize((W * S, H * S))

    def paint(gd, k):
        for cx, cy, r, color, alpha in [
            (300, 300, 330, (37, 99, 235), 46),
            (880, 180, 300, (124, 58, 237), 34),
            (980, 470, 280, (8, 145, 178), 30),
            (560, 520, 260, (13, 148, 136), 22),
        ]:
            gd.ellipse([(cx - r) * k, (cy - r) * k, (cx + r) * k, (cy + r) * k],
                       fill=rgba(color, alpha))

    img = Image.alpha_composite(img.convert("RGBA"),
                                glow_layer(img.size, paint, 90 * S))
    draw = ImageDraw.Draw(img)
    for x in range(40, W, 44):
        for y in range(120, H - 30, 44):
            draw.ellipse([(x - 1.4) * S, (y - 1.4) * S,
                          (x + 1.4) * S, (y + 1.4) * S], fill=rgba(GRID, 150))
    return img


BG_CACHE = background()


def bezier(p0, p1, p2, steps=60):
    pts = []
    for i in range(steps + 1):
        t = i / steps
        x = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t ** 2 * p2[0]
        y = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t ** 2 * p2[1]
        pts.append((x, y))
    return pts


def edge_points(a, b, bend=0):
    """Quadratic curve from node a to node b, trimmed to card edges."""
    ax, ay = a["c"]
    bx, by = b["c"]
    dx, dy = bx - ax, by - ay
    dist = max(math.hypot(dx, dy), 1)
    ux, uy = dx / dist, dy / dist
    trim_a = min(a["w"], a["h"]) / 2 + 34
    trim_b = min(b["w"], b["h"]) / 2 + 40
    p0 = (ax + ux * trim_a, ay + uy * trim_a)
    p2 = (bx - ux * trim_b, by - uy * trim_b)
    mx, my = (p0[0] + p2[0]) / 2, (p0[1] + p2[1]) / 2
    p1 = (mx - uy * bend, my + ux * bend)
    return bezier(p0, p1, p2)


def draw_edge(base, pts, color, active, t):
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    scaled = [(x * S, y * S) for x, y in pts]
    if active:
        def paint(gd, k):
            gd.line([(x * k, y * k) for x, y in pts],
                    fill=rgba(color, 130), width=max(int(9 * k), 2))
        layer = Image.alpha_composite(layer, glow_layer(base.size, paint, 5 * S))
        d = ImageDraw.Draw(layer)
        d.line(scaled, fill=rgba(color, 235), width=3 * S)
    else:
        d.line(scaled, fill=rgba((71, 85, 115), 130), width=2 * S)
    # Arrow head at the end.
    (x1, y1), (x2, y2) = pts[-4], pts[-1]
    ang = math.atan2(y2 - y1, x2 - x1)
    head = [(x2, y2),
            (x2 - 13 * math.cos(ang - 0.42), y2 - 13 * math.sin(ang - 0.42)),
            (x2 - 13 * math.cos(ang + 0.42), y2 - 13 * math.sin(ang + 0.42))]
    d.polygon([(x * S, y * S) for x, y in head],
              fill=rgba(color if active else (100, 116, 145), 255 if active else 170))
    if active:
        # Flowing pulses with a short trail.
        for k in range(3):
            pos = (t * 1.6 + k / 3) % 1.0
            for trail in range(7):
                p = pos - trail * 0.016
                if p < 0:
                    continue
                idx = min(int(p * (len(pts) - 1)), len(pts) - 1)
                x, y = pts[idx]
                r = 6.5 - trail * 0.75
                alpha = 255 - trail * 34
                d.ellipse([(x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S],
                          fill=rgba(mix(color, (255, 255, 255), 0.45), alpha))
    return Image.alpha_composite(base, layer)


def draw_icon(d, kind, cx, cy, color, alpha=255):
    """Small line icons, drawn by hand. No emojis."""
    c = rgba(color, alpha)
    wdt = max(int(2.6 * S), 2)
    if kind == "doc":
        d.rounded_rectangle([(cx - 11) * S, (cy - 14) * S, (cx + 11) * S, (cy + 14) * S],
                            4 * S, outline=c, width=wdt)
        for dy in (-6, 0, 6):
            d.line([(cx - 6) * S, (cy + dy) * S, (cx + 6) * S, (cy + dy) * S],
                   fill=c, width=wdt)
    elif kind == "hub":
        d.ellipse([(cx - 6) * S, (cy - 6) * S, (cx + 6) * S, (cy + 6) * S],
                  outline=c, width=wdt)
        for ang in (-2.4, -0.7, 0.7, 2.4):
            x, y = cx + 15 * math.cos(ang), cy + 15 * math.sin(ang)
            d.line([cx * S, cy * S, x * S, y * S], fill=c, width=wdt)
            d.ellipse([(x - 4) * S, (y - 4) * S, (x + 4) * S, (y + 4) * S], fill=c)
    elif kind == "search":
        d.ellipse([(cx - 13) * S, (cy - 13) * S, (cx + 7) * S, (cy + 7) * S],
                  outline=c, width=wdt)
        d.line([(cx + 5) * S, (cy + 5) * S, (cx + 15) * S, (cy + 15) * S],
               fill=c, width=int(3.4 * S))
    elif kind == "db":
        d.ellipse([(cx - 13) * S, (cy - 14) * S, (cx + 13) * S, (cy - 4) * S],
                  outline=c, width=wdt)
        d.line([(cx - 13) * S, (cy - 9) * S, (cx - 13) * S, (cy + 9) * S], fill=c, width=wdt)
        d.line([(cx + 13) * S, (cy - 9) * S, (cx + 13) * S, (cy + 9) * S], fill=c, width=wdt)
        d.arc([(cx - 13) * S, (cy + 4) * S, (cx + 13) * S, (cy + 14) * S],
              0, 180, fill=c, width=wdt)
        d.arc([(cx - 13) * S, (cy - 5) * S, (cx + 13) * S, (cy + 5) * S],
              0, 180, fill=c, width=wdt)
    elif kind == "bars":
        for i, hgt in enumerate((10, 18, 26)):
            x = cx - 14 + i * 11
            d.rounded_rectangle([x * S, (cy + 13 - hgt) * S, (x + 7) * S, (cy + 13) * S],
                                2 * S, fill=c)
    elif kind == "pen":
        d.line([(cx - 12) * S, (cy + 12) * S, (cx + 8) * S, (cy - 8) * S],
               fill=c, width=int(4 * S))
        d.polygon([((cx - 14) * S, (cy + 14) * S), ((cx - 5) * S, (cy + 13) * S),
                   ((cx - 13) * S, (cy + 5) * S)], fill=c)
        d.line([(cx + 4) * S, (cy - 12) * S, (cx + 12) * S, (cy - 4) * S],
               fill=c, width=wdt)
    elif kind == "shield":
        pts = [(cx, cy - 15), (cx + 12, cy - 9), (cx + 12, cy + 3),
               (cx, cy + 15), (cx - 12, cy + 3), (cx - 12, cy - 9)]
        d.polygon([(x * S, y * S) for x, y in pts], outline=c, width=wdt)
        d.line([(cx - 6) * S, cy * S, (cx - 1) * S, (cy + 6) * S], fill=c, width=wdt)
        d.line([(cx - 1) * S, (cy + 6) * S, (cx + 7) * S, (cy - 5) * S], fill=c, width=wdt)
    elif kind == "check":
        d.ellipse([(cx - 14) * S, (cy - 14) * S, (cx + 14) * S, (cy + 14) * S],
                  outline=c, width=wdt)
        d.line([(cx - 7) * S, cy * S, (cx - 2) * S, (cy + 6) * S], fill=c, width=int(3.2 * S))
        d.line([(cx - 2) * S, (cy + 6) * S, (cx + 8) * S, (cy - 6) * S], fill=c,
               width=int(3.2 * S))
    elif kind == "alert":
        d.polygon([(cx * S, (cy - 14) * S), ((cx + 14) * S, (cy + 11) * S),
                   ((cx - 14) * S, (cy + 11) * S)], outline=c, width=wdt)
        d.line([cx * S, (cy - 5) * S, cx * S, (cy + 4) * S], fill=c, width=int(3.2 * S))
        d.ellipse([(cx - 2) * S, (cy + 7) * S, (cx + 2) * S, (cy + 11) * S], fill=c)
    elif kind == "person":
        d.ellipse([(cx - 6) * S, (cy - 14) * S, (cx + 6) * S, (cy - 2) * S],
                  outline=c, width=wdt)
        d.arc([(cx - 13) * S, (cy - 1) * S, (cx + 13) * S, (cy + 17) * S],
              180, 360, fill=c, width=wdt)


def draw_node(base, node, state, t, badge=None, state_color=None):
    """state: future, active, done. Returns composited image."""
    cx, cy = node["c"]
    w, h = node["w"], node["h"]
    color = state_color or node["color"]
    pulse = 1 + 0.018 * math.sin(t * math.pi * 4) if state == "active" else 1
    w, h = w * pulse, h * pulse
    x0, y0, x1, y1 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2

    if state in ("active", "done"):
        strength = 150 if state == "active" else 80

        def paint(gd, k):
            gd.rounded_rectangle([x0 * k, y0 * k, x1 * k, y1 * k], 22 * k,
                                 fill=rgba(color, strength))

        base = Image.alpha_composite(base, glow_layer(base.size, paint, 16 * S))

    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    if state == "active":
        fill, border, bw = mix(CARD, color, 0.16), color, 3
    elif state == "done":
        fill, border, bw = mix(CARD, color, 0.08), mix(color, GREEN, 0.45), 2.4
    else:
        fill, border, bw = CARD_DIM, (52, 66, 92), 1.6
    d.rounded_rectangle([x0 * S, y0 * S, x1 * S, y1 * S], 22 * S,
                        fill=rgba(fill, 242), outline=rgba(border, 255),
                        width=max(int(bw * S), 2))
    # Icon in a soft disc on the left.
    ix, iy = x0 + 38, cy
    disc = mix(color, CARD, 0.72) if state != "future" else (30, 40, 60)
    d.ellipse([(ix - 24) * S, (iy - 24) * S, (ix + 24) * S, (iy + 24) * S],
              fill=rgba(disc, 255), outline=rgba(border, 200), width=max(int(1.4 * S), 2))
    draw_icon(d, node["icon"], ix, iy,
              color if state != "future" else FAINT)
    tx = x0 + 74
    label_color = TEXT if state != "future" else (170, 182, 205)

    def fitted(text, size, bold):
        fnt = font(size, bold=bold)
        while size > 12 and d.textlength(text, font=fnt) / S > w - 88:
            size -= 1
            fnt = font(size, bold=bold)
        return fnt

    d.text((tx * S, (cy - 24) * S), node["label"],
           font=fitted(node["label"], 21, True), fill=rgba(label_color, 255))
    d.text((tx * S, (cy + 4) * S), node["sub"],
           font=fitted(node["sub"], 15.5, False),
           fill=rgba(MUTED if state != "future" else FAINT, 255))
    if badge:
        bx, by = x1 - 4, y0 + 4
        badge_color = {"check": GREEN, "warn": AMBER, "block": RED}[badge]
        d.ellipse([(bx - 15) * S, (by - 15) * S, (bx + 15) * S, (by + 15) * S],
                  fill=rgba(badge_color, 255), outline=rgba((7, 11, 24), 255),
                  width=max(int(2.4 * S), 2))
        ink = (7, 20, 16)
        if badge == "check":
            d.line([(bx - 7) * S, by * S, (bx - 2) * S, (by + 6) * S],
                   fill=rgba(ink, 255), width=int(3.4 * S))
            d.line([(bx - 2) * S, (by + 6) * S, (bx + 8) * S, (by - 6) * S],
                   fill=rgba(ink, 255), width=int(3.4 * S))
        elif badge == "warn":
            d.text((bx * S, (by - 11) * S), "!", font=font(19, bold=True),
                   fill=rgba(ink, 255), anchor="ma")
        else:
            d.line([(bx - 6) * S, (by - 6) * S, (bx + 6) * S, (by + 6) * S],
                   fill=rgba((40, 8, 8), 255), width=int(3.6 * S))
            d.line([(bx + 6) * S, (by - 6) * S, (bx - 6) * S, (by + 6) * S],
                   fill=rgba((40, 8, 8), 255), width=int(3.6 * S))
    return Image.alpha_composite(base, layer)


def header(img, title, subtitle, chip=None):
    d = ImageDraw.Draw(img)
    d.text((48 * S, 34 * S), title, font=font(36, bold=True), fill=rgba(TEXT, 255))
    d.text((50 * S, 84 * S), subtitle, font=font(18), fill=rgba(MUTED, 255))
    if chip:
        fnt = font(16.5, bold=True)
        tw = d.textlength(chip, font=fnt) / S
        x1, y0 = W - 48, 40
        x0 = x1 - tw - 36
        d.rounded_rectangle([x0 * S, y0 * S, x1 * S, (y0 + 40) * S], 20 * S,
                            fill=rgba(mix(CARD, GREEN, 0.14), 235),
                            outline=rgba(mix(GREEN, CARD, 0.35), 255),
                            width=max(int(1.6 * S), 2))
        d.ellipse([(x0 + 14) * S, (y0 + 15) * S, (x0 + 24) * S, (y0 + 25) * S],
                  fill=rgba(GREEN, 255))
        d.text(((x0 + 32) * S, (y0 + 8) * S), chip, font=fnt, fill=rgba(TEXT, 255))
    return img


def status_pill(img, text, color, progress):
    d = ImageDraw.Draw(img)
    fnt = font(20, bold=True)
    tw = d.textlength(text, font=fnt) / S
    cx, cy = W / 2, H - 42
    x0, x1 = cx - tw / 2 - 30, cx + tw / 2 + 30
    def paint(gd, k):
        gd.rounded_rectangle([x0 * k, (cy - 24) * k, x1 * k, (cy + 24) * k],
                             24 * k, fill=rgba(color, 90))

    img = Image.alpha_composite(img, glow_layer(img.size, paint, 12 * S))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([x0 * S, (cy - 24) * S, x1 * S, (cy + 24) * S], 24 * S,
                        fill=rgba(mix(CARD, color, 0.13), 245),
                        outline=rgba(color, 255), width=max(int(2 * S), 2))
    d.ellipse([(x0 + 18) * S, (cy - 5) * S, (x0 + 28) * S, (cy + 5) * S],
              fill=rgba(color, 255))
    d.text(((cx + 12) * S, cy * S), text, font=fnt, fill=rgba(TEXT, 255),
           anchor="mm")
    # Progress track under the pill.
    track_w = 360
    tx0 = cx - track_w / 2
    d.rounded_rectangle([tx0 * S, (H - 10) * S, (tx0 + track_w) * S, (H - 6) * S],
                        2 * S, fill=rgba((40, 52, 78), 255))
    d.rectangle([tx0 * S, (H - 10) * S,
                 (tx0 + max(track_w * progress, 3)) * S, (H - 6) * S],
                fill=rgba(color, 255))
    return img


def render(nodes, edges, phases, title, subtitle, chip=None):
    frames = []
    total = sum(p["frames"] for p in phases)
    done_frames = 0
    for phase in phases:
        for i in range(phase["frames"]):
            t = i / max(phase["frames"] - 1, 1)
            img = BG_CACHE.copy()
            active_edges = phase.get("edges", ())
            for name, a, b, bend, color in edges:
                pts = edge_points(nodes[a], nodes[b], bend)
                img = draw_edge(img, pts, color, name in active_edges, t)
            for node_id, node in nodes.items():
                if node_id in phase.get("active", ()):
                    state = "active"
                elif node_id in phase.get("done", ()):
                    state = "done"
                else:
                    state = "future"
                badge = phase.get("badges", {}).get(node_id)
                if state == "done" and badge is None:
                    badge = "check"
                img = draw_node(img, node, state, t, badge,
                                phase.get("colors", {}).get(node_id))
            img = header(img, title, subtitle, chip)
            progress = (done_frames + i + 1) / total
            img = status_pill(img, phase["status"],
                              phase.get("status_color", CYAN), progress)
            frames.append(img.convert("RGB").resize(FINAL, Image.LANCZOS))
        done_frames += phase["frames"]
    return frames


def save(name, frames, duration=100):
    OUT.mkdir(parents=True, exist_ok=True)
    palette = frames[len(frames) // 2].quantize(colors=128, method=Image.MEDIANCUT)
    quantized = [f.quantize(palette=palette, dither=Image.NONE)
                 for f in frames]
    quantized[0].save(OUT / name, save_all=True, append_images=quantized[1:],
                      duration=duration, loop=0, optimize=True)
    size = (OUT / name).stat().st_size
    print(f"wrote {OUT / name} frames={len(frames)} bytes={size}")


def node(label, sub, cx, cy, w, h, color, icon):
    return {"label": label, "sub": sub, "c": (cx, cy), "w": w, "h": h,
            "color": color, "icon": icon}


def how_it_works():
    nodes = {
        "task": node("Task", "ops report", 100, 315, 168, 96, BLUE, "doc"),
        "supervisor": node("Supervisor", "plans task graph", 292, 315, 196, 106,
                           VIOLET, "hub"),
        "research": node("Research", "cited sources", 512, 190, 196, 100,
                         CYAN, "search"),
        "data": node("Data", "read only SQL", 512, 440, 196, 100, TEAL, "db"),
        "analysis": node("Analysis", "checks totals", 712, 315, 188, 100,
                         ORANGE, "bars"),
        "writer": node("Writer", "evidence only", 912, 190, 188, 100, PINK, "pen"),
        "reviewer": node("Reviewer", "scores claims", 912, 440, 188, 100,
                         AMBER, "shield"),
        "report": node("Report", "approved, cited", 1092, 315, 176, 100,
                       GREEN, "check"),
    }
    edges = [
        ("task-sup", "task", "supervisor", 0, BLUE),
        ("sup-res", "supervisor", "research", -26, CYAN),
        ("sup-data", "supervisor", "data", 26, TEAL),
        ("res-ana", "research", "analysis", -20, CYAN),
        ("data-ana", "data", "analysis", 20, TEAL),
        ("ana-wri", "analysis", "writer", -18, PINK),
        ("wri-rev", "writer", "reviewer", 0, AMBER),
        ("rev-rep", "reviewer", "report", 22, GREEN),
    ]
    phases = [
        {"frames": 6, "active": ("task",), "edges": ("task-sup",),
         "status": "A business task comes in", "status_color": BLUE},
        {"frames": 8, "active": ("supervisor",), "done": ("task",),
         "edges": ("sup-res", "sup-data"),
         "status": "Supervisor plans the task graph", "status_color": VIOLET},
        {"frames": 12, "active": ("research", "data"),
         "done": ("task", "supervisor"),
         "edges": ("sup-res", "sup-data", "res-ana", "data-ana"),
         "status": "Research and data run in parallel", "status_color": CYAN},
        {"frames": 8, "active": ("analysis",),
         "done": ("task", "supervisor", "research", "data"),
         "edges": ("res-ana", "data-ana", "ana-wri"),
         "status": "Analysis checks the numbers", "status_color": ORANGE},
        {"frames": 7, "active": ("writer",),
         "done": ("task", "supervisor", "research", "data", "analysis"),
         "edges": ("ana-wri", "wri-rev"),
         "status": "Writer drafts from evidence only", "status_color": PINK},
        {"frames": 7, "active": ("reviewer",),
         "done": ("task", "supervisor", "research", "data", "analysis", "writer"),
         "edges": ("wri-rev", "rev-rep"),
         "status": "Reviewer scores every claim", "status_color": AMBER},
        {"frames": 11, "active": ("report",),
         "done": ("task", "supervisor", "research", "data", "analysis",
                  "writer", "reviewer"),
         "edges": ("rev-rep",),
         "status": "Human approves. Report is ready.", "status_color": GREEN},
    ]
    frames = render(nodes, edges, phases, "Multi-Agent Ops Platform",
                    "Supervisor, parallel workers, reviewer, human approval",
                    chip="Eval gate: 28 of 29 passed (96.5%)")
    save("how-it-works.gif", frames)


def review_retry():
    nodes = {
        "research": node("Research", "searches docs", 205, 315, 210, 106,
                         CYAN, "search"),
        "reviewer": node("Reviewer", "scores evidence", 545, 315, 216, 110,
                         AMBER, "shield"),
        "claim": node("Unsupported claim", "no source in evidence", 800, 170,
                      248, 92, RED, "alert"),
        "approval": node("Human approval", "before any write", 800, 462,
                         232, 92, VIOLET, "person"),
        "report": node("Report", "approved, cited", 1045, 315, 196, 104,
                       GREEN, "check"),
    }
    edges = [
        ("res-rev", "research", "reviewer", -64, CYAN),
        ("rev-res", "reviewer", "research", -64, AMBER),
        ("claim-rev", "claim", "reviewer", 30, RED),
        ("rev-app", "reviewer", "approval", 24, VIOLET),
        ("app-rep", "approval", "report", 26, GREEN),
    ]
    phases = [
        {"frames": 8, "active": ("research",), "edges": ("res-rev",),
         "badges": {"research": "warn"}, "colors": {"research": AMBER},
         "status": "Research returns thin evidence", "status_color": AMBER},
        {"frames": 9, "active": ("reviewer",), "edges": ("rev-res",),
         "badges": {"research": "warn"}, "colors": {"research": AMBER},
         "status": "Reviewer: evidence too thin", "status_color": AMBER},
        {"frames": 10, "active": ("research",), "edges": ("rev-res", "res-rev"),
         "status": "Sent back for one wider search", "status_color": CYAN},
        {"frames": 8, "active": ("reviewer",), "done": ("research",),
         "edges": ("res-rev",), "colors": {"reviewer": GREEN},
         "status": "Reviewer passes the evidence", "status_color": GREEN},
        {"frames": 9, "active": ("claim", "reviewer"),
         "done": ("research",), "edges": ("claim-rev",),
         "badges": {"claim": "block"}, "colors": {"reviewer": GREEN},
         "status": "Unsupported claim blocked", "status_color": RED},
        {"frames": 8, "active": ("approval",),
         "done": ("research", "reviewer"), "edges": ("rev-app", "app-rep"),
         "badges": {"claim": "block"},
         "status": "Writes pause for human approval", "status_color": VIOLET},
        {"frames": 11, "active": ("report",),
         "done": ("research", "reviewer", "approval"), "edges": ("app-rep",),
         "badges": {"claim": "block"},
         "status": "Approved report, citations intact", "status_color": GREEN},
    ]
    frames = render(nodes, edges, phases, "Review and Retry Loop",
                    "Weak evidence goes back. Unsupported claims stop here.",
                    chip="Eval gate: 28 of 29 passed (96.5%)")
    save("review-retry.gif", frames)


if __name__ == "__main__":
    how_it_works()
    review_retry()
