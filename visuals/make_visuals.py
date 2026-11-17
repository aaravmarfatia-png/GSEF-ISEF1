"""Draws the two project visuals for the poster and README.

    python visuals/make_visuals.py

Writes 300 dpi PNGs (for printing) and vector PDFs into this folder:
    system_architecture.png / .pdf
    scan_to_alert.png / .pdf

Both describe how the system works; neither shows measured results.
"""

import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

INK, INK_2, MUTED = "#0b0b0b", "#52514e", "#898781"
SURFACE, PANEL, GRID = "#fcfcfb", "#f4f3ef", "#e1e0d9"
BLUE = "#2a78d6"            # hardware and system
SPIRULINA = "#1baf7a"       # Arthrospira platensis
CHLORELLA = "#eb6834"       # Chlorella vulgaris
OKAY, CRITICAL = "#0ca30c", "#d03b3b"


def tint(hex_color, amount):
    """Mix a colour with white; amount 0 = white, 1 = the colour."""
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    mix = [round(255 - (255 - c) * amount) for c in (r, g, b)]
    return "#%02x%02x%02x" % tuple(mix)


def canvas(title, subtitle):
    fig = plt.figure(figsize=(16, 9), facecolor=SURFACE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(0.45, 8.55, title, fontsize=26, fontweight="bold", color=INK, va="center")
    ax.text(0.45, 8.05, subtitle, fontsize=14, color=INK_2, va="center")
    return fig, ax


def box(ax, x, y, w, h, title, lines=(), color=BLUE, fill=0.10, title_size=13, body_size=10.5, lw=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                facecolor=tint(color, fill), edgecolor=color, linewidth=lw, zorder=2))
    top = y + h - 0.2
    ax.text(x + w / 2, top, title, ha="center", va="top", fontsize=title_size, fontweight="bold",
            color=INK, zorder=3)
    for i, line in enumerate(lines):
        ax.text(x + w / 2, top - 0.36 - i * 0.27, line, ha="center", va="top", fontsize=body_size,
                color=INK_2, zorder=3)


def arrow(ax, start, end, label=None, color=INK_2, label_offset=(0, 0.16), both=False, dashed=False,
          rad=0.0, label_size=10, ha="center"):
    style = "<|-|>" if both else "-|>"
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=18, color=color, linewidth=1.8,
                                 linestyle=(0, (4, 3)) if dashed else "-",
                                 connectionstyle=f"arc3,rad={rad}", zorder=4, shrinkA=2, shrinkB=2))
    if label:
        mx, my = (start[0] + end[0]) / 2 + label_offset[0], (start[1] + end[1]) / 2 + label_offset[1]
        ax.text(mx, my, label, ha=ha, va="bottom", fontsize=label_size, color=INK_2, zorder=5,
                bbox=dict(boxstyle="round,pad=0.15", facecolor=SURFACE, edgecolor="none"))


def legend_chip(ax, x, y, color, label):
    ax.add_patch(Rectangle((x, y - 0.09), 0.28, 0.18, facecolor=color, edgecolor="none"))
    ax.text(x + 0.4, y, label, fontsize=11, color=INK_2, va="center")


def footer(ax, items):
    x = 0.45
    width = (16 - 0.9 - 0.3 * (len(items) - 1)) / len(items)
    for text in items:
        ax.add_patch(FancyBboxPatch((x, 0.3), width, 0.62, boxstyle="round,pad=0,rounding_size=0.1",
                                    facecolor=PANEL, edgecolor=GRID, linewidth=1))
        ax.text(x + width / 2, 0.61, text, ha="center", va="center", fontsize=11.5, color=INK)
        x += width + 0.3


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"), dpi=300, facecolor=SURFACE)
    plt.close(fig)


# Visual 1 -------------------------------------------------------------------

def system_architecture():
    fig, ax = canvas("BioScan: how the system fits together",
                     "An offline edge-AI monitor that finds Chlorella vulgaris contamination "
                     "in Arthrospira platensis (Spirulina) cultures")

    # Left column: optics and motion hardware
    box(ax, 0.45, 5.95, 3.3, 1.55, "USB webcam", ["on the microscope eyepiece", "640 × 480 frames"])
    box(ax, 0.45, 3.65, 3.3, 1.75, "Microscope + XY stage", ["hemocytometer slide", "~400× magnification",
                                                              "5 × 5 grid of fields"])
    box(ax, 0.45, 1.35, 3.3, 1.75, "2 × stepper motors", ["28BYJ-48 + ULN2003 drivers", "X and Y axes",
                                                          "half-step drive"])
    box(ax, 4.25, 1.35, 2.15, 1.75, "Raspberry Pi Pico", ["MicroPython", "travel limits", "position memory"],
        title_size=12, body_size=10)

    # Raspberry Pi 4 container with the software inside
    ax.add_patch(FancyBboxPatch((6.85, 1.2), 4.75, 6.45, boxstyle="round,pad=0,rounding_size=0.18",
                                facecolor=tint(BLUE, 0.05), edgecolor=BLUE, linewidth=2.5, zorder=1))
    ax.text(9.225, 7.42, "Raspberry Pi 4  ·  runs fully offline", ha="center", va="center", fontsize=13.5,
            fontweight="bold", color=BLUE)
    box(ax, 7.1, 6.3, 4.25, 0.8, "Frame capture", ["letterboxed to the model's input size"], fill=0.06,
        title_size=11.5, body_size=10)
    box(ax, 7.1, 4.75, 2.05, 1.2, "Spirulina model", ["YOLOv8-OBB", "8-bit TFLite"], color=SPIRULINA,
        fill=0.16, title_size=11.5, body_size=10)
    box(ax, 9.3, 4.75, 2.05, 1.2, "Chlorella model", ["YOLOv8", "8-bit TFLite"], color=CHLORELLA,
        fill=0.16, title_size=11.5, body_size=10)
    box(ax, 7.1, 3.55, 4.25, 0.85, "Merge and count", ["cells both models claim are counted once"],
        fill=0.06, title_size=11.5, body_size=10)
    box(ax, 7.1, 2.4, 4.25, 0.85, "Contamination check", ["C ÷ (A + C)  ≥  2 %  →  critical"],
        fill=0.06, title_size=11.5, body_size=10)
    box(ax, 7.1, 1.4, 4.25, 0.72, "Supervisor", [], fill=0.06, title_size=11.5)
    ax.text(9.225, 1.62, "self-check · retries · logs · starts on power-up", ha="center", va="center",
            fontsize=9.5, color=INK_2, zorder=3)
    arrow(ax, (9.225, 6.3), (8.125, 5.95))
    arrow(ax, (9.225, 6.3), (10.325, 5.95))
    arrow(ax, (8.125, 4.75), (8.6, 4.4))
    arrow(ax, (10.325, 4.75), (9.85, 4.4))
    arrow(ax, (9.225, 3.55), (9.225, 3.25))

    # Right column: outputs
    box(ax, 12.15, 5.6, 3.4, 1.9, "Local display", ["live video with cell boxes", "culture health: OKAY / CRITICAL",
                                                    "hardware problems and self-check"])
    box(ax, 12.15, 3.2, 3.4, 1.9, "Email alert", ["sent when contamination ≥ 2 %", "queued on the SD card",
                                                  "if there is no internet"])
    box(ax, 12.15, 1.35, 3.4, 1.35, "SD card", ["rotating logs", "monthly results (CSV)"])

    # Connections
    arrow(ax, (3.75, 6.72), (7.1, 6.72), "USB video", label_offset=(0, 0.1))
    arrow(ax, (2.1, 5.4), (2.1, 5.95), "image", label_offset=(0.62, -0.2), label_size=9.5)
    arrow(ax, (2.1, 3.1), (2.1, 3.65), "moves slide", label_offset=(0.8, -0.2), label_size=9.5)
    arrow(ax, (4.25, 2.22), (3.75, 2.22), "GPIO", label_offset=(0, 0.08), label_size=9.5)
    arrow(ax, (6.4, 1.76), (7.1, 1.76), both=True)
    ax.text(5.33, 3.62, "USB serial to the Pi 4:\n“MOVE dx dy”  →  “OK x y”", ha="center", va="center",
            fontsize=9.5, color=INK_2, linespacing=1.35)
    arrow(ax, (11.6, 6.55), (12.15, 6.55), "HDMI", label_offset=(0, 0.1), label_size=9.5)
    arrow(ax, (11.6, 4.15), (12.15, 4.15), "SMTP", label_offset=(0, 0.1), label_size=9.5)
    arrow(ax, (11.6, 2.02), (12.15, 2.02))

    legend_chip(ax, 12.15, 7.85, SPIRULINA, "Arthrospira (Spirulina)")
    legend_chip(ax, 14.3, 7.85, CHLORELLA, "Chlorella")

    footer(ax, ["Each pass: 25 fields, stage returns to the start",
                "Alert threshold: 2 % contamination",
                "No laptop, keyboard or internet needed"])
    save(fig, "system_architecture")


# Visual 2 -------------------------------------------------------------------

def filament(ax, x0, y0, length, angle_deg, color, amp=0.06, turns=5, lw=3.2):
    a = math.radians(angle_deg)
    pts = []
    for i in range(61):
        t = i / 60
        along = t * length
        wave = amp * math.sin(t * turns * 2 * math.pi)
        pts.append((x0 + along * math.cos(a) - wave * math.sin(a), y0 + along * math.sin(a) + wave * math.cos(a)))
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, linewidth=lw, solid_capstyle="round", zorder=4)
    # rotated box around it, as the OBB model reports
    half_w = amp + 0.07
    c, s = math.cos(a), math.sin(a)
    corners = [(x0 - 0.05 * c - (-half_w) * s, y0 - 0.05 * s + (-half_w) * c),
               (x0 + (length + 0.05) * c - (-half_w) * s, y0 + (length + 0.05) * s + (-half_w) * c),
               (x0 + (length + 0.05) * c - half_w * s, y0 + (length + 0.05) * s + half_w * c),
               (x0 - 0.05 * c - half_w * s, y0 - 0.05 * s + half_w * c)]
    ax.add_patch(Polygon(corners, closed=True, fill=False, edgecolor=color, linewidth=1.4, linestyle=(0, (3, 2)),
                         zorder=5))


def chlorella(ax, x, y, r, color):
    ax.add_patch(Circle((x, y), r, facecolor=tint(color, 0.85), edgecolor=color, linewidth=1.2, zorder=4))
    ax.add_patch(Rectangle((x - r - 0.06, y - r - 0.06), 2 * r + 0.12, 2 * r + 0.12, fill=False, edgecolor=color,
                           linewidth=1.4, linestyle=(0, (3, 2)), zorder=5))


def panel(ax, x, w, number, title):
    ax.add_patch(FancyBboxPatch((x, 1.25), w, 6.3, boxstyle="round,pad=0,rounding_size=0.18",
                                facecolor=PANEL, edgecolor=GRID, linewidth=1.2, zorder=0))
    ax.add_patch(Circle((x + 0.42, 7.08), 0.25, facecolor=BLUE, edgecolor="none", zorder=2))
    ax.text(x + 0.42, 7.08, str(number), ha="center", va="center", fontsize=14, fontweight="bold",
            color="white", zorder=3)
    ax.text(x + 0.82, 7.08, title, ha="left", va="center", fontsize=16, fontweight="bold", color=INK)


def scan_to_alert():
    fig, ax = canvas("From slide to alert",
                     "How one scan pass turns 25 microscope fields into a culture-health decision")

    # Panel 1: serpentine survey of the hemocytometer grid
    panel(ax, 0.45, 4.75, 1, "Survey 25 fields")
    gx, gy, cell = 1.25, 2.15, 0.76
    for i in range(6):
        ax.plot([gx, gx + 5 * cell], [gy + i * cell, gy + i * cell], color=MUTED, linewidth=1, zorder=1)
        ax.plot([gx + i * cell, gx + i * cell], [gy, gy + 5 * cell], color=MUTED, linewidth=1, zorder=1)
    centres = []
    for row in range(5):
        cols = range(5) if row % 2 == 0 else range(4, -1, -1)
        for col in cols:
            centres.append((gx + (col + 0.5) * cell, gy + (4 - row + 0.5) * cell))
    for (x1, y1), (x2, y2) in zip(centres, centres[1:]):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11, color=BLUE,
                                     linewidth=1.6, shrinkA=9, shrinkB=9, zorder=3))
    for n, (x, y) in enumerate(centres, start=1):
        start = n == 1
        ax.add_patch(Circle((x, y), 0.17, facecolor=BLUE if start else SURFACE, edgecolor=BLUE, linewidth=1.4,
                            zorder=4))
        ax.text(x, y, str(n), ha="center", va="center", fontsize=8.5, fontweight="bold",
                color="white" if start else BLUE, zorder=5)
    (x25, y25), (x1, y1) = centres[-1], centres[0]
    below, left = gy - 0.22, gx - 0.25
    ax.plot([x25, x25, left, left], [y25 - 0.17, below, below, y1], color=INK_2, linewidth=1.5,
            linestyle=(0, (4, 3)), zorder=3)
    ax.add_patch(FancyArrowPatch((left, y1), (x1 - 0.17, y1), arrowstyle="-|>", mutation_scale=14, color=INK_2,
                                 linewidth=1.5, shrinkA=0, shrinkB=1, zorder=3))
    ax.text(left - 0.08, gy + 2.5 * cell, "back to start", rotation=90, ha="right", va="center", fontsize=9.5,
            color=INK_2)
    ax.text(2.9, 1.5, "Serpentine path; the stage returns to field 1 after each pass",
            ha="center", va="center", fontsize=10.5, color=INK_2)

    # Panel 2: two models on one field
    panel(ax, 5.6, 4.85, 2, "Detect cells in each field")
    fx, fy, fw, fh = 5.95, 3.55, 4.15, 3.05
    ax.add_patch(Rectangle((fx, fy), fw, fh, facecolor="#fbfbf6", edgecolor=INK_2, linewidth=1.2, zorder=1))
    filament(ax, 6.2, 5.9, 1.9, -12, SPIRULINA)
    filament(ax, 6.35, 4.2, 1.6, 22, SPIRULINA)
    filament(ax, 8.25, 6.15, 1.55, -38, SPIRULINA)
    filament(ax, 8.4, 4.0, 1.4, 8, SPIRULINA)
    chlorella(ax, 7.75, 5.1, 0.13, CHLORELLA)
    chlorella(ax, 9.75, 4.75, 0.11, CHLORELLA)
    ax.text(fx + fw / 2, fy - 0.2, "Illustration of one field (not real data)", ha="center", va="top",
            fontsize=9.5, color=MUTED, style="italic")
    ax.text(5.95, 2.82, "Spirulina model", fontsize=11.5, fontweight="bold", color=SPIRULINA)
    ax.text(7.6, 2.82, "rotated boxes fit long filaments", fontsize=10.5, color=INK_2)
    ax.text(5.95, 2.42, "Chlorella model", fontsize=11.5, fontweight="bold", color=CHLORELLA)
    ax.text(7.6, 2.42, "boxes around round cells", fontsize=10.5, color=INK_2)
    ax.text(5.95, 1.85, "Both run on every field. If either fails,\nthe field is skipped so the ratio stays fair.",
            fontsize=10.5, color=INK, va="center", linespacing=1.35)

    # Panel 3: the decision
    panel(ax, 10.85, 4.7, 3, "Decide")
    ax.text(13.2, 6.2, "contamination  =", ha="right", va="center", fontsize=15, color=INK)
    ax.text(14.25, 6.45, "C", ha="center", va="center", fontsize=17, fontweight="bold", color=CHLORELLA)
    ax.plot([13.4, 15.1], [6.2, 6.2], color=INK, linewidth=1.5)
    ax.text(13.72, 5.93, "A", ha="center", va="center", fontsize=17, fontweight="bold", color=SPIRULINA)
    ax.text(14.25, 5.93, "+", ha="center", va="center", fontsize=15, color=INK)
    ax.text(14.75, 5.93, "C", ha="center", va="center", fontsize=17, fontweight="bold", color=CHLORELLA)
    ax.text(13.2, 5.4, "A = Arthrospira cells, C = Chlorella cells, totalled over all 25 fields",
            ha="center", va="center", fontsize=9.5, color=INK_2)

    # threshold scale 0 to 5 %
    sx, sw, sy = 11.3, 3.85, 4.45
    scale = sw / 5
    ax.add_patch(Rectangle((sx, sy), 2 * scale, 0.32, facecolor=tint(OKAY, 0.25), edgecolor="none"))
    ax.add_patch(Rectangle((sx + 2 * scale, sy), 3 * scale, 0.32, facecolor=tint(CRITICAL, 0.25), edgecolor="none"))
    ax.plot([sx + 2 * scale] * 2, [sy - 0.12, sy + 0.44], color=INK, linewidth=2)
    for pct in range(6):
        ax.text(sx + pct * scale, sy - 0.2, f"{pct}%", ha="center", va="top", fontsize=9.5, color=INK_2)
    ax.text(sx + 2 * scale, sy + 0.55, "alert limit 2 %", ha="center", va="bottom", fontsize=10.5,
            fontweight="bold", color=INK)
    ax.text(sx + scale, sy + 0.16, "OKAY", ha="center", va="center", fontsize=11, fontweight="bold", color="#075f07")
    ax.text(sx + 3.5 * scale, sy + 0.16, "CRITICAL", ha="center", va="center", fontsize=11, fontweight="bold",
            color="#8f1f1f")

    rows = [("below 2 %", "OKAY", "#075f07", "shown on the display"),
            ("2 % or more", "CRITICAL", "#8f1f1f", "display + email alert"),
            ("no cells found", "NO CELLS", INK_2, "never shown as healthy")]
    for i, (when, word, color, what) in enumerate(rows):
        y = 3.4 - i * 0.5
        ax.text(11.1, y, when, fontsize=10.5, color=INK_2, va="center")
        ax.text(12.45, y, word, fontsize=11, fontweight="bold", color=color, va="center")
        ax.text(13.55, y, what, fontsize=9.5, color=INK_2, va="center")
    ax.text(13.2, 2.0, "With no internet, the email waits in a queue and is sent later.", ha="center",
            va="center", fontsize=9.5, color=INK_2)
    ax.text(13.2, 1.55, "Example: 49 A + 1 C  →  1 ÷ 50 = 2.00 %  →  CRITICAL", ha="center", va="center",
            fontsize=10, color=INK, bbox=dict(boxstyle="round,pad=0.3", facecolor=SURFACE, edgecolor=GRID))

    # Flow between panels
    arrow(ax, (5.2, 4.4), (5.6, 4.4), color=BLUE)
    arrow(ax, (10.45, 4.4), (10.85, 4.4), color=BLUE)

    footer(ax, ["Two YOLOv8 models, 8-bit, on a Raspberry Pi 4",
                "Contamination is pooled over the whole pass, not one field",
                "Results logged on the SD card every pass"])
    save(fig, "scan_to_alert")


if __name__ == "__main__":
    system_architecture()
    scan_to_alert()
    print("Wrote system_architecture and scan_to_alert (.png and .pdf) to", HERE)
