"""Draw the two README figures from results/results.json.

    python3 tools/chart.py
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEEN = [("amnesia", "amnesia"), ("lost_tail", "lost tail"),
        ("false_ack", "false ack"), ("corrupt_entry", "corrupt entry")]
NEW = [("early_commit", "early commit (new)"), ("forgot_vote", "forgot vote (new)")]
SERIES = [("rules", "rules", "#257de0"), ("gbt", "boosted trees", "#00956f"),
          ("cnn", "CNN", "#f47230"), ("logreg", "logistic regression", "#8a5cd1")]
W, LEFT, BAR, GAP, GROUP = 1000, 160, 13, 2, 16
PLOT = W - LEFT - 70


def text(x, y, s, size=13, fill="#191919", weight=400, anchor="start"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{s}</text>')


def line(x1, y1, x2, y2, stroke, width=1, dash=""):
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{width}"{extra}/>')


def save(name, body, height):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" width="{W}" '
           f'height="{height}" font-family="Inter, system-ui, -apple-system, Segoe UI, sans-serif">'
           f'<rect width="100%" height="100%" fill="#ffffff"/>' + "".join(body) + "</svg>\n")
    out = ROOT / "docs/img"
    out.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(svg, encoding="utf-8")


def legend(y, series):
    out, x = [], 20
    for _, label, colour in series:
        out.append(f'<rect x="{x}" y="{y}" width="12" height="12" rx="3" fill="{colour}"/>')
        out.append(text(x + 18, y + 11, label, 12))
        x += 40 + len(label) * 7
    return out


def panel(y, title, faults, value):
    """Horizontal bars with their 95% interval as a thin line."""
    out = [text(20, y, title, 14, weight=700)]
    y += 14
    top = y
    bottom = top + len(faults) * (len(SERIES) * (BAR + GAP) + GROUP) - GROUP
    for share in (0, 25, 50, 75, 100):
        x = LEFT + PLOT * share / 100
        out.append(line(x, top, x, bottom, "#e8e8e8"))
        out.append(text(x, bottom + 16, f"{share}%", 11, "#666666", anchor="middle"))
    for key, label in faults:
        out.append(text(LEFT - 10, y + 2 * (BAR + GAP) + 3, label, anchor="end"))
        for name, _, colour in SERIES:
            v, low, high = value(name, key)
            out.append(f'<rect x="{LEFT}" y="{y}" width="{PLOT * v:.1f}" height="{BAR}" fill="{colour}"/>')
            mid = y + BAR / 2
            out.append(line(LEFT + PLOT * low, mid, LEFT + PLOT * high, mid, "#191919"))
            for end in (low, high):
                out.append(line(LEFT + PLOT * end, mid - 4, LEFT + PLOT * end, mid + 4, "#191919"))
            out.append(text(LEFT + PLOT * max(v, high) + 6, y + BAR - 2, f"{v * 100:.0f}%", 11, "#666666"))
            y += BAR + GAP
        y += GROUP
    return out, bottom + 16


def caught_by_fault(r):
    body = [text(20, 28, "Share of faulty runs caught, by kind of fault", 18, weight=700),
            text(20, 48, "Test runs. Models alarm at 1 false alarm in 1000, set on calibration runs. "
                         "Lines are 95% intervals.", 12, "#666666")]
    body += legend(60, SERIES)
    part, y = panel(100, "Models trained on this kind", SEEN,
                    lambda m, f: r["methods"][m]["points"]["low"]["per_fault"][f])
    body += part
    part, y = panel(y + 34, "Models never saw this kind (rules are not trained)", SEEN + NEW,
                    lambda m, f: r["unseen"][m]["low"][f]["caught"])
    body += part
    save("caught-by-fault.svg", body, y + 16)


def precision_curve(r):
    """Precision against how rare faults are, from each method's two measured rates."""
    height, top, bottom, left, right = 520, 112, 450, 70, 760
    body = [text(20, 28, "When faults are rare, false alarms decide", 18, weight=700),
            text(20, 48, "Share of alarms that are real. Solid: alarm at 1 false alarm in 1000. "
                         "Dashed: at 5 in 100. Measured rates, then Bayes' rule.", 12, "#666666")]
    body += legend(62, SERIES)

    def x_of(p):  # log scale from 1 in 10000 to 1 in 10
        return left + (right - left) * (math.log10(p) + 4) / 3

    def y_of(v):
        return bottom - (bottom - top) * v

    for share in (0, 25, 50, 75, 100):
        body.append(line(left, y_of(share / 100), right, y_of(share / 100), "#e8e8e8"))
        body.append(text(left - 8, y_of(share / 100) + 4, f"{share}%", 11, "#666666", anchor="end"))
    for p, label in ((1e-4, "1 in 10000"), (1e-3, "1 in 1000"), (1e-2, "1 in 100"), (1e-1, "1 in 10")):
        body.append(line(x_of(p), top, x_of(p), bottom, "#e8e8e8"))
        body.append(text(x_of(p), bottom + 18, label, 11, "#666666", anchor="middle"))
    body.append(text((left + right) / 2, bottom + 42, "share of runs that are faulty", 12, "#666666",
                     anchor="middle"))
    grid = [10 ** (-4 + i / 20) for i in range(61)]

    def path(recall, alarms):
        return [(x_of(p), y_of(p * recall / (p * recall + (1 - p) * alarms))) for p in grid]

    def d(points):
        return "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in points)

    ends = []
    for name, label, colour in SERIES:
        for point, dash in (("low", ""), ("val5", "6 4")):
            v = r["methods"][name]["points"].get(point)
            if not v:
                continue
            recall, alarms = v["caught"][0], v["false_alarms"][0]
            if alarms == 0:  # no false alarm seen: shade down to the worst case the data allows
                worst = path(v["caught"][1], v["false_alarms"][2])
                body.append(f'<path fill="{colour}" fill-opacity="0.12" d="{d(path(recall, 0))}'
                            f'L{d(worst[::-1])[1:]}Z"/>')
            points = path(recall, alarms)
            extra = f' stroke-dasharray="{dash}"' if dash else ""
            body.append(f'<path fill="none" stroke="{colour}" stroke-width="2"{extra} d="{d(points)}"/>')
            if point == "low" or name == "cnn":
                ends.append((points[20][1], colour, label, point, v))  # value at 1 in 1000
    body.append(text(780, top + 4, "at 1 in 1000:", 12, weight=700))
    y = top + 24
    for _, colour, label, point, v in sorted(ends):
        value = v["precision"]["0.001"][0]
        rule = "" if label == "rules" else (", 0.1% point" if point == "low" else ", 5% point")
        body.append(text(780, y, f"{label}{rule}: {100 * value:.0f}%", 12, colour))
        y += 18
    if r["methods"]["rules"]["points"]["low"]["false_alarms"][0] == 0:
        low = r["methods"]["rules"]["points"]["low"]["precision"]["0.001"][1]
        body.append(text(780, y + 6, f"rules: no false alarm seen,", 11, "#666666"))
        body.append(text(780, y + 20, f"at least {100 * low:.0f}% (95%)", 11, "#666666"))
    save("precision-vs-prevalence.svg", body, height)


def main():
    r = json.loads((ROOT / "results/results.json").read_text())
    caught_by_fault(r)
    precision_curve(r)


if __name__ == "__main__":
    main()
