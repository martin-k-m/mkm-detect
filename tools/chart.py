"""Draw docs/img/caught-by-fault.svg from results/results.json.

    python3 tools/chart.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FAULTS = [("amnesia", "amnesia"), ("lost_tail", "lost tail"),
          ("false_ack", "false ack"), ("corrupt_entry", "corrupt entry")]
SERIES = [("rules", "rules", "#257de0"), ("cnn", "CNN", "#f47230"),
          ("logreg", "logistic regression", "#00b894")]
W, LEFT, BAR, GAP, GROUP = 820, 120, 13, 2, 16
PLOT = W - LEFT - 70


def text(x, y, s, size=13, fill="#191919", weight=400, anchor="start"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{s}</text>')


def panel(y, title, value):
    out = [text(20, y, title, 14, weight=700)]
    y += 14
    top = y
    bottom = top + len(FAULTS) * (len(SERIES) * (BAR + GAP) + GROUP) - GROUP
    for pct in (0, 25, 50, 75, 100):
        x = LEFT + PLOT * pct / 100
        out.append(f'<line x1="{x}" x2="{x}" y1="{top}" y2="{bottom}" stroke="#e8e8e8"/>')
        out.append(text(x, bottom + 16, f"{pct}%", 11, "#666666", anchor="middle"))
    for key, label in FAULTS:
        out.append(text(LEFT - 10, y + 26, label, anchor="end"))
        for name, _, colour in SERIES:
            v = value(name, key)
            w = PLOT * v
            r = min(4, w)
            out.append(f'<path fill="{colour}" d="M{LEFT} {y}H{LEFT + w - r}q{r} 0 {r} {r}'
                       f'V{y + BAR - r}q0 {r} {-r} {r}H{LEFT}Z"/>')
            out.append(text(LEFT + w + 6, y + BAR - 2, f"{v * 100:.0f}%", 11, "#666666"))
            y += BAR + GAP
        y += GROUP
    return out, bottom + 16


def main():
    r = json.loads((ROOT / "results/results.json").read_text())
    rate = {name: r["detectors"][name]["false_alarm_rate"] * 100 for name, _, _ in SERIES}
    body = [text(20, 28, "Share of faulty runs caught, by kind of fault", 18, weight=700),
            text(20, 48, f"Test runs. False alarms per 100 healthy runs: rules {rate['rules']:.0f}, "
                         f"CNN {rate['cnn']:.1f}, logistic regression {rate['logreg']:.1f}.", 12, "#666666")]
    x = 20
    for _, label, colour in SERIES:
        body.append(f'<rect x="{x}" y="62" width="12" height="12" rx="3" fill="{colour}"/>')
        body.append(text(x + 18, 73, label, 12))
        x += 30 + len(label) * 7
    part, y = panel(104, "Fault kind seen in training", lambda n, k: r["detectors"][n][f"recall_{k}"])
    body += part
    part, y = panel(y + 34, "Fault kind left out of training (rules are not trained)",
                    lambda n, k: r["unseen_fault_recall"][n][k])
    body += part
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {y + 16}" width="{W}" '
           f'height="{y + 16}" font-family="Inter, system-ui, -apple-system, Segoe UI, sans-serif">'
           f'<rect width="100%" height="100%" fill="#ffffff"/>' + "".join(body) + "</svg>\n")
    out = ROOT / "docs/img"
    out.mkdir(parents=True, exist_ok=True)
    (out / "caught-by-fault.svg").write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    main()
