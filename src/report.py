import base64
import html
import io
import time
from pathlib import Path

from matplotlib.figure import Figure

from .analytics import DATA_FILE

TITLE = "REACHTRACK AI – AI-Based Eye and Hand Movement Tracking System"


def _image(figure):
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=110, bbox_inches="tight")
    return f'<img src="data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}">'


def _chart(title, x_label, y_label, draw):
    figure = Figure(figsize=(7, 3))
    axes = figure.subplots()
    draw(axes)
    axes.set(title=title, xlabel=x_label, ylabel=y_label)
    axes.grid(alpha=0.3)
    if axes.get_legend_handles_labels()[0]:
        axes.legend()
    return _image(figure)


def _hand_path(title, points, unit):
    def draw(axes):
        x, y = zip(*points)
        axes.plot(x, y, color="#0f766e", linewidth=2)
        axes.plot(x[0], y[0], "o", color="#2563eb", label="Start")
        axes.plot(x[-1], y[-1], "s", color="#d97706", label="End")
        axes.invert_yaxis()
        axes.set_aspect("equal", adjustable="datalim")
    return _chart(title, f"Across ({unit})", f"Down ({unit})", draw)


def _series(title, y_label, values, color):
    return _chart(title, "Attempt", y_label,
                  lambda a: a.plot(range(1, len(values) + 1), values, marker="o", color=color))


def _graphs(reaches, results, trials):
    out = []
    reach = next((r for r in reversed(reaches) if len(r.path) > 1), None)
    if reach:
        out.append(_hand_path("Hand path, latest guided reach", reach.path, "cm"))
        if len(reach.distance_curve) > 1:
            def draw(axes):
                axes.plot(*zip(*reach.distance_curve), color="#7c3aed", linewidth=2)
            out.append(_chart("Hand-to-target distance, latest reach", "Seconds", "cm (estimate)", draw))
    if results and len(results[-1].path) > 1:
        out.append(_hand_path("Hand path, latest exercise", results[-1].path, "share of picture"))
    if reaches:
        out.append(_series("Time per reach", "Seconds", [r.seconds for r in reaches[-20:]], "#2563eb"))
    if results:
        out.append(_series("Time per exercise", "Seconds", [r.seconds for r in results[-20:]], "#0f766e"))
        out.append(_series("Distance from goal centre", "cm (estimate)", [r.off_cm for r in results[-20:]],
                           "#d97706"))
    if trials:
        recent = trials[-15:]

        def draw(axes):
            places = range(1, len(recent) + 1)
            axes.bar([p - 0.2 for p in places], [t.eyes_s for t in recent], 0.4, label="Eyes reached target side")
            axes.bar([p + 0.2 for p in places], [t.hand_s for t in recent], 0.4, label="Hand started moving")
        out.append(_chart("Eyes and hand: seconds after the target appeared", "Attempt", "Seconds", draw))
    return "".join(out) or "<p>Finish a reach to see graphs.</p>"


def _table(headings, rows):
    head = "".join(f"<th>{h}</th>" for h in headings)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def save_report(reaches, results, path=None, trials=()):
    path = Path(path or DATA_FILE.with_name("progress_report.html"))
    compare = []
    for helped, title in ((False, "Without help"), (True, "With help")):
        group = [r for r in reaches if r.helped == helped]
        if group:
            n = len(group)
            compare.append((title, n, f"{sum(r.seconds for r in group) / n:.1f} s",
                            f"{sum(r.smoothness for r in group) / n:.0f}",
                            f"{sum(r.final_cm for r in group) / n:.0f} cm"))
    exercises = [(time.strftime("%d %b %H:%M", time.localtime(r.when)), r.title, f"{r.seconds:.1f} s", r.misses,
                  f"{r.off_cm:.0f} cm") for r in results[-30:]]
    eyes = [(t.item, t.side, f"{t.eyes_s:.2f} s", f"{t.hand_s:.2f} s", f"{t.gap:+.2f} s") for t in trials[-30:]]
    path.parent.mkdir(exist_ok=True)
    path.write_text(f"""<!doctype html><meta charset="utf-8"><title>{TITLE}</title>
<style>body{{font-family:Segoe UI,sans-serif;max-width:800px;margin:30px auto;color:#0f172a}}
table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #cbd5e1;padding:6px;text-align:left}}
img{{max-width:100%}}</style>
<h1>{TITLE}</h1><p>Progress report, {time.strftime('%d %B %Y')}. Educational assistive prototype, not a medical
diagnostic or treatment system. Distances and eye direction are estimates from one webcam.</p>
<h2>Without help and with help (averages)</h2>
{_table(("", "Reaches", "Time", "Smoothness", "Distance from target"), compare)}
<h2>Eye and hand timing</h2><p>A positive difference means the eyes got to the target's side before the hand
started. Only targets on the left or right are timed. Timing is accurate to roughly 0.1 to 0.2 seconds.</p>
{_table(("Target", "Side", "Eyes", "Hand", "Difference"), eyes) if eyes else "<p>No timed attempts yet.</p>"}
<h2>Exercises</h2>{_table(("When", "Exercise", "Time", "Misses", "Off centre"), exercises)}
<h2>Graphs</h2>{_graphs(reaches, results, list(trials))}""", "utf-8")
    return path
