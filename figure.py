"""Generate the README figure from the paired observations."""
from xml.etree import ElementTree as ET
from analysis import ROOT, summarize


def draw(series):
    vals = series["practice.primary.interaction"]
    avg, lo, hi = summarize(vals.values())
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 860 455",
                     width="860", height="455", role="img")
    ET.SubElement(svg, "title").text = "Excess change in false admissions across seven synthetic worlds"
    ET.SubElement(svg, "desc").text = "All paired differences are positive. The diamond is the equal-world mean."
    ink, gray, teal, pale = "#172E42", "#4A6073", "#006B62", "#DDE6EB"

    def mark(kind, **attrs):
        return ET.SubElement(svg, kind, {k: str(v) for k, v in attrs.items()})

    def label(x, y, msg, size=16, color=ink, weight=400, align="start"):
        font = f"font-family:Arial,sans-serif;font-size:{size}px;font-weight:{weight};text-anchor:{align}"
        mark("text", x=x, y=y, fill=color, style=font).text = msg

    def scale(value):
        return 175+18*value

    def line(x1, y1, x2, y2, color=pale, width=1):
        mark("line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=color, **{"stroke-width": width})

    mark("rect", width=860, height=455, fill="white")
    label(26, 38, "Competing practice increased false admissions more under regeneration", 22, ink, 700)
    label(26, 67, "Competing minus matched practice, regeneration minus atomic reconstruction", 17, gray)
    for i in range(0, 31, 5):
        x = scale(i)
        line(x, 101, x, 379, gray if not i else pale)
        label(x, 95, str(i), 14, gray, 400, "middle")
    label(26, 95, "World", 14, gray, 700)
    label(825, 95, "Gap (pp)", 14, gray, 700, "end")
    for idx, (world, gap) in enumerate(sorted(vals.items())):
        y = 122+33*idx
        label(26, y+5, str(world))
        line(scale(0), y, scale(gap), y, "#A4CFC9", 3)
        mark("circle", cx=scale(gap), cy=y, r=6, fill=teal)
        label(825, y+5, f"{gap:+.2f}", 16, teal, 700, "end")
    line(26, 340, 830, 340)
    label(26, 369, "Mean", 17, ink, 700)
    line(scale(lo), 363, scale(hi), 363, ink, 3)
    for x in (scale(lo), scale(hi)):
        line(x, 356, x, 370, ink, 2)
    x = scale(avg)
    mark("polygon", points=f"{x},354 {x+9},363 {x},372 {x-9},363", fill=ink)
    label(825, 369, f"{avg:+.2f}", 17, ink, 700, "end")
    label(26, 407, f"Equal-world mean and 95% paired t interval [{lo:.2f}, {hi:.2f}] percentage points.", 16, gray)
    label(26, 432, "Qwen3-4B-Base  /  323 eligible requests  /  7 of 12 worlds qualified  /  six-of-eight vote", 15, gray)
    return ET.tostring(svg, encoding="utf-8", xml_declaration=True)



def access_plot(series):
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 860 540",
                     width="860", height="540", role="img")
    ET.SubElement(svg, "title").text = "Direct and chain accuracy changes on the same questions"
    ET.SubElement(svg, "desc").text = "Direct gains and chain losses in ten Qwen and three OLMo worlds."
    ink, gray, teal, rust = "#172E42", "#4A6073", "#006B62", "#A34118"

    def label(x, y, msg, color=ink, size=15, weight=400, align="start"):
        style = f"font-family:Arial,sans-serif;font-size:{size}px;font-weight:{weight};text-anchor:{align}"
        ET.SubElement(svg, "text", x=str(x), y=str(y), fill=color, style=style).text = msg

    def scale(v):
        return 277 + v*3.65

    ET.SubElement(svg, "rect", width="860", height="540", fill="white")
    label(26, 36, "Direct accuracy was higher and chain accuracy lower", ink, 22, 700)
    label(26, 65, "Consolidation minus factual rehearsal on the same selected keys, percentage points", gray, 17)
    for x in range(-20, 101, 20):
        u = str(scale(x))
        ET.SubElement(svg, "line", x1=u, y1="110", x2=u, y2="481", stroke=gray if x == 0 else "#DDE6EB")
        label(u, 100, str(x), gray, 14, align="middle")
    label(26, 100, "Model / world", gray, 14, 700)
    label(738, 100, "Chain", rust, 14, 700, "end")
    label(828, 100, "Direct", teal, 14, 700, "end")
    y = 131
    for model in ("Qwen", "OLMo"):
        prefix = "access."+model+"."
        for w, v in sorted(series[prefix+"direct"].items()):
            label(26, y, f"{model}   {w}")
            for x, color, column in ((series[prefix+"chain"][w], rust, 738), (v, teal, 828)):
                ET.SubElement(svg, "rect", x=str(min(scale(x), scale(0))), y=str(y-12),
                              width=str(abs(3.65*x)), height="14", fill=color)
                label(column, y, f"{x:+.2f}", color, 15, 700, "end")
            y += 27
        y += 17
    label(26, 516, "Two direct forms and one chain ending per key. Worlds 10-12 are shared across models.", gray)
    return ET.tostring(svg, encoding="utf-8", xml_declaration=True)


def figures(out, series):
    if "practice.primary.interaction" in series:
        (out / "practice.svg").write_bytes(draw(series))
    if "access.Qwen.direct" in series:
        (out / "access.svg").write_bytes(access_plot(series))


if __name__ == "__main__":
    from reproduce import calculate
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    if out.is_symlink() or any(p.is_symlink() or p.stat().st_nlink != 1 for p in out.glob("*.svg")):
        raise ValueError("Linked figure output")
    figures(out, calculate().series)
