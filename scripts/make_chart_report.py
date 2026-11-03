"""Generate the synthetic chart-only evaluation PDF.

Why synthetic: the real sample_docs/ PDFs contain no raster charts with
readable values (their 7 embedded images are an architecture diagram, a
prompt screenshot, a logo, and two 1px rules — checked directly), so a
chart-only question set can't be written against them. Generating the charts
from known data means ground truth is EXACT and checkable against FIGURES
below, not values someone squinted at.

The design rule that makes this a fair test of the multimodal path: every
value a question asks about exists ONLY as pixels inside a raster image.
Figure captions ARE in the PDF text layer (the way real reports work), so
text-only retrieval can find "Figure 1: Quarterly revenue" — it just can't
read the number off the bar. One figure (fig8) is deliberately degraded
(low-res, blurred, JPEG-crushed, slightly rotated) to look like a bad scan,
so Part B's OCR-confidence gate has a real case to catch.

Run:  python scripts/make_chart_report.py   (writes sample_docs/halden-tools-fy2025-SYNTHETIC.pdf)
"""
import io
from pathlib import Path

import fitz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFilter

OUT = Path(__file__).resolve().parent.parent / "sample_docs" / "halden-tools-fy2025-SYNTHETIC.pdf"

# Ground truth. eval_data.CHART_QUESTIONS' expected answers are derived from
# these by hand — if you change a number here, change the question too.
FIGURES = {
    "fig1": {"quarters": ["Q1", "Q2", "Q3", "Q4"], "revenue": [41.2, 47.8, 52.3, 58.9]},
    "fig2": {"months": ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
             "mau_k": [96, 101, 109, 118, 127, 134, 139, 146, 151, 163, 158, 155]},
    "fig3": {"regions": ["North America", "Europe", "APAC", "Other"], "share": [46, 28, 19, 7]},
    "fig4": {"lines": ["Drills", "Saws", "Sanders", "Grinders"], "csat": [4.6, 4.1, 3.7, 4.3]},
    "fig5": {"years": ["2023", "2024", "2025"],
             "Engineering": [142, 171, 198], "Sales": [96, 118, 131], "Support": [131, 123, 104]},
    "fig6": {"products": ["Drills", "Saws", "Sanders", "Grinders"],
             "2024": [1.9, 3.4, 2.2, 2.6], "2025": [1.6, 2.8, 2.5, 2.1]},
    "fig7": {"quarters": ["Q1", "Q2", "Q3", "Q4"],
             "FY2024": [37.2, 38.5, 38.0, 39.1], "FY2025": [39.8, 40.4, 41.7, 42.6]},
    "fig8": {"regions": ["North America", "Europe", "APAC", "LATAM"], "days": [38, 47, 55, 61]},
    "fig9": {"years": [2019, 2020, 2021, 2022, 2023, 2024, 2025],
             "kwh": [12.4, 12.1, 11.6, 11.3, 10.9, 10.5, 10.2]},
}

PAGES = [
    {"title": "Halden Tools — FY2025 Annual Performance Review",
     "intro": ("SYNTHETIC EVALUATION DOCUMENT. Halden Tools is a fictional company; every figure in this "
               "report was generated for testing DocIntel's chart retrieval and does not describe any real "
               "business.\n\nThis review summarises the year's commercial results. Revenue grew in every "
               "quarter of the fiscal year, driven by the professional drill range and the relaunch of the "
               "compact saw line. User engagement on the Halden companion app also rose through most of the "
               "year before easing slightly during the holiday period."),
     "figs": [("fig1", "Figure 1: Quarterly revenue, FY2025 (USD millions)"),
              ("fig2", "Figure 2: Monthly active users of the Halden app, 2025 (thousands)")]},
    {"title": "Regional mix and customer satisfaction",
     "intro": ("North America remains the company's largest market, with Europe second. The APAC business "
               "continued to scale following the opening of the Singapore distribution centre. Customer "
               "satisfaction surveys were run for each product line in the fourth quarter; results are "
               "shown below and discussed with the product teams."),
     "figs": [("fig3", "Figure 3: Share of FY2025 revenue by region"),
              ("fig4", "Figure 4: Customer satisfaction (CSAT, 1-5 scale) by product line, Q4 FY2025")]},
    {"title": "People and product quality",
     "intro": ("Hiring focused on engineering as the connected-tools programme expanded. The support "
               "organisation was restructured around self-service, which changed its size over the period. "
               "Warranty claim rates are tracked per product line as the primary quality indicator."),
     "figs": [("fig5", "Figure 5: Year-end headcount by department, 2023-2025"),
              ("fig6", "Figure 6: Warranty claim rate by product line (% of units sold)")]},
    {"title": "Profitability and sustainability",
     "intro": ("Gross margin improved year over year in every quarter as the component sourcing programme "
               "matured. Manufacturing energy efficiency continued its multi-year improvement trend."),
     "figs": [("fig7", "Figure 7: Gross margin by quarter, FY2024 vs FY2025 (%)"),
              ("fig9", "Figure 9: Manufacturing energy use per unit produced (kWh)")]},
    {"title": "Appendix: distributor inventory",
     "intro": ("The table below was supplied by the distribution partners as a scanned page and is "
               "reproduced as received."),
     "figs": [("fig8", "Figure 8: Distributor inventory holding by region (days of stock)")]},
]


def _png(fig, dpi=110) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def _bar_labels(ax, bars, fmt="{:.1f}"):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=9)


def render(fid: str) -> bytes:
    d = FIGURES[fid]
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    if fid == "fig1":
        bars = ax.bar(d["quarters"], d["revenue"], color="#3b6ea5")
        _bar_labels(ax, bars)
        ax.set_ylabel("Revenue (USD m)"); ax.set_title("Quarterly revenue FY2025")
        ax.set_ylim(0, 70)
    elif fid == "fig2":
        # Deliberately UNLABELED points: reading a value means reading the axis.
        ax.plot(d["months"], d["mau_k"], marker="o", color="#2a9d8f")
        ax.set_ylim(80, 180); ax.set_yticks(range(80, 181, 10)); ax.grid(axis="y", alpha=0.4)
        ax.set_ylabel("MAU (thousands)"); ax.set_title("Halden app monthly active users, 2025")
    elif fid == "fig3":
        ax.pie(d["share"], labels=d["regions"], autopct="%d%%", startangle=90,
               colors=["#3b6ea5", "#e9c46a", "#2a9d8f", "#bbbbbb"])
        ax.set_title("Revenue share by region FY2025"); ax.axis("equal")
    elif fid == "fig4":
        bars = ax.barh(d["lines"], d["csat"], color="#e76f51")
        for b in bars:
            ax.annotate(f"{b.get_width():.1f}", (b.get_width(), b.get_y() + b.get_height() / 2),
                        ha="left", va="center", fontsize=9, xytext=(3, 0), textcoords="offset points")
        ax.set_xlim(0, 5); ax.set_xlabel("CSAT (1-5)"); ax.set_title("CSAT by product line, Q4 FY2025")
    elif fid == "fig5":
        bottom = np.zeros(3)
        for dept, color in [("Engineering", "#3b6ea5"), ("Sales", "#e9c46a"), ("Support", "#2a9d8f")]:
            vals = np.array(d[dept])
            bars = ax.bar(d["years"], vals, bottom=bottom, label=dept, color=color)
            for b, v, btm in zip(bars, vals, bottom):
                ax.text(b.get_x() + b.get_width() / 2, btm + v / 2, str(v), ha="center", va="center", fontsize=8)
            bottom += vals
        for x, total in zip(d["years"], bottom):
            ax.text(x, total + 8, f"Total {int(total)}", ha="center", fontsize=9, fontweight="bold")
        ax.set_ylim(0, 500); ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8); ax.set_title("Year-end headcount by department")
    elif fid == "fig6":
        ax.axis("off"); ax.set_title("Warranty claim rate (% of units sold)")
        rows = [[p, f"{a:.1f}%", f"{b:.1f}%"] for p, a, b in zip(d["products"], d["2024"], d["2025"])]
        t = ax.table(cellText=rows, colLabels=["Product line", "FY2024", "FY2025"], loc="center", cellLoc="center")
        t.scale(1, 1.6); t.set_fontsize(10)
    elif fid == "fig7":
        x = np.arange(4); w = 0.38
        b1 = ax.bar(x - w / 2, d["FY2024"], w, label="FY2024", color="#bbbbbb")
        b2 = ax.bar(x + w / 2, d["FY2025"], w, label="FY2025", color="#3b6ea5")
        _bar_labels(ax, b1); _bar_labels(ax, b2)
        ax.set_xticks(x, d["quarters"]); ax.set_ylim(30, 46); ax.legend(fontsize=8)
        ax.set_ylabel("Gross margin (%)"); ax.set_title("Gross margin by quarter")
    elif fid == "fig9":
        ax.plot(d["years"], d["kwh"], marker="s", color="#264653")
        ax.annotate(f"{d['kwh'][0]}", (d["years"][0], d["kwh"][0]), xytext=(0, 6), textcoords="offset points", ha="center")
        ax.annotate(f"{d['kwh'][-1]}", (d["years"][-1], d["kwh"][-1]), xytext=(0, 6), textcoords="offset points", ha="center")
        ax.set_ylim(9, 13.5); ax.set_ylabel("kWh per unit"); ax.set_title("Energy use per unit produced")
        ax.grid(alpha=0.3)
    elif fid == "fig8":
        ax.axis("off"); ax.set_title("Distributor inventory (days of stock)")
        rows = [[r, str(v)] for r, v in zip(d["regions"], d["days"])]
        t = ax.table(cellText=rows, colLabels=["Region", "Days"], loc="center", cellLoc="center")
        t.scale(1, 1.5); t.set_fontsize(9)
        return _degrade(_png(fig, dpi=52))
    return _png(fig)


def _degrade(png: bytes) -> bytes:
    """Simulate a bad scan: blur, rotate, speckle noise, heavy JPEG compression."""
    img = Image.open(io.BytesIO(png)).convert("L")
    img = img.rotate(2.0, expand=True, fillcolor=235).filter(ImageFilter.GaussianBlur(0.9))
    arr = np.asarray(img, dtype=np.int16)
    rng = np.random.default_rng(7)
    arr = np.clip(arr + rng.normal(0, 18, arr.shape), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=22)
    return buf.getvalue()


def build() -> Path:
    doc = fitz.open()
    for page_spec in PAGES:
        page = doc.new_page(width=595, height=842)   # A4 in points
        page.insert_textbox(fitz.Rect(50, 45, 545, 75), page_spec["title"], fontsize=15, fontname="helv")
        page.insert_textbox(fitz.Rect(50, 82, 545, 200), page_spec["intro"], fontsize=10, fontname="helv")
        y = 205
        for fid, caption in page_spec["figs"]:
            img = render(fid)
            w, h = Image.open(io.BytesIO(img)).size
            box_w = 440 if fid != "fig8" else 300
            box_h = box_w * h / w
            rect = fitz.Rect(77, y, 77 + box_w, y + box_h)
            page.insert_image(rect, stream=img)
            page.insert_textbox(fitz.Rect(50, y + box_h + 4, 545, y + box_h + 22), caption, fontsize=9, fontname="helv")
            y += box_h + 40
    OUT.parent.mkdir(exist_ok=True)
    doc.save(OUT, deflate=True)
    return OUT


if __name__ == "__main__":
    print("wrote", build())
