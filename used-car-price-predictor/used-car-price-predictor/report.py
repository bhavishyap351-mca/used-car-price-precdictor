"""
report.py  -  builds the downloadable PDF report (uses the reportlab library).

make_pdf(ctx, photo) takes:
  ctx   = a dictionary with the car details, the predicted price, the future values and the model scores
          (app.py builds it from what you typed in the form)
  photo = the uploaded car photo as bytes, or None
and returns the PDF file as bytes, which Streamlit offers as a download button.
Sections: 1 Car details, 2 Predicted price, 3 Future value (graph + table), 4 Analysis, 5 Model performance, 6 Photo.
"""
import io, os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def inr(n):
    s = str(int(round(n)))
    if len(s) > 3:
        s = re.sub(r"(\d)(?=(\d\d)+$)", r"\1,", s[:-3]) + "," + s[-3:]
    return "₹" + s

def make_pdf(ctx, photo):
    name, pp, age, kms, fuel, trans, seller, owner, cond = (ctx[k] for k in ['name','pp','age','kms','fuel','trans','seller','owner','cond'])
    now, newl, rows, LO, HI, meta, d1, dk = (ctx[k] for k in ['now','newl','rows','LO','HI','meta','d1','dk'])
    rnd = lambda lakh: round(lakh * 1e5 / 1000) * 1000
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.units import cm
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    fd = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
    pdfmetrics.registerFont(TTFont("DV", os.path.join(fd, "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DVB", os.path.join(fd, "DejaVuSans-Bold.ttf")))
    H = ParagraphStyle("h", fontName="DVB", fontSize=15, leading=19, keepWithNext=1, textColor=colors.HexColor("#5b5bf0"), spaceBefore=10, spaceAfter=6)
    P = ParagraphStyle("p", fontName="DV", fontSize=9.5, leading=14)
    T = ParagraphStyle("t", fontName="DVB", fontSize=22, leading=30, spaceAfter=4, textColor=colors.HexColor("#1a1d2e"))
    def tbl(data, widths, head=True):
        t = Table(data, colWidths=widths)
        st_ = [("FONTNAME", (0, 0), (-1, -1), "DV"), ("FONTSIZE", (0, 0), (-1, -1), 9), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d0d3e6")),
               ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
        if head:
            st_ += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#5b5bf0")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "DVB")]
        else:
            st_ += [("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eef0fb")), ("FONTNAME", (0, 0), (0, -1), "DVB")]
        t.setStyle(TableStyle(st_)); return t
    def fig_img(fig, w=15 * cm):
        buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=150, bbox_inches="tight"); plt.close(fig); buf.seek(0)
        im = Image(buf); im.drawHeight = w * im.imageHeight / im.imageWidth; im.drawWidth = w; return im
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm, title="Used Car Price Report")
    S = [Paragraph("Used Car Price Report", T), Paragraph(f"{name}  |  ML-based resale price estimate", P), Spacer(1, 8)]
    S += [Paragraph("1. Car Details", H), tbl([["Car", name], ["New car price", inr(pp)], ["Age", f"{age} years"], ["Km driven", f"{kms:,} km"],
          ["Fuel / Transmission", f"{fuel} / {trans}"], ["Seller / Owners", f"{seller} / {owner}"], ["Condition", cond]], [5 * cm, 12 * cm], head=False)]
    S += [Paragraph("2. Predicted Price", H), Paragraph(f"<font name='DVB' size='20' color='#5b5bf0'>{inr(rnd(now))}</font>", ParagraphStyle("big", fontName="DVB", fontSize=20, leading=28)),
          Paragraph(f"Typical range: {inr(rnd(now * LO))} - {inr(rnd(now * HI))}  |  {now / newl * 100:.0f}% of the new price", P)]
    ages = list(range(16)); fig, ax = plt.subplots(figsize=(7, 2.8))
    xs = ["Today", "+1 year", "+2 years", "+3 years"]; ys = [r["Value"] / 1e5 for r in rows]
    ax.fill_between(range(4), [r["Low"] / 1e5 for r in rows], [r["High"] / 1e5 for r in rows], color="#14b8a6", alpha=0.2)
    ax.plot(range(4), ys, marker="o", color="#5b5bf0")
    for i, v in enumerate(ys): ax.annotate(f"₹{v:.2f}L", (i, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.set_xticks(range(4)); ax.set_xticklabels(xs); ax.set_ylabel("Value (lakh ₹)"); ax.set_title("Estimated value over the next 3 years")
    S += [Paragraph("3. Future Value (1, 2 and 3 years)", H), fig_img(fig, 14 * cm),
          tbl([["When", "Estimated value", "Range"]] + [[r["When"], inr(rnd(r["Value"] / 1e5)), f"{inr(rnd(r['Low'] / 1e5))} - {inr(rnd(r['High'] / 1e5))}"] for r in rows], [4 * cm, 6 * cm, 7 * cm])]
    S += [Paragraph("4. Analysis", H),
          Paragraph(f"• The car is expected to lose about <b>{d1:.0f}%</b> of its value over the next year (it gets one year older).<br/>"
                    f"• Every extra 10,000 km driven reduces the value by about <b>{dk:.1f}%</b>.<br/>"
                    f"• A rule-based adjustment was applied for the condition '{cond}' (the training data has no condition information).<br/>"
                    f"• Prices are based on about 200 Indian cars from 2018, so this is an estimate and not a final market price.", P)]
    S += [Paragraph("5. Model Performance", H), Paragraph(f"Model: <b>{meta['best']}</b> (predicts the resale ratio)", P), Spacer(1, 4),
          tbl([["Model", "R²", "MAE (₹)", "RMSE (₹)", "CV R² (mean ± std)"]] +
              [[r["Model"], f"{r['R2 Score']:.3f}", f"{r['MAE (lakhs)'] * 1e5:,.0f}", f"{r['RMSE (lakhs)'] * 1e5:,.0f}", f"{r['CV R2 (mean)']:.3f} ± {r['CV R2 (std)']:.3f}"] for r in meta["results"]],
              [5.2 * cm, 2 * cm, 2.8 * cm, 2.8 * cm, 4.2 * cm])]
    if photo is not None:
        from PIL import Image as PI
        pim = PI.open(io.BytesIO(photo)).convert("RGB"); pim.thumbnail((900, 900)); pb = io.BytesIO(); pim.save(pb, "JPEG", quality=85); pb.seek(0)
        im = Image(pb); r_ = min(10 * cm / im.imageWidth, 7 * cm / im.imageHeight); im.drawWidth, im.drawHeight = im.imageWidth * r_, im.imageHeight * r_
        S += [Paragraph("6. Car Photo", H), im]
    doc.build(S); return buf.getvalue()

