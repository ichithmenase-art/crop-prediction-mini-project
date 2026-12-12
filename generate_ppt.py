"""Generate the official 14-slide JNNCE Mini Project Presentation (.pptx)."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

BASE_DIR = Path(__file__).resolve().parent
IMG_DIR = BASE_DIR / "static" / "images"
OUT_PPTX = BASE_DIR / "Smart_Crop_Yield_and_Price_Predictor_JNNCE.pptx"

# Color Palette (JNNCE Academic Navy + AgriTech Green)
NAVY = RGBColor(26, 35, 126)       # #1A237E
BLUE_ACCENT = RGBColor(40, 53, 147) # #283593
GREEN = RGBColor(27, 94, 32)        # #1B5E20
GREEN_LIGHT = RGBColor(232, 245, 233)
SLATE_BG = RGBColor(248, 250, 252)
DARK_TEXT = RGBColor(30, 41, 59)
MUTED_TEXT = RGBColor(71, 85, 105)
WHITE = RGBColor(255, 255, 255)
GOLD = RGBColor(249, 168, 37)
BORDER_GRAY = RGBColor(203, 213, 225)


def generate_diagrams() -> None:
    """Create crisp Methodology Flowchart and System Architecture diagrams."""
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Methodology Flowchart
    fig, ax = plt.subplots(figsize=(9, 2.5), dpi=180)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.5)
    ax.axis("off")

    boxes = [
        (0.3, 0.55, 2.7, 1.4, "Step 1: Data Collection\n& Setup", "AGMARKNET 2.0, MAMCOS,\nNASA POWER, 31 Karnataka\nDistricts & Crop Profiles", "#1a237e"),
        (3.65, 0.55, 2.7, 1.4, "Step 2: Cleaning &\nML Training", "Deduplication, Median/Mode\nImputation, Scaling, OHE,\nXGBoost, RF, ARIMA, LSTM", "#1b5e20"),
        (7.0, 0.55, 2.7, 1.4, "Step 3: Evaluation &\nDeployment", "5-Fold CV, Chronological Split,\nR2 / MAE / RMSE, SQLite,\nFlask Bilingual Web App", "#0d47a1"),
    ]
    for x, y, w, h, title, desc, color in boxes:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.15",
                                       facecolor=color, edgecolor="none")
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.35, title, color="white", fontsize=9.5, fontweight="bold",
                ha="center", va="center")
        ax.text(x + w / 2, y + 0.45, desc, color="#e2e8f0", fontsize=7.5,
                ha="center", va="center")

    for ax_x in [3.12, 6.47]:
        ax.annotate("", xy=(ax_x + 0.42, 1.25), xytext=(ax_x, 1.25),
                    arrowprops=dict(arrowstyle="->", lw=2.2, color="#2e7d32"))

    plt.tight_layout(pad=0.2)
    plt.savefig(IMG_DIR / "methodology_flowchart.png", transparent=True)
    plt.close(fig)

    # 2. System Architecture Diagram
    fig2, ax2 = plt.subplots(figsize=(6.5, 4.2), dpi=180)
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 7)
    ax2.axis("off")

    layers = [
        (0.5, 5.4, 9.0, 1.2, "Presentation Layer (HTML5, Bootstrap 5, Chart.js, EN / Kannada)", "#1b5e20"),
        (0.5, 3.8, 9.0, 1.2, "Application Layer (Flask, CSRF, Werkzeug Auth, REST APIs)", "#1a237e"),
        (0.5, 2.1, 4.3, 1.3, "ML Yield & Profit Engine\n(XGBoost, RF, LR, Top-5 Rec.)", "#2e7d32"),
        (5.2, 2.1, 4.3, 1.3, "ML Price Forecast Engine\n(ARIMA, PyTorch LSTM, RF 7/15/30d)", "#283593"),
        (0.5, 0.4, 9.0, 1.2, "Data Layer (SQLite 11 Tables + AGMARKNET 2.0 + MAMCOS + NASA POWER)", "#334155"),
    ]
    for x, y, w, h, label, color in layers:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.15",
                                       facecolor=color, edgecolor="none")
        ax2.add_patch(rect)
        ax2.text(x + w / 2, y + h / 2, label, color="white", fontsize=8.5, fontweight="bold",
                 ha="center", va="center")

    for x_pos in [5.0]:
        ax2.annotate("", xy=(x_pos, 5.05), xytext=(x_pos, 5.38),
                     arrowprops=dict(arrowstyle="<->", lw=1.8, color="#475569"))
    for x_pos in [2.65, 7.35]:
        ax2.annotate("", xy=(x_pos, 3.45), xytext=(x_pos, 3.78),
                     arrowprops=dict(arrowstyle="<->", lw=1.8, color="#475569"))
        ax2.annotate("", xy=(x_pos, 1.65), xytext=(x_pos, 2.08),
                     arrowprops=dict(arrowstyle="<->", lw=1.8, color="#475569"))

    plt.tight_layout(pad=0.2)
    plt.savefig(IMG_DIR / "system_architecture.png", transparent=True)
    plt.close(fig2)


def _add_header_footer(slide, title_text: str, slide_num: int, total_slides: int = 14) -> None:
    """Apply consistent JNNCE header bar and footer."""
    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.85))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    # Thin green accent strip under header
    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0.85), Inches(13.333), Inches(0.06))
    strip.fill.solid()
    strip.fill.fore_color.rgb = GREEN
    strip.line.fill.background()

    # Slide title
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.12), Inches(12.2), Inches(0.65))
    tf = tb.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.text = title_text
    p.font.name = "Calibri"
    p.font.size = Pt(26)
    p.font.bold = True
    p.font.color.rgb = WHITE

    # Footer line & text
    f_line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.5), Inches(7.05), Inches(12.333), Inches(0.015))
    f_line.fill.solid()
    f_line.fill.fore_color.rgb = BORDER_GRAY
    f_line.line.fill.background()

    f_left = slide.shapes.add_textbox(Inches(0.55), Inches(7.1), Inches(6.5), Inches(0.3))
    p_l = f_left.text_frame.paragraphs[0]
    p_l.text = "JNNCE, Shivamogga | Dept. of CSE — Smart Crop Yield and Price Predictor"
    p_l.font.size = Pt(10)
    p_l.font.color.rgb = MUTED_TEXT

    f_right = slide.shapes.add_textbox(Inches(9.5), Inches(7.1), Inches(3.3), Inches(0.3))
    p_r = f_right.text_frame.paragraphs[0]
    p_r.alignment = PP_ALIGN.RIGHT
    p_r.text = f"December 15, 2026   |   {slide_num} / {total_slides}"
    p_r.font.size = Pt(10)
    p_r.font.bold = True
    p_r.font.color.rgb = NAVY


def _add_card(slide, left, top, width, height, heading: str, bullets: list, accent_color=NAVY):
    """Add a clean bordered card with heading and bullet points."""
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = BORDER_GRAY
    card.line.width = Pt(1)
    card.adjustments[0] = 0.03

    # Left accent bar on card
    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top + Inches(0.12), Inches(0.08), height - Inches(0.24))
    accent.fill.solid()
    accent.fill.fore_color.rgb = accent_color
    accent.line.fill.background()

    tb = slide.shapes.add_textbox(left + Inches(0.22), top + Inches(0.12), width - Inches(0.32), height - Inches(0.22))
    tf = tb.text_frame
    tf.word_wrap = True

    p0 = tf.paragraphs[0]
    p0.text = heading
    p0.font.name = "Calibri"
    p0.font.size = Pt(15)
    p0.font.bold = True
    p0.font.color.rgb = accent_color
    p0.space_after = Pt(6)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"•  {b}"
        p.font.name = "Calibri"
        p.font.size = Pt(13)
        p.font.color.rgb = DARK_TEXT
        p.space_after = Pt(4)


def build_presentation() -> Path:
    generate_diagrams()
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ---------------------------------------------------------
    # SLIDE 1: TITLE SLIDE (1 / 14)
    # ---------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    bg1 = s1.background.fill
    bg1.solid()
    bg1.fore_color.rgb = SLATE_BG

    top_band = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.55))
    top_band.fill.solid()
    top_band.fill.fore_color.rgb = NAVY
    top_band.line.fill.background()

    tb_inst = s1.shapes.add_textbox(Inches(0.6), Inches(0.18), Inches(12.1), Inches(1.2))
    tf_inst = tb_inst.text_frame
    tf_inst.word_wrap = True
    p_c = tf_inst.paragraphs[0]
    p_c.alignment = PP_ALIGN.CENTER
    p_c.text = "Jawaharlal Nehru New College of Engineering, Shivamogga"
    p_c.font.size = Pt(24)
    p_c.font.bold = True
    p_c.font.color.rgb = WHITE

    p_d = tf_inst.add_paragraph()
    p_d.alignment = PP_ALIGN.CENTER
    p_d.text = "Department of Computer Science and Engineering"
    p_d.font.size = Pt(17)
    p_d.font.color.rgb = GOLD

    tb_title = s1.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.7), Inches(1.45))
    tf_t = tb_title.text_frame
    tf_t.word_wrap = True
    p_pre = tf_t.paragraphs[0]
    p_pre.alignment = PP_ALIGN.CENTER
    p_pre.text = "A Mini Project Presentation on"
    p_pre.font.size = Pt(15)
    p_pre.font.color.rgb = MUTED_TEXT

    p_main = tf_t.add_paragraph()
    p_main.alignment = PP_ALIGN.CENTER
    p_main.text = "Smart Crop Yield and Price Predictor Using Machine Learning"
    p_main.font.size = Pt(31)
    p_main.font.bold = True
    p_main.font.color.rgb = GREEN

    # Team card
    team_card = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.1), Inches(3.45), Inches(5.4), Inches(2.85))
    team_card.fill.solid()
    team_card.fill.fore_color.rgb = WHITE
    team_card.line.color.rgb = BORDER_GRAY
    tb_team = s1.shapes.add_textbox(Inches(1.35), Inches(3.58), Inches(5.0), Inches(2.6))
    tf_tm = tb_team.text_frame
    p_th = tf_tm.paragraphs[0]
    p_th.text = "Presented By (Project Batch No: A2)"
    p_th.font.size = Pt(15)
    p_th.font.bold = True
    p_th.font.color.rgb = NAVY
    p_th.space_after = Pt(8)
    for name, usn in [
        ("Chetan R Naik", "4JN24CS031"),
        ("Deekshith S Kuppal", "4JN24CS040"),
        ("Ichith M", "4JN24CS060"),
        ("Pavan Kumar J R", "4JN24CS197"),
    ]:
        pt = tf_tm.add_paragraph()
        pt.text = f"•  {name:<22}  {usn}"
        pt.font.size = Pt(13.5)
        pt.font.color.rgb = DARK_TEXT
        pt.space_after = Pt(5)

    # Guide & Coordinators card
    guide_card = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.85), Inches(3.45), Inches(5.4), Inches(2.85))
    guide_card.fill.solid()
    guide_card.fill.fore_color.rgb = WHITE
    guide_card.line.color.rgb = BORDER_GRAY
    tb_g = s1.shapes.add_textbox(Inches(7.1), Inches(3.58), Inches(5.0), Inches(2.6))
    tf_g = tb_g.text_frame
    tf_g.word_wrap = True
    p_gh = tf_g.paragraphs[0]
    p_gh.text = "Under the Guidance of"
    p_gh.font.size = Pt(15)
    p_gh.font.bold = True
    p_gh.font.color.rgb = NAVY
    p_gh.space_after = Pt(4)

    p_gn = tf_g.add_paragraph()
    p_gn.text = "Mr. Vedananda D E  (B.E, M.Tech., (PhD))"
    p_gn.font.size = Pt(13.5)
    p_gn.font.bold = True
    p_gn.font.color.rgb = GREEN
    p_gd = tf_g.add_paragraph()
    p_gd.text = "Assistant Professor, Dept. of CSE"
    p_gd.font.size = Pt(12.5)
    p_gd.font.color.rgb = MUTED_TEXT
    p_gd.space_after = Pt(12)

    p_ch = tf_g.add_paragraph()
    p_ch.text = "Project Coordinators"
    p_ch.font.size = Pt(14)
    p_ch.font.bold = True
    p_ch.font.color.rgb = NAVY
    for coord in ["[Dr./Prof. Coordinator Name 1, Designation, CSE]", "[Dr./Prof. Coordinator Name 2, Designation, CSE]"]:
        pc = tf_g.add_paragraph()
        pc.text = f"•  {coord}"
        pc.font.size = Pt(12)
        pc.font.color.rgb = DARK_TEXT

    tb_dt = s1.shapes.add_textbox(Inches(0.6), Inches(6.65), Inches(12.1), Inches(0.45))
    p_dt = tb_dt.text_frame.paragraphs[0]
    p_dt.alignment = PP_ALIGN.CENTER
    p_dt.text = "December 15, 2026   |   1 / 14"
    p_dt.font.size = Pt(13)
    p_dt.font.bold = True
    p_dt.font.color.rgb = NAVY

    # ---------------------------------------------------------
    # SLIDE 2: CONTENTS (2 / 14)
    # ---------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    s2.background.fill.solid()
    s2.background.fill.fore_color.rgb = SLATE_BG
    _add_header_footer(s2, "Contents", 2)

    contents = [
        "1.  Abstract", "2.  Introduction", "3.  Literature Survey",
        "4.  Problem Statement", "5.  Objectives", "6.  Methodology",
        "7.  Implementation", "8.  Results", "9.  Discussion",
        "10. Conclusion", "11. References",
    ]
    for idx, item in enumerate(contents):
        col = 0 if idx < 6 else 1
        row = idx if idx < 6 else idx - 6
        x = Inches(1.2 + col * 5.8)
        y = Inches(1.35 + row * 0.88)
        pill = s2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, Inches(5.1), Inches(0.68))
        pill.fill.solid()
        pill.fill.fore_color.rgb = WHITE
        pill.line.color.rgb = BORDER_GRAY
        tb = s2.shapes.add_textbox(x + Inches(0.25), y + Inches(0.12), Inches(4.6), Inches(0.45))
        p = tb.text_frame.paragraphs[0]
        p.text = item
        p.font.size = Pt(17)
        p.font.bold = True
        p.font.color.rgb = NAVY

    # ---------------------------------------------------------
    # SLIDE 3: ABSTRACT (3 / 14)
    # ---------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    s3.background.fill.solid()
    s3.background.fill.fore_color.rgb = SLATE_BG
    _add_header_footer(s3, "Abstract", 3)

    abs_points = [
        "Agriculture plays a vital role in India's economy, supporting over half of the population.",
        "Farmers face unpredictable crop yields, fluctuating mandi prices, and uncertain profit margins.",
        "The proposed system is a web-based ML platform empowering farmers with data-driven decisions.",
        "Predicts crop yield (quintals/hectare) using soil NPK, pH, rainfall, temperature, humidity, fertilizer, and irrigation.",
        "Forecasts market prices using historical AGMARKNET 2.0, MAMCOS, and time-series data (ARIMA, LSTM, Random Forest).",
        "Calculates total production, expected revenue, cultivation cost, net profit, and top-5 profitable crops.",
        "Covers all 31 districts of Karnataka with district-specific regional crops and English/Kannada language support.",
        "Built using Python, Flask, Scikit-learn, XGBoost, PyTorch, Statsmodels, Bootstrap 5, Chart.js, and SQLite.",
    ]
    _add_card(s3, Inches(0.65), Inches(1.25), Inches(12.0), Inches(5.5), "Project Overview", abs_points, GREEN)

    # ---------------------------------------------------------
    # SLIDE 4: INTRODUCTION (4 / 14)
    # ---------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    s4.background.fill.solid()
    s4.background.fill.fore_color.rgb = SLATE_BG
    _add_header_footer(s4, "Introduction", 4)

    _add_card(
        s4, Inches(0.6), Inches(1.25), Inches(5.9), Inches(5.45),
        "Background & Motivation",
        [
            "Crop productivity depends on nonlinear interactions between soil nutrients (N, P, K, pH), climate, and irrigation.",
            "Post-harvest income depends equally on volatile mandi prices across regions and seasons.",
            "Traditional experience-based decisions expose small and marginal farmers to financial loss.",
            "Karnataka spans 10 agro-climatic zones and 31 districts with diverse crops (Paddy, Ragi, Arecanut, Coffee, Tur, Cotton).",
        ],
        NAVY,
    )
    _add_card(
        s4, Inches(6.8), Inches(1.25), Inches(5.9), Inches(5.45),
        "Proposed Integrated Solution",
        [
            "Combines Crop Yield Prediction, Market Price Forecasting, Profit Estimation, and Crop Recommendation in one portal.",
            "Integrates authentic Indian agricultural sources: AGMARKNET 2.0, MAMCOS Arecanut rates, and NASA POWER weather API.",
            "Automatically compares multiple ML algorithms and selects the best-performing model using real validation metrics.",
            "Provides a mobile-friendly, bilingual (English & Kannada) interface with user-specific prediction history.",
        ],
        GREEN,
    )

    # ---------------------------------------------------------
    # SLIDE 5: LITERATURE SURVEY (5 / 14)
    # ---------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    s5.background.fill.solid()
    s5.background.fill.fore_color.rgb = SLATE_BG
    _add_header_footer(s5, "Literature Survey", 5)

    _add_card(
        s5, Inches(0.55), Inches(1.25), Inches(3.9), Inches(5.45),
        "Prior Work in the Field",
        [
            "Yield studies apply Linear Regression, Decision Trees, Random Forest, and SVM on historical production data.",
            "Price forecasting studies utilize ARIMA and LSTM networks on mandi time-series.",
            "Government portals (AGMARKNET, e-NAM, Kisan Suvidha) publish raw daily market rates and advisories.",
        ],
        NAVY,
    )
    _add_card(
        s5, Inches(4.7), Inches(1.25), Inches(3.9), Inches(5.45),
        "Key References",
        [
            "Van Klompenburg et al. (2020): Systematic review of ML algorithms for crop yield prediction.",
            "Chen & Guestrin (2016): XGBoost scalable tree boosting for tabular agricultural features.",
            "Hochreiter & Schmidhuber (1997): LSTM for capturing long-term temporal price dependencies.",
            "DES / AGMARKNET / MAMCOS: Official Indian crop & mandi price datasets.",
        ],
        BLUE_ACCENT,
    )
    _add_card(
        s5, Inches(8.85), Inches(1.25), Inches(3.9), Inches(5.45),
        "Gaps Identified",
        [
            "Existing systems solve yield OR price separately, rarely combining both into profit estimation.",
            "Most portals show past/current rates without forward 7/15/30-day forecasts.",
            "Lack of district-specific crop filtering across all 31 Karnataka districts.",
            "Limited regional language (Kannada) accessibility for rural farmers.",
        ],
        GREEN,
    )

    # ---------------------------------------------------------
    # SLIDE 6: PROBLEM STATEMENT (6 / 14)
    # ---------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    s6.background.fill.solid()
    s6.background.fill.fore_color.rgb = SLATE_BG
    _add_header_footer(s6, "Problem Statement", 6)

    _add_card(
        s6, Inches(0.55), Inches(1.25), Inches(3.9), Inches(5.45),
        "Define the Problem Clearly",
        [
            "Farmers lack a unified, data-driven system to predict both crop yield and future market prices before sowing or selling.",
            "Without combined yield-price-cost analysis, farmers cannot objectively rank which crop yields the highest net profit.",
        ],
        NAVY,
    )
    _add_card(
        s6, Inches(4.7), Inches(1.25), Inches(3.9), Inches(5.45),
        "Why It Is Important",
        [
            "Reduces financial risk, distress sales to middlemen, and crop-selection mismatches.",
            "Supports precision input planning (fertilizer, irrigation) and optimal harvest timing.",
            "Directly empowers Karnataka farmers across 31 districts with localized insights.",
        ],
        GREEN,
    )
    _add_card(
        s6, Inches(8.85), Inches(1.25), Inches(3.9), Inches(5.45),
        "Challenges Involved",
        [
            "Missing, noisy, and duplicate records in real-world weather and market datasets.",
            "Non-linear weather-soil interactions and high seasonal volatility in horticultural/spice prices.",
            "Ensuring offline reliability when rural internet connectivity is intermittent.",
        ],
        BLUE_ACCENT,
    )

    # ---------------------------------------------------------
    # SLIDE 7: OBJECTIVES (7 / 14)
    # ---------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    s7.background.fill.solid()
    s7.background.fill.fore_color.rgb = SLATE_BG
    _add_header_footer(s7, "Objectives", 7)

    _add_card(
        s7, Inches(0.55), Inches(1.25), Inches(3.9), Inches(5.45),
        "Objective 1: Data & Yield ML",
        [
            "Collect, clean, and validate crop production, soil NPK/pH, weather (NASA POWER), and market datasets.",
            "Train and compare Linear Regression, Random Forest, and XGBoost to predict yield (quintals/hectare).",
            "Provide feature importance explanations for farmer transparency.",
        ],
        NAVY,
    )
    _add_card(
        s7, Inches(4.7), Inches(1.25), Inches(3.9), Inches(5.45),
        "Objective 2: Market Price Forecasting",
        [
            "Integrate authentic government & cooperative data (AGMARKNET 2.0, data.gov.in, MAMCOS).",
            "Forecast future modal prices using ARIMA, PyTorch LSTM, and Random Forest (7 / 15 / 30 days).",
            "Support automatic daily synchronization with offline SQLite fallback.",
        ],
        GREEN,
    )
    _add_card(
        s7, Inches(8.85), Inches(1.25), Inches(3.9), Inches(5.45),
        "Objective 3: Profit, Recs & UI",
        [
            "Combine yield, price, and CACP-based cultivation costs to estimate net profit and margin.",
            "Recommend the Top 5 most profitable crops per district, season, and soil profile.",
            "Deliver a responsive web app covering all 31 Karnataka districts with English & Kannada support.",
        ],
        BLUE_ACCENT,
    )

    # ---------------------------------------------------------
    # SLIDE 8: METHODOLOGY (8 / 14)
    # ---------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    s8.background.fill.solid()
    s8.background.fill.fore_color.rgb = SLATE_BG
    _add_header_footer(s8, "Methodology", 8)

    s8.shapes.add_picture(str(IMG_DIR / "methodology_flowchart.png"), Inches(0.8), Inches(1.05), width=Inches(11.7))

    _add_card(
        s8, Inches(0.55), Inches(3.7), Inches(3.9), Inches(3.15),
        "Step 1: Data Collection / Setup",
        [
            "Load 31 Karnataka districts & regional crops into SQLite.",
            "Ingest AGMARKNET 2.0 CSV, MAMCOS Areca rates, and NASA POWER climate API.",
        ],
        NAVY,
    )
    _add_card(
        s8, Inches(4.7), Inches(3.7), Inches(3.9), Inches(3.15),
        "Step 2: Analysis / Processing",
        [
            "Remove duplicates & invalid targets; impute numeric (median) & categorical (mode) features.",
            "OneHotEncode + StandardScaler inside Pipeline to prevent data leakage.",
        ],
        GREEN,
    )
    _add_card(
        s8, Inches(8.85), Inches(3.7), Inches(3.9), Inches(3.15),
        "Step 3: Evaluation / Validation",
        [
            "5-fold CV & 80/20 split for yield (R², MAE, RMSE).",
            "Chronological 80/20 split for price forecasting (MAE, RMSE) + automated pytest suite.",
        ],
        BLUE_ACCENT,
    )

    # ---------------------------------------------------------
    # SLIDE 9: IMPLEMENTATION (9 / 14)
    # ---------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    s9.background.fill.solid()
    s9.background.fill.fore_color.rgb = SLATE_BG
    _add_header_footer(s9, "Implementation", 9)

    _add_card(
        s9, Inches(0.55), Inches(1.15), Inches(5.6), Inches(2.65),
        "Tools, Technologies & Frameworks Used",
        [
            "Backend & Security: Python 3.12, Flask 3.1, Flask-WTF (CSRF), Werkzeug Hashing.",
            "ML & Data: Scikit-learn, XGBoost, PyTorch (LSTM), Statsmodels (ARIMA), Pandas, NumPy, Joblib.",
            "Frontend & DB: HTML5, CSS3, Bootstrap 5, Chart.js, Matplotlib, SQLite (11 relational tables).",
        ],
        NAVY,
    )
    _add_card(
        s9, Inches(0.55), Inches(4.0), Inches(5.6), Inches(2.85),
        "Key Modules Developed",
        [
            "Auth & History: Secure farmer registration, login, session & prediction history.",
            "Yield & Price ML: Best-model selection + MAMCOS/AGMARKNET price anchoring.",
            "Profit & Top-5 Recommendation: 1 ha = 2.47105 acres conversion & profit ranking.",
            "Karnataka 31-District Hub & Bilingual EN/ಕನ್ನಡ UI + Daily Auto-Sync.",
        ],
        GREEN,
    )

    # Right side: Architecture diagram card
    arch_card = s9.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.4), Inches(1.15), Inches(6.35), Inches(5.7))
    arch_card.fill.solid()
    arch_card.fill.fore_color.rgb = WHITE
    arch_card.line.color.rgb = BORDER_GRAY
    tb_ah = s9.shapes.add_textbox(Inches(6.6), Inches(1.25), Inches(5.9), Inches(0.4))
    p_ah = tb_ah.text_frame.paragraphs[0]
    p_ah.text = "System Architecture / Design Diagram"
    p_ah.font.size = Pt(15)
    p_ah.font.bold = True
    p_ah.font.color.rgb = BLUE_ACCENT
    s9.shapes.add_picture(str(IMG_DIR / "system_architecture.png"), Inches(6.55), Inches(1.72), width=Inches(6.05))

    # ---------------------------------------------------------
    # SLIDE 10: RESULTS (10 / 14)
    # ---------------------------------------------------------
    s10 = prs.slides.add_slide(blank)
    s10.background.fill.solid()
    s10.background.fill.fore_color.rgb = SLATE_BG
    _add_header_footer(s10, "Results", 10)

    _add_card(
        s10, Inches(0.55), Inches(1.15), Inches(5.9), Inches(2.6),
        "Experimental Setup & Performance Metrics",
        [
            "Yield Dataset: 21 crops (incl. Arecanut, Coffee, Tea, Black Pepper, Cardamom, Raisins, Pomegranate), 80/20 split + 5-fold CV.",
            "Best Yield Model: XGBoost Regressor — R² = 0.9836, CV R² = 0.9797, MAE = 12.09 q/ha, RMSE = 25.76 q/ha.",
            "Live Price Anchoring: Sagara MAMCOS Arecanut (Rashi Edi) = ₹41,370/q; 30-day forecast = ₹42,086/q.",
            "Automated Verification: 13/13 pytest cases passed across DB, ML, Auth, and Karnataka routes.",
        ],
        NAVY,
    )

    # Charts on Slide 10
    if (IMG_DIR / "yield_model_comparison.png").exists():
        s10.shapes.add_picture(str(IMG_DIR / "yield_model_comparison.png"), Inches(6.65), Inches(1.15), width=Inches(6.1))
    if (IMG_DIR / "feature_importance.png").exists():
        s10.shapes.add_picture(str(IMG_DIR / "feature_importance.png"), Inches(0.55), Inches(3.9), width=Inches(5.9))

    _add_card(
        s10, Inches(6.65), Inches(3.9), Inches(6.1), Inches(2.95),
        "Output Highlights (Tables & Graphs)",
        [
            "Imported 53 official AGMARKNET 2.0 rows (08–10 Dec 2026) & 40 MAMCOS Arecanut rows (13 branches).",
            "Interactive Chart.js graphs clearly separate historical prices from ML forecasts.",
            "Top-5 crop recommendation table ranks crops by net estimated profit with agronomic reasons.",
        ],
        GREEN,
    )

    # ---------------------------------------------------------
    # SLIDE 11: DISCUSSION (11 / 14)
    # ---------------------------------------------------------
    s11 = prs.slides.add_slide(blank)
    s11.background.fill.solid()
    s11.background.fill.fore_color.rgb = SLATE_BG
    _add_header_footer(s11, "Discussion", 11)

    _add_card(
        s11, Inches(0.55), Inches(1.25), Inches(3.9), Inches(5.45),
        "Interpretation of Results",
        [
            "Tree-based ensemble models (XGBoost & Random Forest) outperformed Linear Regression by capturing nonlinear climate-soil interactions.",
            "Crop type, rainfall, soil nutrients (NPK), and irrigation emerged as top yield drivers.",
            "Anchoring forecasts to live MAMCOS & AGMARKNET prices eliminated synthetic price drift.",
        ],
        NAVY,
    )
    _add_card(
        s11, Inches(4.7), Inches(1.25), Inches(3.9), Inches(5.45),
        "Comparison with Existing Work",
        [
            "Unlike single-purpose yield or price apps, our platform integrates yield, price, cost, and profit.",
            "Covers all 31 Karnataka districts with region-specific crops rather than generic national lists.",
            "Supports Kannada (ಕನ್ನಡ) UI and offline SQLite caching, unlike online-only portals.",
        ],
        GREEN,
    )
    _add_card(
        s11, Inches(8.85), Inches(1.25), Inches(3.9), Inches(5.45),
        "Strengths and Limitations",
        [
            "Strengths: Modular architecture, CSRF/SQLi security, transparent model metrics, and daily sync.",
            "Limitations: Live AGMARKNET portal uses CAPTCHA; automated sync requires DATA_GOV_IN_API_KEY or CSV upload.",
            "Long-horizon forecasts (>90 days) carry higher market & weather uncertainty.",
        ],
        BLUE_ACCENT,
    )

    # ---------------------------------------------------------
    # SLIDE 12: CONCLUSION (12 / 14)
    # ---------------------------------------------------------
    s12 = prs.slides.add_slide(blank)
    s12.background.fill.solid()
    s12.background.fill.fore_color.rgb = SLATE_BG
    _add_header_footer(s12, "Conclusion", 12)

    _add_card(
        s12, Inches(0.55), Inches(1.25), Inches(3.9), Inches(5.45),
        "Summary of Contributions",
        [
            "Built a full-stack ML agricultural decision-support web app using Flask, SQLite, and Bootstrap 5.",
            "Implemented end-to-end data cleaning, validation, yield regression, time-series price forecasting, and profit ranking.",
            "Integrated all 31 Karnataka districts, regional crops, and English/Kannada localization.",
        ],
        NAVY,
    )
    _add_card(
        s12, Inches(4.7), Inches(1.25), Inches(3.9), Inches(5.45),
        "Key Findings",
        [
            "XGBoost Regressor achieved R² = 0.9836 on the 21-crop cleaned dataset.",
            "Combining authentic MAMCOS & AGMARKNET 2.0 prices with ML forecasts gives realistic income estimates.",
            "Offline-first SQLite caching ensures uninterrupted access for rural users.",
        ],
        GREEN,
    )
    _add_card(
        s12, Inches(8.85), Inches(1.25), Inches(3.9), Inches(5.45),
        "Scope for Future Work",
        [
            "Automated scheduled API sync with live data.gov.in & e-NAM credentials.",
            "Satellite NDVI & soil moisture integration via Bhuvan / Sentinel APIs.",
            "Voice-assisted Kannada input and SMS/WhatsApp mandi price alerts.",
        ],
        BLUE_ACCENT,
    )

    # ---------------------------------------------------------
    # SLIDE 13: REFERENCES (13 / 14)
    # ---------------------------------------------------------
    s13 = prs.slides.add_slide(blank)
    s13.background.fill.solid()
    s13.background.fill.fore_color.rgb = SLATE_BG
    _add_header_footer(s13, "References", 13)

    refs = [
        "1. T. Van Klompenburg, A. Kassahun, and C. Catal, 'Crop yield prediction using machine learning: A systematic literature review,' Computers and Electronics in Agriculture, vol. 177, 2020.",
        "2. T. Chen and C. Guestrin, 'XGBoost: A Scalable Tree Boosting System,' Proc. 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 2016.",
        "3. S. Hochreiter and J. Schmidhuber, 'Long Short-Term Memory,' Neural Computation, vol. 9, no. 8, pp. 1735–1780, 1997.",
        "4. Directorate of Marketing & Inspection (DMI), Ministry of Agriculture & Farmers Welfare, 'AGMARKNET 2.0 Marketwise Price & Arrival Portal,' https://agmarknet.gov.in/, 2026.",
        "5. Malnad Areca Marketing Co-operative Society (MAMCOS), 'Areca Market Rates (Shivamogga & Malnad Branches),' https://mamcos.info/public/areca-market-rates, 2026.",
        "6. Open Government Data (OGD) Platform India & e-NAM, https://data.gov.in/ and https://enam.gov.in/, 2026.",
        "7. NASA Langley Research Center, 'POWER Project Agroclimatology API,' https://power.larc.nasa.gov/, 2026.",
    ]
    _add_card(s13, Inches(0.65), Inches(1.25), Inches(12.0), Inches(5.5), "Academic & Official Data References", refs, NAVY)

    # ---------------------------------------------------------
    # SLIDE 14: THANK YOU! (14 / 14)
    # ---------------------------------------------------------
    s14 = prs.slides.add_slide(blank)
    s14.background.fill.solid()
    s14.background.fill.fore_color.rgb = NAVY

    tb_ty = s14.shapes.add_textbox(Inches(1.0), Inches(2.0), Inches(11.3), Inches(2.2))
    tf_ty = tb_ty.text_frame
    p_ty = tf_ty.paragraphs[0]
    p_ty.alignment = PP_ALIGN.CENTER
    p_ty.text = "Thank You!"
    p_ty.font.size = Pt(54)
    p_ty.font.bold = True
    p_ty.font.color.rgb = WHITE

    p_sub = tf_ty.add_paragraph()
    p_sub.alignment = PP_ALIGN.CENTER
    p_sub.text = "Questions & Viva Discussion"
    p_sub.font.size = Pt(22)
    p_sub.font.color.rgb = GOLD

    tb_ft = s14.shapes.add_textbox(Inches(1.0), Inches(5.2), Inches(11.3), Inches(1.2))
    tf_ft = tb_ft.text_frame
    p_f1 = tf_ft.paragraphs[0]
    p_f1.alignment = PP_ALIGN.CENTER
    p_f1.text = "Smart Crop Yield and Price Predictor Using Machine Learning"
    p_f1.font.size = Pt(16)
    p_f1.font.bold = True
    p_f1.font.color.rgb = WHITE

    p_f2 = tf_ft.add_paragraph()
    p_f2.alignment = PP_ALIGN.CENTER
    p_f2.text = "JNNCE, Shivamogga | Dept. of CSE | Batch A2 | December 15, 2026   (14 / 14)"
    p_f2.font.size = Pt(13)
    p_f2.font.color.rgb = BORDER_GRAY

    prs.save(str(OUT_PPTX))
    return OUT_PPTX


if __name__ == "__main__":
    out = build_presentation()
    print(f"Presentation saved successfully -> {out}")
