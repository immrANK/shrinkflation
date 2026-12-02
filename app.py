"""
Shrinkflation & Food Inflation Analytics  --  Streamlit dashboard
Principles of Management & Economics (EL Phase II), RV College of Engineering

DATA NOTE
---------
The Circana UPC microdata used in [1] is licensed and was not available to us.
Every number in the aggregate tables below was digitised from the figures / tables
published in [1] (approximate where read off a chart). The UPC-level sample is
SYNTHETIC: it is generated to reproduce those published aggregates, and the
gradient-boosting model is trained on that reconstructed sample.
"""
from html import escape
from itertools import product

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Shrinkflation Analytics", page_icon="📉", layout="wide",
                   initial_sidebar_state="expanded")

YEARS = list(range(2012, 2020))
PALETTE = ["#2563eb", "#e76f51", "#16a085", "#f4a261", "#8b5cf6", "#64748b", "#06b6d4"]
TRUE_BETA = 0.235  # size elasticity built into the reconstructed sample (gives ~3.7 pp bias)

# ----------------------------------------------------------------------------
# 1. RECONSTRUCTED AGGREGATE TABLES (digitised from [1])
# ----------------------------------------------------------------------------
st.markdown("""
<style>
    .stApp { background: #f3f6fb; }
    [data-testid="stSidebar"] {
        background: #f8faff;
        border-right: 1px solid #dce5f2;
    }
    [data-testid="stHeader"] { background: #f3f6fb; }
    .block-container { padding-top: 1.8rem; padding-bottom: 2rem; }
    h1, h2, h3 { color: #183153; letter-spacing: -0.02em; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: 0.55rem 0.7rem; border-radius: 0.7rem; margin: 0.15rem 0;
        transition: background-color 160ms ease, color 160ms ease;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: #edf3fc;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
        background: #e4edff; color: #174ea6; font-weight: 650;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] input {
        accent-color: #2563eb;
    }
    [data-testid="stMetric"] {
        background: #ffffff; border: 1px solid #dce5f2; border-radius: 12px;
        padding: 0.8rem 1rem; box-shadow: 0 3px 12px rgba(28, 54, 91, 0.06);
    }
    [data-testid="stPlotlyChart"] {
        background: #ffffff; border: 1px solid #e1e8f2; border-radius: 12px;
        padding: 0.35rem; box-shadow: 0 3px 12px rgba(28, 54, 91, 0.04);
    }
    .stButton > button[kind="primary"] { background: #2563eb; border-color: #2563eb; }
</style>
""", unsafe_allow_html=True)

SIZE_DECOMP = pd.DataFrame({
    "year": YEARS,
    "total_change_pct": [0, 0.5, -0.8, -3.6, -7.1, -8.7, -10.6, -14.6],
    "entry_effect_pct": [0, -0.6, -2.2, -5.6, -8.8, -11.3, -14.0, -15.0],
    "exit_effect_pct": [0, 1.1, 1.9, 2.4, 2.1, 3.0, 3.8, 0.9],
    "continuing_effect_pct": [0, 0.0, -0.4, -0.4, -0.4, -0.4, -0.4, -0.5],
})  # Fig. 3 of [1]

INDICES = pd.DataFrame({
    "year": YEARS,
    "size_corrected_hedonic": [100, 100.1, 101.0, 101.2, 99.9, 99.3, 98.7, 99.7],
    "size_omitted_hedonic": [100, 99.5, 100.0, 99.8, 98.1, 96.9, 95.7, 96.0],
    "unit_price_hedonic": [100, 100.1, 101.9, 102.0, 100.8, 100.1, 99.4, 100.4],
    "matched_chained": [100, 99.9, 102.3, 102.7, 101.4, 101.0, 100.7, 100.3],
    "fixed_basket_chained": [100, 100.0, 102.3, 103.2, 102.8, 103.3, 103.5, 104.6],
    "official_cpi": [100, 100.4, 104.1, 103.6, 101.6, 102.6, 103.4, 104.1],
})  # Figs. 5-6 of [1]

LIFECYCLE = pd.DataFrame([
    ["Entering (E) - total", 29.0, 26.7, 64.3, -43.8],
    ["  of which: replaces exiting UPC", 0.02, 0.32, 44.1, -23.7],
    ["  of which: adds a different size", 0.63, 0.40, 52.3, -38.2],
    ["  of which: distinct new product", 28.4, 26.0, 66.3, -45.4],
    ["Exiting (X)", 15.3, 13.5, 62.7, -43.5],
    ["Continuing (C)", 55.7, 59.8, 0.83, -0.6],
], columns=["classification", "upc_share_pct", "sales_share_pct", "pct_smaller", "avg_size_drop_pct"])  # Table 1 of [1]

Y1 = list(range(2013, 2020))
SEGMENTS = {
    "Unit-pricing law (Fig. 9)": pd.DataFrame({
        "year": Y1,
        "UPL states": [-0.2, -0.9, -1.9, -3.14, -2.9, -3.5, -4.68],
        "Non-UPL border states": [-0.2, -1.2, -2.5, -3.92, -3.3, -4.1, -5.40]}),
    "Household income (Fig. 10)": pd.DataFrame({
        "year": Y1,
        "<$25k": [-0.1, -0.9, -2.8, -4.65, -4.45, -5.6, -7.16],
        "$25-50k": [-0.1, -1.0, -2.8, -4.90, -5.05, -6.5, -8.09],
        "$50-70k": [-0.1, -0.9, -2.8, -4.80, -4.80, -6.2, -7.95],
        ">$70k": [0.1, -0.8, -2.8, -5.35, -5.60, -7.1, -8.79]}),
    "Outlet type (Fig. 11)": pd.DataFrame({
        "year": Y1,
        "Club": [1.6, 5.8, 5.2, 3.4, 8.4, 4.1, 2.24],
        "Mass": [0.2, -0.7, -2.2, -3.5, -2.9, -3.6, -3.91],
        "Dollar": [-0.1, -2.0, -2.8, -4.6, -5.2, -6.0, -6.24],
        "Convenience": [0.7, -1.3, -3.7, -6.3, -5.4, -6.0, -8.02],
        "Grocery": [-0.1, -1.2, -3.0, -5.1, -5.8, -7.0, -8.70]}),
    "Package bulkiness (Fig. 12)": pd.DataFrame({
        "year": Y1,
        "Bulky (> +1 SD)": [1.4, 2.2, 2.3, 0.71, 2.4, 1.8, 3.01],
        "Non-bulky": [0.0, -0.8, -3.1, -5.33, -6.5, -7.9, -11.01]}),
    "Sugary vs other (Fig. 13)": pd.DataFrame({
        "year": Y1,
        "Sugary categories": [-0.9, -1.6, -3.7, -7.21, -8.8, -10.6, -17.47],
        "Other categories": [0.3, -0.6, -2.4, -4.81, -4.9, -6.3, -5.78]}),
}

CATEGORY_GAP = pd.DataFrame([
    ["Other misc. foods", 8.7, 2.0], ["Noncarbonated juices & drinks", 6.2, 4.0],
    ["Snacks", 5.3, 6.0], ["Carbonated drinks", 5.1, 8.0], ["Cheese & related", 3.6, 5.0],
    ["Other dairy", 3.5, 2.5], ["Bread", 3.1, 1.0], ["Candy & gum", 2.9, 7.0],
    ["Cakes/cupcakes/cookies", 2.9, 2.0], ["Coffee", 2.9, 4.0], ["Milk", 2.7, 1.0],
    ["Canned fruits & veg", 2.6, 2.0], ["Rice/pasta/cornmeal", 2.1, 5.0],
    ["Breakfast cereal", 1.9, 4.0], ["Eggs", 1.8, 1.0], ["Biscuits/rolls/muffins", 1.8, 5.0],
    ["Fats & oils", 1.8, 2.0], ["Tea & other beverages", 1.7, 3.5], ["Ice cream", 1.7, 1.5],
    ["Frozen fruits & veg", 1.6, 2.0],
], columns=["category", "expenditure_share_pct", "size_bias_gap_pp"])  # approx., read from Fig. 7 of [1]

# ----------------------------------------------------------------------------
# 2. SYNTHETIC UPC-LEVEL SAMPLE (generated to reproduce the aggregates above)
# ----------------------------------------------------------------------------
CAT_SPEC = {  # intercept (ln price), mean ln size, mean sugar g, sugary flag
    "Candy": (0.6, 4.6, 40, 1), "Carbonated drinks": (0.9, 6.9, 30, 1),
    "Snacks": (0.7, 5.0, 3, 0), "Cheese": (1.3, 5.3, 1, 0), "Milk": (1.1, 7.2, 12, 0),
    "Eggs": (1.0, 6.5, 0, 0), "Cereal": (1.2, 5.9, 12, 0), "Coffee": (2.0, 5.8, 0, 0),
    "Bread": (0.9, 6.1, 4, 0), "Ice cream": (1.5, 6.4, 20, 1),
}
FEATS = ["year", "cat_code", "national_brand", "protein_g", "fiber_g", "sat_fat_g",
         "sodium_mg", "sugar_g", "n_claims", "ln_size"]


@st.cache_data(show_spinner=False)
def make_upc_sample(n_per_year: int = 500, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    names = list(CAT_SPEC)
    cum = dict(zip(SIZE_DECOMP.year, SIZE_DECOMP.total_change_pct))
    drift = dict(zip(INDICES.year, np.log(INDICES.size_corrected_hedonic / 100)))
    frames = []
    for y in YEARS:
        cat = rng.choice(names, n_per_year)
        spec = np.array([CAT_SPEC[c] for c in cat])
        life = np.where(y == 2012, "C", rng.choice(["E", "X", "C"], n_per_year, p=[0.29, 0.153, 0.557]))
        ln_size = spec[:, 1] + rng.normal(0, 0.55, n_per_year) + np.select(
            [life == "E", life == "X"], [-0.12, -0.05], 0.0)
        ln_size = ln_size - ln_size.mean() + 5.6 + np.log1p(cum[y] / 100)  # year mean follows Fig. 3
        brand = rng.binomial(1, 0.62, n_per_year)
        protein = np.clip(rng.normal(4, 3, n_per_year), 0, None)
        fiber = np.clip(rng.normal(2, 1.5, n_per_year), 0, None)
        satfat = np.clip(rng.normal(2.5, 2, n_per_year), 0, None)
        sodium = np.clip(rng.normal(180, 120, n_per_year), 0, None)
        sugar = np.clip(spec[:, 2] + rng.normal(0, 4, n_per_year), 0, None)
        claims = rng.poisson(1.1, n_per_year)
        ln_p = (spec[:, 0] + TRUE_BETA * (ln_size - 5.6) + 0.18 * brand + 0.006 * protein
                + 0.015 * fiber - 0.004 * satfat + 0.0002 * sodium - 0.002 * sugar
                + 0.04 * claims + drift[y] + rng.normal(0, 0.10, n_per_year))
        frames.append(pd.DataFrame({
            "year": y, "category": cat, "lifecycle": life, "size_g": np.exp(ln_size).round(1),
            "price_usd": np.exp(ln_p).round(2), "national_brand": brand,
            "protein_g": protein.round(1), "fiber_g": fiber.round(1), "sat_fat_g": satfat.round(1),
            "sodium_mg": sodium.round(0), "sugar_g": sugar.round(1), "n_claims": claims,
            "ln_size": ln_size, "ln_price": ln_p}))
    df = pd.concat(frames, ignore_index=True)
    df.insert(0, "upc_id", [f"UPC{i:05d}" for i in range(len(df))])
    df["cat_code"] = df["category"].map({n: i for i, n in enumerate(names)})
    return df


# ----------------------------------------------------------------------------
# 3. PLOT HELPERS (progressive client-side drawing)
# ----------------------------------------------------------------------------
def animated_line_chart(df, x, cols, title, ytitle, height=470, show_markers=True):
    values = df[cols].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Chart '{title}' contains non-finite values.")

    width = 960
    left, right, top, bottom = 78, 930, 62, height - 122
    low, high = float(values.min()), float(values.max())
    padding = (high - low) * 0.12 if high > low else max(abs(high) * 0.04, 0.5)
    low, high = low - padding, high + padding
    x_values = df[x].tolist()
    x_positions = [
        left + (right - left) * i / max(1, len(x_values) - 1)
        for i in range(len(x_values))
    ]
    y_position = lambda value: bottom - (float(value) - low) / (high - low) * (bottom - top)

    grid = []
    for tick in range(5):
        value = high - (high - low) * tick / 4
        y = y_position(value)
        grid.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" class="shrink-line-grid"/>'
            f'<text x="{left - 12}" y="{y + 4:.1f}" class="shrink-line-tick" '
            f'text-anchor="end">{value:.2f}</text>'
        )
    tick_indexes = sorted(set(np.linspace(
        0, len(x_values) - 1, min(8, len(x_values)), dtype=int)))
    x_ticks = "".join(
        f'<text x="{x_positions[index]:.1f}" y="{bottom + 25}" class="shrink-line-tick" '
        f'text-anchor="middle">'
        f'{escape(str(x_values[index]))}</text>'
        for index in tick_indexes
    )

    paths = []
    dots = []
    legend = []
    legend_x, legend_y = left, height - 54
    for series_index, column in enumerate(cols):
        color = PALETTE[series_index % len(PALETTE)]
        points = [
            (x_positions[i], y_position(value))
            for i, value in enumerate(df[column].tolist())
        ]
        path_d = " ".join(
            ("M" if i == 0 else "L") + f" {px:.1f} {py:.1f}"
            for i, (px, py) in enumerate(points)
        )
        delay = series_index * 0.14
        paths.append(
            f'<path d="{path_d}" pathLength="1" class="shrink-line-series" stroke="{color}" '
            f'style="animation-delay:{delay:.2f}s"/>'
        )
        if show_markers:
            for (px, py), value, year in zip(points, df[column].tolist(), x_values):
                dots.append(
                    f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="{color}" '
                    f'class="shrink-line-point" style="animation-delay:{1.35 + delay:.2f}s">'
                    f'<title>{escape(str(column))} · {escape(str(year))}: {float(value):.3g}</title></circle>'
                )
        label = column.replace("_", " ")
        label_width = max(125, 24 + len(label) * 7)
        if legend_x + label_width > width - 18:
            legend_x = left
            legend_y += 23
        legend.append(
            f'<g transform="translate({legend_x},{legend_y})">'
            f'<line x1="0" y1="0" x2="22" y2="0" stroke="{color}" stroke-width="3"/>'
            f'<text x="29" y="4" class="shrink-line-legend">{escape(label)}</text></g>'
        )
        legend_x += label_width

    markup = f"""
    <style>
        .shrink-line-card {{ background: #fff; border: 1px solid #e1e8f2; border-radius: 12px;
                             padding: 8px; box-shadow: 0 3px 12px rgba(28,54,91,.04); }}
        .shrink-line-svg {{ width: 100%; height: auto; display: block; }}
        .shrink-line-title {{ fill: #183153; font-size: 19px; font-weight: 700; }}
        .shrink-line-axis {{ stroke: #94a3b8; stroke-width: 1; }}
        .shrink-line-grid {{ stroke: #e8edf5; stroke-width: 1; }}
        .shrink-line-tick, .shrink-line-axis-title {{ fill: #52647a; font-size: 12px; }}
        .shrink-line-legend {{ fill: #34445a; font-size: 12px; }}
        .shrink-line-series {{ fill: none; stroke-width: 3; stroke-linecap: round; stroke-linejoin: round;
                               stroke-dasharray: 1; stroke-dashoffset: 1;
                               animation: shrinkLineDraw 1.7s cubic-bezier(.2,.7,.25,1) forwards; }}
        .shrink-line-point {{ opacity: 0; stroke: #fff; stroke-width: 1.5;
                              animation: shrinkLineAppear .28s ease-out forwards; }}
        @keyframes shrinkLineDraw {{ to {{ stroke-dashoffset: 0; }} }}
        @keyframes shrinkLineAppear {{ to {{ opacity: 1; }} }}
        @media (prefers-reduced-motion: reduce) {{
            .shrink-line-series {{ animation: none; stroke-dashoffset: 0; }}
            .shrink-line-point {{ animation: none; opacity: 1; }}
        }}
    </style>
    <div class="shrink-line-card">
    <svg class="shrink-line-svg" viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title, quote=True)}">
      <text x="{left}" y="34" class="shrink-line-title">{escape(title)}</text>
      {''.join(grid)}
      <line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" class="shrink-line-axis"/>
      <line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" class="shrink-line-axis"/>
      {x_ticks}
      <text x="20" y="{(top + bottom) / 2:.1f}" class="shrink-line-axis-title"
            text-anchor="middle" transform="rotate(-90 20 {(top + bottom) / 2:.1f})">{escape(ytitle)}</text>
      <g>{''.join(paths)}</g><g>{''.join(dots)}</g><g>{''.join(legend)}</g>
    </svg></div>
    """
    st.html(markup)


def live_lines(df, x, cols, title, ytitle):
    animated_line_chart(df, x, cols, title, ytitle)


def animated_category_bars(df):
    rows = []
    for index, row in enumerate(df.itertuples(index=False)):
        category = escape(str(row.category))
        value = float(row.size_bias_gap_pp)
        delay = index * 0.035
        rows.append(
            f'<div class="shrink-bar-row"><span class="shrink-bar-label">{category}</span>'
            f'<div class="shrink-bar-track"><div class="shrink-bar-fill" '
            f'style="width:{max(0, min(100, value / 9 * 100)):.1f}%;'
            f'animation-delay:{delay:.3f}s"></div></div>'
            f'<span class="shrink-bar-value">{value:.1f}</span></div>'
        )
    height = max(280, 90 + 28 * len(rows))
    markup = f"""
    <style>
      .shrink-bar-card {{ background: #fff; border: 1px solid #e1e8f2; border-radius: 12px;
                          padding: 18px 20px; box-shadow: 0 3px 12px rgba(28,54,91,.04);
                          color: #26364b; font-family: Arial, sans-serif; }}
      .shrink-bar-title {{ margin: 0 0 14px; color: #183153; font-size: 17px; }}
      .shrink-bar-row {{ display: grid; grid-template-columns: minmax(150px, 230px) minmax(90px, 1fr) 42px;
                         align-items: center; gap: 12px; min-height: 25px; font-size: 12px; }}
      .shrink-bar-label {{ overflow: hidden; white-space: nowrap; text-overflow: ellipsis; }}
      .shrink-bar-track {{ height: 12px; border-radius: 8px; overflow: hidden; background: #edf2f8; }}
      .shrink-bar-fill {{ height: 100%; border-radius: inherit; transform: scaleX(0); transform-origin: left center;
                         background: linear-gradient(90deg, #4f8df7, #25a18e);
                         animation: shrinkBarGrow 1.25s cubic-bezier(.2,.7,.25,1) forwards; }}
      .shrink-bar-value {{ text-align: right; font-variant-numeric: tabular-nums; color: #52647a; }}
      @keyframes shrinkBarGrow {{ to {{ transform: scaleX(1); }} }}
      @media (prefers-reduced-motion: reduce) {{
          .shrink-bar-fill {{ animation: none; transform: scaleX(1); }}
      }}
    </style>
    <div class="shrink-bar-card" role="img" aria-label="Category size-bias gap bar chart">
      <h3 class="shrink-bar-title">Size-bias gap by category</h3>{''.join(rows)}
    </div>
    """
    st.html(markup)


def to_csv(df):
    return df.to_csv(index=False).encode()


# ----------------------------------------------------------------------------
# 4. LIVE BOOSTING MODEL
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Training gradient-boosting models on the reconstructed sample...")
def train_staged(n_est, lr, depth, seed=0):
    df = make_upc_sample()
    tr, te = train_test_split(df, test_size=0.25, random_state=seed)
    f_wo = [f for f in FEATS if f != "ln_size"]
    kw = dict(n_estimators=n_est, learning_rate=lr, max_depth=depth, subsample=0.8, random_state=seed)
    m_w = GradientBoostingRegressor(**kw).fit(tr[FEATS], tr.ln_price)
    m_o = GradientBoostingRegressor(**kw).fit(tr[f_wo], tr.ln_price)
    rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))
    tr_rmse = [rmse(tr.ln_price.values, p) for p in m_w.staged_predict(tr[FEATS])]
    te_pred = [p for p in m_w.staged_predict(te[FEATS])]
    te_rmse = [rmse(te.ln_price.values, p) for p in te_pred]
    te_r2 = [1 - np.mean((te.ln_price.values - p) ** 2) / np.var(te.ln_price.values) for p in te_pred]
    shifted = te[FEATS].copy(); shifted["ln_size"] -= 0.3
    elast = [float(np.mean(a - b) / 0.3) for a, b in
             zip(m_w.staged_predict(te[FEATS]), m_w.staged_predict(shifted))]
    ref = df.sample(300, random_state=1)  # fixed basket of attributes, re-priced in each year
    ref_all = pd.concat([ref.assign(year=y) for y in YEARS])

    def year_index(model, feats):
        out = []
        for p in model.staged_predict(ref_all[feats]):
            ye = p.reshape(len(YEARS), -1).mean(axis=1)
            out.append(100 * np.exp(ye - ye[0]))
        return np.array(out)

    return dict(tr_rmse=tr_rmse, te_rmse=te_rmse, te_r2=te_r2, te_pred=te_pred, te_y=te.ln_price.values,
                elast=elast, idx_w=year_index(m_w, FEATS), idx_o=year_index(m_o, f_wo),
                imp=dict(zip(FEATS, m_w.feature_importances_)))


@st.cache_data(show_spinner=False)
def benchmark_settings(seed=0):
    """Compare a small, fixed settings grid using the same held-out split."""
    df = make_upc_sample()
    tr, te = train_test_split(df, test_size=0.25, random_state=seed)
    rows = []
    for n_est, lr, depth in product((100, 200), (0.05, 0.1), (2, 3)):
        model = GradientBoostingRegressor(
            n_estimators=n_est, learning_rate=lr, max_depth=depth,
            subsample=0.8, random_state=seed)
        model.fit(tr[FEATS], tr.ln_price)
        pred = model.predict(te[FEATS])
        rmse = float(np.sqrt(np.mean((te.ln_price.values - pred) ** 2)))
        r2 = float(1 - np.mean((te.ln_price.values - pred) ** 2) / np.var(te.ln_price.values))
        rows.append({"Trees": n_est, "Learning rate": lr, "Max depth": depth,
                     "Validation RMSE": rmse, "Validation R²": r2})
    return pd.DataFrame(rows).sort_values("Validation RMSE").reset_index(drop=True)


def render_live(res, k, ph, n_est):
    it = np.arange(1, k + 1)
    loss = pd.DataFrame({
        "iteration": it,
        "train RMSE": res["tr_rmse"][:k],
        "validation RMSE": res["te_rmse"][:k],
    })
    y, p = res["te_y"][:400], res["te_pred"][k - 1][:400]
    f2 = go.Figure(go.Scatter(x=y, y=p, mode="markers", marker=dict(color=PALETTE[2], size=5, opacity=0.6), name="test UPCs"))
    f2.add_trace(go.Scatter(x=[y.min(), y.max()], y=[y.min(), y.max()], mode="lines",
                            line=dict(color="red", dash="dash"), name="45° line"))
    f2.update_layout(title="Predicted vs actual ln price (test set)", xaxis_title="actual", yaxis_title="predicted")
    elasticity = pd.DataFrame({
        "iteration": it,
        "learned size elasticity": res["elast"][:k],
        "target β": [TRUE_BETA] * k,
    })
    model_index = pd.DataFrame({
        "year": YEARS,
        "model: size included": res["idx_w"][k - 1],
        "model: size omitted": res["idx_o"][k - 1],
        "published: corrected": INDICES.size_corrected_hedonic,
        "published: omitted": INDICES.size_omitted_hedonic,
    })
    gap = res["idx_w"][k - 1][-1] - res["idx_o"][k - 1][-1]
    with ph["kpi"].container():
        a, b, c, d = st.columns(4)
        a.metric("Iteration", f"{k}/{n_est}")
        b.metric("Test RMSE (ln p)", f"{res['te_rmse'][k - 1]:.3f}")
        c.metric("Validation R²", f"{res['te_r2'][k - 1]:.3f}")
        d.metric("Learned size elasticity", f"{res['elast'][k - 1]:.3f}")
    st.caption(f"At this iteration, the model-implied 2019 size-included vs omitted index gap is {gap:.1f} pp "
               "(published reference: 3.7 pp).")
    with ph["f1"].container():
        animated_line_chart(loss, "iteration", ["train RMSE", "validation RMSE"],
                            "Boosting loss curve (ln price)", "RMSE", show_markers=False)
    ph["f2"].plotly_chart(f2, width="stretch")
    with ph["f3"].container():
        animated_line_chart(elasticity, "iteration", ["learned size elasticity", "target β"],
                            "Learned price-size elasticity", "∂ ln p / ∂ ln size", show_markers=False)
    with ph["f4"].container():
        animated_line_chart(model_index, "year", list(model_index.columns[1:]),
                            "Model-implied hedonic index (2012 = 100)", "index")


# ----------------------------------------------------------------------------
# 5. SIDEBAR / NAVIGATION
# ----------------------------------------------------------------------------
st.sidebar.title("📉 Shrinkflation Analytics")
st.sidebar.markdown("#### Explore")
SECTIONS = [
    "Overview", "Dataset", "Size dynamics", "Hedonic index", "Category analysis",
    "Market drivers", "Live model (boosting)", "Provenance & references",
]
SECTION_ICONS = {
    "Overview": "🏠", "Dataset": "🧾", "Size dynamics": "📦", "Hedonic index": "📈",
    "Category analysis": "🍎", "Market drivers": "🛒", "Live model (boosting)": "🧠",
    "Provenance & references": "📚",
}
SECTION = st.sidebar.radio(
    "Section", SECTIONS,
    format_func=lambda section: f"{SECTION_ICONS[section]}  {section}",
    label_visibility="collapsed",
)

# ----------------------------------------------------------------------------
# 6. SECTIONS
# ----------------------------------------------------------------------------
if SECTION == "Overview":
    st.title("Shrinkflation & Food Inflation")
    st.caption("U.S. packaged-food scanner evidence, 2012–2019 · package-size dynamics, hedonic index bias, consumer-attention drivers")
    c = st.columns(4)
    c[0].metric("Avg. package weight, 2012→2019", "−14.6%")
    c[1].metric("Classic downsizing (share of UPCs)", "0.84%")
    c[2].metric("Inflation understated if size omitted", "3.7 pp")
    c[3].metric("Food categories / product types", "57 / 2,092")
    left, right = st.columns(2)
    with left:
        live_lines(SIZE_DECOMP, "year", ["total_change_pct", "entry_effect_pct", "exit_effect_pct", "continuing_effect_pct"],
                   "Where the size decline comes from (cumulative %)", "% change in avg. UPC size")
    with right:
        live_lines(INDICES, "year", ["size_corrected_hedonic", "size_omitted_hedonic", "official_cpi"],
                   "Food-at-home price indices (2012 = 100)", "index")
    st.info("Use the left navigation to explore the dataset, package-size trends, price indices, market drivers, "
            "and the interactive model.")

elif SECTION == "Dataset":
    st.title("Dataset")
    st.caption("Browse the reconstructed aggregate tables and the synthetic UPC-level sample used by the model.")
    st.warning("**Reconstructed dataset.** Aggregate tables were digitised from the figures/tables published in [1] "
               "(chart readings are approximate). The UPC-level sample is **synthetic**, generated to reproduce those "
               "aggregates. It is not the licensed Circana microdata.")
    tabs = st.tabs(["Size decomposition", "Price indices", "Lifecycle table", "Segments", "Category gaps", "UPC sample"])
    with tabs[0]:
        st.caption("Fig. 3 · cumulative % change in average UPC size vs 2012")
        a, b = st.columns([1, 1.3]); a.dataframe(SIZE_DECOMP, hide_index=True, width="stretch")
        with b:
            animated_line_chart(SIZE_DECOMP, "year", list(SIZE_DECOMP.columns[1:]), "Size decomposition", "%")
        a.download_button("Download CSV", to_csv(SIZE_DECOMP), "size_decomposition.csv")
    with tabs[1]:
        st.caption("Figs. 5–6 · price indices, 2012 = 100 (annual inflation derived below)")
        infl = INDICES.set_index("year").pct_change().mul(100).round(2).add_suffix("_infl_pct").reset_index()
        a, b = st.columns([1.2, 1.3]); a.dataframe(INDICES, hide_index=True, width="stretch")
        a.dataframe(infl[["year", "size_corrected_hedonic_infl_pct", "size_omitted_hedonic_infl_pct"]].iloc[1:],
                    hide_index=True, width="stretch")
        with b:
            animated_line_chart(INDICES, "year", list(INDICES.columns[1:]), "Price indices", "index")
        a.download_button("Download CSV", to_csv(INDICES), "price_indices.csv")
    with tabs[2]:
        st.caption("Table 1 · product turnover and size reduction (average 2012–2019)")
        a, b = st.columns([1.3, 1])
        a.dataframe(LIFECYCLE, hide_index=True, width="stretch")
        top = LIFECYCLE.iloc[[0, 4, 5]]
        fig = go.Figure([go.Bar(x=top.classification, y=top.upc_share_pct, name="UPC share", marker_color=PALETTE[0]),
                         go.Bar(x=top.classification, y=top.sales_share_pct, name="Sales share", marker_color=PALETTE[3])])
        fig.update_layout(barmode="group", height=360, template="plotly_white", margin=dict(t=20))
        b.plotly_chart(fig, width="stretch")
    with tabs[3]:
        name = st.selectbox("Segment table", list(SEGMENTS))
        df = SEGMENTS[name]
        a, b = st.columns([1, 1.4]); a.dataframe(df, hide_index=True, width="stretch")
        with b:
            animated_line_chart(df, "year", list(df.columns[1:]), name, "cumulative % size change")
        a.download_button("Download CSV", to_csv(df), "segment.csv")
    with tabs[4]:
        st.caption("Fig. 7 · gap between size-corrected and size-omitted hedonic indices (approximate reading)")
        a, b = st.columns([1, 1.4]); a.dataframe(CATEGORY_GAP, hide_index=True, width="stretch")
        s = CATEGORY_GAP.sort_values("size_bias_gap_pp")
        b.plotly_chart(go.Figure(go.Bar(x=s.size_bias_gap_pp, y=s.category, orientation="h", marker_color=PALETTE[0]))
                       .update_layout(height=520, template="plotly_white", margin=dict(t=10)), width="stretch")
    with tabs[5]:
        upc = make_upc_sample()
        st.caption(f"Synthetic UPC-level sample · {len(upc):,} rows · generated to follow Fig. 3 (mean size path) and "
                   f"Fig. 5 (price drift); built-in size elasticity β = {TRUE_BETA}")
        shown = upc.drop(columns=["ln_size", "ln_price", "cat_code"])
        yr = st.multiselect("Filter year", YEARS, default=[2012, 2019])
        st.dataframe(shown[shown.year.isin(yr)] if yr else shown, hide_index=True, width="stretch", height=330)
        g = upc.groupby("year").size_g.mean().reset_index()
        g["avg_size_vs_2012_pct"] = (g.size_g / g.size_g.iloc[0] - 1) * 100
        animated_line_chart(g, "year", ["avg_size_vs_2012_pct"],
                            "Sample check: mean package size vs 2012 (%)", "%")
        st.download_button("Download full sample CSV", to_csv(upc), "upc_sample_reconstructed.csv")

elif SECTION == "Size dynamics":
    st.title("Package-size dynamics")
    st.caption("This section explains how average package size changed over time and separates the effects of products entering, exiting, and continuing.")
    live_lines(SIZE_DECOMP, "year", ["total_change_pct", "entry_effect_pct", "exit_effect_pct", "continuing_effect_pct"],
               "Decomposition of cumulative change in average UPC size (%)", "%")
    st.subheader("Product lifecycle")
    st.dataframe(LIFECYCLE, hide_index=True, width="stretch")
    st.success("Classic downsizing (identical product, smaller pack) is only ~0.84% of UPCs. Almost the whole 14.6% "
               "decline comes from the *entry of smaller new products*.")

elif SECTION == "Hedonic index":
    st.title("Hedonic price index")
    live_lines(INDICES, "year", ["size_corrected_hedonic", "size_omitted_hedonic", "unit_price_hedonic",
                                 "matched_chained", "fixed_basket_chained", "official_cpi"],
               "Scanner-based indices vs official CPI (2012 = 100)", "index")
    cum = INDICES.iloc[-1] - 100
    c = st.columns(3)
    c[0].metric("Size-corrected, cumulative", f"{cum.size_corrected_hedonic:+.1f}%")
    c[1].metric("Size-omitted, cumulative", f"{cum.size_omitted_hedonic:+.1f}%")
    c[2].metric("Understatement", f"{cum.size_corrected_hedonic - cum.size_omitted_hedonic:.1f} pp")
    st.subheader("Interactive: hedonic vs unit-price size adjustment (Fig. 2 mechanism)")
    a, b = st.columns([1, 2])
    with a:
        ds = st.slider("Change in package size (%)", -30, 0, -10)
        beta = st.slider("Hedonic price-size coefficient β", 0.1, 1.0, 0.4, 0.05)
        p_hat = 1 + beta * ds / 100
        h, u = (1 / p_hat - 1) * 100, (1 / (1 + ds / 100) - 1) * 100
        st.metric("Hedonic size-adjusted inflation", f"{h:.2f}%")
        st.metric("Unit-price (β = 1) inflation", f"{u:.2f}%", delta=f"{u / h:.2f}× hedonic" if h else None, delta_color="off")
        st.caption("Illustrative example from [1]: price held at 1, size 200 g → 200·(1+Δ). Not an empirical estimate.")
    with b:
        s = np.linspace(0.6, 1.1, 50)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=s * 200, y=1 + beta * (s - 1), name=f"hedonic (β={beta})", line=dict(color=PALETTE[0], width=3)))
        fig.add_trace(go.Scatter(x=s * 200, y=s, name="unit price (β=1)", line=dict(color=PALETTE[1], width=3)))
        fig.add_trace(go.Scatter(x=[200, 200 * (1 + ds / 100)], y=[1, p_hat], mode="markers+lines", name="counterfactual",
                                 line=dict(color="black", dash="dot")))
        fig.update_layout(height=380, template="plotly_white", xaxis_title="size (g)", yaxis_title="package price",
                          margin=dict(t=20), legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, width="stretch")

elif SECTION == "Category analysis":
    st.title("Category analysis")
    st.caption("Size-corrected index exceeds size-omitted index in every one of the 20 largest categories; magnitude varies.")
    top_n = st.slider("Categories shown (by expenditure share)", 5, 20, 20)
    d = CATEGORY_GAP.sort_values("expenditure_share_pct", ascending=False).head(top_n).sort_values("size_bias_gap_pp")
    animated_category_bars(d)
    fig = go.Figure(go.Scatter(x=d.expenditure_share_pct, y=d.size_bias_gap_pp, mode="markers+text", text=d.category,
                               textposition="top center", marker=dict(size=11, color=PALETTE[3])))
    fig.update_layout(height=420, template="plotly_white", xaxis_title="expenditure share (%)", yaxis_title="bias gap (pp)",
                      title="Flexible-packaging categories (candy, snacks, carbonated drinks) show the widest gaps; milk, eggs, bread the tightest")
    st.plotly_chart(fig, width="stretch")

elif SECTION == "Market drivers":
    st.title("Why do packages shrink?")
    name = st.selectbox("Driver", list(SEGMENTS))
    df = SEGMENTS[name]
    live_lines(df, "year", list(df.columns[1:]), name, "cumulative % size change vs 2012")
    last = df.iloc[-1]
    cols = st.columns(len(df.columns) - 1)
    for c, k in zip(cols, df.columns[1:]):
        c.metric(f"{k} (2019)", f"{last[k]:+.2f}%")
    notes = {
        "Unit-pricing law (Fig. 9)": "Shrinkage is milder where unit prices are mandatory: salient price-per-unit lowers search costs.",
        "Household income (Fig. 10)": "Divergence after 2016: the >$70k group shrinks ~23% more than the <$25k group (8.79 vs 7.16).",
        "Outlet type (Fig. 11)": "Club/warehouse stores grow pack sizes; grocery and convenience shrink the most.",
        "Package bulkiness (Fig. 12)": "Shrinkage is concentrated in non-bulky packs; bulky packs are stable or grow.",
        "Sugary vs other (Fig. 13)": "Sugary categories shrink >3× faster (17.47% vs 5.78%), accelerating after 2015.",
    }
    st.info(notes[name] + " These are descriptive patterns, not causal estimates.")

elif SECTION == "Live model (boosting)":
    st.title("Live gradient-boosting model")
    st.caption("A gradient-boosting regressor is trained on the reconstructed UPC sample to predict ln(package price) from size, "
               "brand, nutrition, claims, category and year. Scrub the iteration control to update the charts through training; "
               "they also refresh when model settings change.")
    st.subheader("Find and verify model settings")
    st.caption("Price is a continuous target, so this model has no classification accuracy. The recommendation uses the lowest "
               "RMSE on a held-out validation split; R² is shown alongside it.")
    if st.button("✨ Find recommended settings", type="primary"):
        with st.spinner("Comparing eight settings on the validation split..."):
            benchmark = benchmark_settings()
        st.session_state["model_benchmark"] = benchmark
        recommended = benchmark.iloc[0]
        st.session_state["model_trees"] = int(recommended["Trees"])
        st.session_state["model_lr"] = float(recommended["Learning rate"])
        st.session_state["model_depth"] = int(recommended["Max depth"])
    benchmark = st.session_state.get("model_benchmark")
    if benchmark is not None:
        recommended = benchmark.iloc[0]
        st.success(f"Recommended: {int(recommended['Trees'])} trees, learning rate "
                   f"{recommended['Learning rate']:.2f}, depth {int(recommended['Max depth'])} "
                   f"(validation RMSE {recommended['Validation RMSE']:.3f}, R² {recommended['Validation R²']:.3f}). "
                   "These are model settings, not hand-set feature weights.")
        with st.expander("Validation comparison"):
            st.dataframe(benchmark.round(4), hide_index=True, width="stretch")
    c = st.columns(3)
    n_est = c[0].slider("Trees", 50, 300, 150, 10, key="model_trees")
    lr = c[1].select_slider("Learning rate", [0.03, 0.05, 0.1, 0.2], value=0.1, key="model_lr")
    depth = c[2].slider("Max depth", 2, 6, 3, key="model_depth")
    res = train_staged(n_est, lr, depth)
    iteration = st.slider(
        "Plot through iteration",
        min_value=1,
        max_value=n_est,
        value=n_est,
        key=f"model_iteration_{n_est}",
        help="Scrub through the fitted stages to update the charts and metrics.",
    )
    ph = {"kpi": st.empty()}
    r1, r2 = st.columns(2); r3, r4 = st.columns(2)
    ph.update(f1=r1.empty(), f2=r2.empty(), f3=r3.empty(), f4=r4.empty())
    render_live(res, iteration, ph, n_est)
    if benchmark is not None:
        current_rmse = res["te_rmse"][-1]
        current_r2 = res["te_r2"][-1]
        best_rmse = float(benchmark.iloc[0]["Validation RMSE"])
        left, right = st.columns(2)
        left.metric("Current settings · validation RMSE", f"{current_rmse:.3f}",
                    delta=f"{best_rmse - current_rmse:+.3f} vs recommendation (lower is better)")
        right.metric("Current settings · validation R²", f"{current_r2:.3f}")
        st.caption("Change Trees, Learning rate, or Max depth above to compare a custom run against the recommendation. "
                   "The validation split is used for model selection, so the scores are comparisons—not a final unbiased benchmark.")
    with st.expander("Feature importance (final model)"):
        imp = pd.Series(res["imp"]).sort_values()
        st.plotly_chart(go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=PALETTE[0]))
                        .update_layout(height=340, template="plotly_white", margin=dict(t=10)), width="stretch")
    st.caption("Model-implied index: a fixed basket of 300 UPCs is re-priced in every year by the model (hedonic imputation); "
               "dropping size from the feature set reproduces the downward bias. Dotted lines show the published indices from [1].")

else:
    st.title("Provenance & references")
    st.markdown(f"""
**Data provenance**
- Aggregate tables (size decomposition, indices, lifecycle table, segment series, category gaps) are **digitised from [1]**;
  chart readings are approximate.
- The UPC-level sample is **synthetic**: {len(make_upc_sample()):,} rows generated so that mean size follows Fig. 3, price drift follows the
  size-corrected index in Fig. 5, and the price-size elasticity is β = {TRUE_BETA}.
- The boosting model is trained on this reconstructed sample. The original Circana microdata are licensed and were not available.

**References**
1. C. Rojas, E. C. Jaenicke, and E. T. Page, "How package size changes affect food inflation: Evidence from scanner data," SSRN, Jun. 24, 2025, doi: 10.2139/ssrn.4804636.
2. U.S. Bureau of Labor Statistics, "Consumer Price Index Data," https://www.bls.gov/cpi/data.htm.
3. T. Erickson and A. Pakes, "An experimental component index for the CPI," *American Economic Review*, 101(5), 1707–1738, 2011.
4. Circana (formerly IRI), UPC attributes and household/retail panels, 2012–2019, as documented in [1].
""")
