"""What Drives CGPA at Veritas University? - SEN 381 Group 2 dashboard (Plotly Dash).

Data: 30 real survey responses + 70 AI-generated (synthetic) rows, labelled in the
`data_source` column. Use the "Data source" filter to look at the real rows only.
"""
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output

BASE = os.path.dirname(os.path.abspath(__file__))
BANDS = ["First", "2:1", "2:2", "Third"]
GREEN, DARK, AMBER = "#2e7d32", "#1b5e20", "#ef6c00"
BAND_COLORS = {"First": "#1b5e20", "2:1": "#2e7d32", "2:2": "#ef6c00", "Third": "#c62828"}

df = pd.read_csv(os.path.join(BASE, "cleaned_cgpa_data.csv"))
df = df[df["cgpa_band"].isin(BANDS)].copy()
df["source"] = df["data_source"].apply(lambda s: "Real" if str(s) == "Real" else "Synthetic")
model_results = pd.read_csv(os.path.join(BASE, "model_results.csv"))
honesty = pd.read_csv(os.path.join(BASE, "honesty_check.csv"))

FACTORS = {
    "difficulty": "Perceived course difficulty",
    "regular_study": "Regular study",
    "attendance_score": "Lecture attendance",
    "study_hours_num": "Study hours",
    "stress": "Stress",
    "phone_num": "Phone hours per day",
    "sleep_num": "Sleep hours",
    "work_hours_num": "Work hours",
    "materials": "Learning materials",
    "teaching": "Teaching quality",
    "infra": "Infrastructure",
    "financial": "Financial worries",
    "library_num": "Library use",
    "timetable": "Timetable",
    "lecturer_score": "Lecturer contact",
    "first_choice_num": "Course was first choice",
    "level": "Level",
}

SOURCE_OPTIONS = [
    {"label": "All 100 rows (30 real + 70 synthetic)", "value": "all"},
    {"label": "Real responses only (30)", "value": "Real"},
    {"label": "Synthetic rows only (70)", "value": "Synthetic"},
]
LEVEL_OPTIONS = [{"label": f"{int(l)} level", "value": int(l)} for l in sorted(df["level"].dropna().unique())]
DEPT_OPTIONS = [{"label": d, "value": d} for d in sorted(df["department_clean"].dropna().unique())]


def filter_data(source, levels, depts):
    d = df
    if source in ("Real", "Synthetic"):
        d = d[d["source"] == source]
    if levels:
        d = d[d["level"].isin(levels)]
    if depts:
        d = d[d["department_clean"].isin(depts)]
    return d


def spearman_with_cgpa(d):
    """Spearman correlation = Pearson correlation of the ranks (no scipy needed)."""
    cols = [c for c in FACTORS if c in d.columns]
    ranks = d[cols + ["cgpa_exact"]].rank()
    corr = ranks.corr()["cgpa_exact"].drop("cgpa_exact").dropna()
    return corr.sort_values()


def empty_fig(msg="No students match these filters"):
    fig = go.Figure()
    fig.update_layout(
        annotations=[dict(text=msg, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False, font=dict(size=16))],
        xaxis=dict(visible=False), yaxis=dict(visible=False), height=320, plot_bgcolor="white",
    )
    return fig


def style(fig, title, height=340):
    fig.update_layout(title=title, height=height, plot_bgcolor="white", paper_bgcolor="white",
                      margin=dict(l=50, r=20, t=55, b=45), font=dict(size=13), showlegend=False)
    fig.update_yaxes(gridcolor="#e3ebe4")
    return fig


def card(label, value, sub=""):
    return html.Div(
        [html.Div(value, style={"fontSize": "30px", "fontWeight": "700", "color": GREEN}),
         html.Div(label, style={"fontSize": "14px", "fontWeight": "600"}),
         html.Div(sub, style={"fontSize": "12px", "color": "#555"})],
        style={"background": "#eef5ee", "padding": "14px 18px", "borderRadius": "8px", "flex": "1", "minWidth": "150px", "textAlign": "center"},
    )


def table(frame):
    head = html.Tr([html.Th(c, style={"background": GREEN, "color": "white", "padding": "6px 10px", "textAlign": "left"}) for c in frame.columns])
    rows = [html.Tr([html.Td(str(v), style={"padding": "6px 10px", "borderBottom": "1px solid #ddd"}) for v in r]) for r in frame.itertuples(index=False)]
    return html.Table([html.Thead(head), html.Tbody(rows)], style={"borderCollapse": "collapse", "fontSize": "14px", "width": "100%"})


def panel(children):
    return html.Div(children, style={"background": "white", "border": "1px solid #dfe8e0", "borderRadius": "8px", "padding": "8px", "flex": "1", "minWidth": "320px"})



FIND_STYLE = {"fontSize": "13.5px", "borderLeft": "4px solid " + GREEN, "background": "#f4f9f4",
              "padding": "8px 10px", "margin": "0 8px 8px", "minHeight": "58px"}


def _band_means(d, col):
    return d.groupby("cgpa_band")[col].mean().reindex(BANDS)


def finding_q1(d):
    shares = (d["cgpa_band"].value_counts(normalize=True).reindex(BANDS).fillna(0) * 100)
    top = shares.idxmax()
    return (f"Finding: the {top} band is the largest, with {shares[top]:.0f}% of the {len(d)} student(s). "
            f"First {shares['First']:.0f}%, 2:1 {shares['2:1']:.0f}%, 2:2 {shares['2:2']:.0f}%, Third {shares['Third']:.0f}%.")


def finding_q2_study(d):
    m = _band_means(d, "study_hours_num")
    parts = [f"{b} {v:.1f}" for b, v in m.items() if pd.notna(v)]
    if not parts:
        return ""
    msg = "Finding: average study hours by band: " + ", ".join(parts) + "."
    if pd.notna(m["First"]) and pd.notna(m["2:2"]):
        msg += f" First-band students report {m['First']:.1f} hours against {m['2:2']:.1f} for 2:2."
    return msg


def finding_q2_attend(d):
    m = _band_means(d, "attendance_score")
    parts = [f"{b} {v:.2f}" for b, v in m.items() if pd.notna(v)]
    if not parts:
        return ""
    msg = "Finding: average attendance score (5 = all lectures): " + ", ".join(parts) + "."
    if pd.notna(m["First"]) and pd.notna(m["2:2"]):
        msg += f" Attendance falls from {m['First']:.2f} (First) to {m['2:2']:.2f} (2:2)."
    return msg


def finding_q3_level(d):
    lv = d.groupby("level")["cgpa_exact"].agg(["mean", "count"]).dropna()
    if lv.empty:
        return ""
    best = lv["mean"].idxmax()
    return f"Finding: {int(best)} level has the highest average CGPA ({lv.loc[best, 'mean']:.2f}, n = {int(lv.loc[best, 'count'])}). Small groups, so read with care."


def finding_q3_dept(d):
    dp = d.groupby("department_clean")["cgpa_exact"].agg(["mean", "count"])
    dp = dp[dp["count"] >= 5]
    if dp.empty:
        return "Finding: no department has 5 or more students under these filters, so no comparison is made."
    best = dp["mean"].idxmax()
    return (f"Finding: among departments with 5+ students, {best} has the highest average CGPA "
            f"({dp.loc[best, 'mean']:.2f}, n = {int(dp.loc[best, 'count'])}). Treat department gaps with care.")


def finding_q4(corr):
    if corr.empty:
        return ""
    k = corr.abs().idxmax()
    return (f"Finding: the strongest link with CGPA is {FACTORS[k].lower()} (Spearman {corr[k]:+.2f}). "
            "This is association, not cause: students with low CGPAs may simply rate courses as harder.")


app = Dash(__name__, title="What Drives CGPA at Veritas University?")
server = app.server  # used by gunicorn on Render: gunicorn app:server

model_fig = go.Figure()
model_fig.add_bar(x=model_results["Model"], y=model_results["Accuracy (test)"], name="Test accuracy", marker_color=GREEN)
model_fig.add_bar(x=model_results["Model"], y=model_results["Accuracy (cross-validated)"], name="Cross-validated", marker_color="#1565c0")
model_fig.update_layout(barmode="group", title="Model accuracy (100 rows)", height=360, plot_bgcolor="white",
                        yaxis=dict(range=[0, 1], gridcolor="#e3ebe4"), margin=dict(l=50, r=20, t=55, b=45), legend=dict(orientation="h", y=-0.2))

app.layout = html.Div(
    [
        html.H1("What Drives CGPA at Veritas University?", style={"color": DARK, "marginBottom": "2px"}),
        html.Div("SEN 381 Data Science Project, Group 2", style={"color": "#555", "marginBottom": "10px"}),
        html.Div(
            [html.B("Data note: "), "30 rows are real survey responses and 70 are AI-generated (synthetic) rows made to reach 100. "
             "Synthetic rows copy patterns of the real ones and add no new evidence. Use the Data source filter to see the real rows only. "
             "All results show association, not cause."],
            style={"background": "#fff3e0", "border": "1px solid " + AMBER, "padding": "10px 14px", "borderRadius": "6px", "marginBottom": "14px"},
        ),
        html.Div(
            [
                html.Div([html.Label("Data source", style={"fontWeight": "600"}),
                          dcc.RadioItems(id="source", options=SOURCE_OPTIONS, value="all", labelStyle={"display": "block"})], style={"flex": "1.4", "minWidth": "260px"}),
                html.Div([html.Label("Level", style={"fontWeight": "600"}),
                          dcc.Dropdown(id="levels", options=LEVEL_OPTIONS, value=[], multi=True, placeholder="All levels")], style={"flex": "1", "minWidth": "200px"}),
                html.Div([html.Label("Department", style={"fontWeight": "600"}),
                          dcc.Dropdown(id="depts", options=DEPT_OPTIONS, value=[], multi=True, placeholder="All departments")], style={"flex": "1.4", "minWidth": "240px"}),
            ],
            style={"display": "flex", "gap": "18px", "flexWrap": "wrap", "background": "#eef5ee", "padding": "12px 16px", "borderRadius": "8px", "marginBottom": "14px"},
        ),
        html.Div(id="kpis", style={"display": "flex", "gap": "12px", "flexWrap": "wrap", "marginBottom": "14px"}),
        html.Div([panel([dcc.Graph(id="fig-band"), html.Div(id="txt-q1", style=FIND_STYLE)]), panel([dcc.Graph(id="fig-study"), html.Div(id="txt-q2a", style=FIND_STYLE)]), panel([dcc.Graph(id="fig-attend"), html.Div(id="txt-q2b", style=FIND_STYLE)])],
                 style={"display": "flex", "gap": "12px", "flexWrap": "wrap", "marginBottom": "12px"}),
        html.Div([panel([dcc.Graph(id="fig-level"), html.Div(id="txt-q3a", style=FIND_STYLE)]), panel([dcc.Graph(id="fig-dept"), html.Div(id="txt-q3b", style=FIND_STYLE)])],
                 style={"display": "flex", "gap": "12px", "flexWrap": "wrap", "marginBottom": "12px"}),
        html.Div([panel([dcc.Graph(id="fig-corr"), html.Div(id="txt-q4", style=FIND_STYLE)]),
                  panel([html.Label("Factor to plot against CGPA", style={"fontWeight": "600", "marginLeft": "8px"}),
                         dcc.Dropdown(id="factor", options=[{"label": v, "value": k} for k, v in FACTORS.items()], value="difficulty", clearable=False),
                         dcc.Graph(id="fig-scatter")])],
                 style={"display": "flex", "gap": "12px", "flexWrap": "wrap", "marginBottom": "12px"}),
        html.H2("Can we predict the CGPA band?", style={"color": DARK}),
        html.Div("Classes: First, 2:1, 2:2 or below (Third merged). Exact CGPA was not used as a feature. "
                 "Models were trained on the 100-row dataset with a 70/30 split; the cross-validated column is the steadier figure.",
                 style={"marginBottom": "8px"}),
        html.Div([panel([dcc.Graph(figure=model_fig), html.Div("Finding: the random forest predicts the CGPA band best, with 87% test accuracy and 83% cross-validated accuracy, against a 50% baseline. Study hours is its most important feature.", style=FIND_STYLE)]),
                  panel([html.H4("Results table", style={"marginLeft": "8px"}), table(model_results),
                         html.H4("Does the synthetic data change the answer?", style={"marginLeft": "8px", "marginTop": "18px"}),
                         table(honesty),
                         html.Div("The last column is not independent validation: the synthetic rows were built from those same real rows.",
                                  style={"fontSize": "12px", "color": "#555", "margin": "6px 8px"})])],
                 style={"display": "flex", "gap": "12px", "flexWrap": "wrap", "marginBottom": "12px"}),
        html.Div("Limitations: only 30 real responses (mostly Computer Science and Software Engineering), self-reported answers, small test set. "
                 "Findings cannot be generalised to all of Veritas University.", style={"fontSize": "13px", "color": "#555", "margin": "14px 0 30px"}),
    ],
    style={"fontFamily": "Calibri, Arial, sans-serif", "maxWidth": "1250px", "margin": "0 auto", "padding": "18px"},
)


@app.callback(
    Output("kpis", "children"),
    Output("fig-band", "figure"),
    Output("fig-study", "figure"),
    Output("fig-attend", "figure"),
    Output("fig-level", "figure"),
    Output("fig-dept", "figure"),
    Output("fig-corr", "figure"),
    Output("fig-scatter", "figure"),
    Output("txt-q1", "children"),
    Output("txt-q2a", "children"),
    Output("txt-q2b", "children"),
    Output("txt-q3a", "children"),
    Output("txt-q3b", "children"),
    Output("txt-q4", "children"),
    Input("source", "value"),
    Input("levels", "value"),
    Input("depts", "value"),
    Input("factor", "value"),
)
def update(source, levels, depts, factor):
    d = filter_data(source, levels or [], depts or [])
    if d.empty:
        e = empty_fig()
        return [card("Students", "0")], e, e, e, e, e, e, e, "", "", "", "", "", ""

    n = len(d)
    top_band = d["cgpa_band"].value_counts().idxmax()
    kpis = [
        card("Students", str(n), f"{(d['source'] == 'Real').sum()} real, {(d['source'] == 'Synthetic').sum()} synthetic"),
        card("Average CGPA", f"{d['cgpa_exact'].mean():.2f}", "5.0 scale"),
        card("Average study hours", f"{d['study_hours_num'].mean():.1f}", "as reported"),
        card("Average attendance", f"{d['attendance_score'].mean():.2f}", "5 = all lectures"),
        card("Largest band", str(top_band), f"{(d['cgpa_band'] == top_band).mean() * 100:.0f}% of students"),
    ]

    counts = d["cgpa_band"].value_counts().reindex(BANDS).fillna(0).reset_index()
    counts.columns = ["band", "students"]
    fig_band = px.bar(counts, x="band", y="students", color="band", color_discrete_map=BAND_COLORS, text="students")
    fig_band.update_layout(xaxis_title="CGPA band", yaxis_title="Students")
    style(fig_band, "Q1: Students per CGPA band")

    study = d.groupby("cgpa_band")["study_hours_num"].mean().reindex(BANDS).reset_index()
    fig_study = px.bar(study, x="cgpa_band", y="study_hours_num", color="cgpa_band", color_discrete_map=BAND_COLORS)
    fig_study.update_traces(texttemplate="%{y:.1f}", textposition="outside")
    fig_study.update_layout(xaxis_title="CGPA band", yaxis_title="Hours")
    style(fig_study, "Q2: Average study hours")

    att = d.groupby("cgpa_band")["attendance_score"].mean().reindex(BANDS).reset_index()
    fig_attend = px.bar(att, x="cgpa_band", y="attendance_score", color="cgpa_band", color_discrete_map=BAND_COLORS)
    fig_attend.update_traces(texttemplate="%{y:.2f}", textposition="outside")
    fig_attend.update_layout(xaxis_title="CGPA band", yaxis_title="Score (5 = all)")
    style(fig_attend, "Q2: Average attendance score")

    lv = d.groupby("level")["cgpa_exact"].agg(["mean", "count"]).reset_index()
    lv["label"] = lv["level"].astype(int).astype(str) + " (n=" + lv["count"].astype(str) + ")"
    fig_level = px.bar(lv, x="label", y="mean")
    fig_level.update_traces(marker_color="#6a1b9a", texttemplate="%{y:.2f}", textposition="outside")
    fig_level.update_layout(xaxis_title="Level", yaxis_title="Average CGPA", yaxis_range=[0, 5])
    style(fig_level, "Q3: Average CGPA by level")

    dp = d.groupby("department_clean")["cgpa_exact"].agg(["mean", "count"]).reset_index()
    dp = dp[dp["count"] >= 3].sort_values("mean")
    if dp.empty:
        fig_dept = empty_fig("No department has 3 or more students here")
    else:
        dp["label"] = dp["department_clean"] + " (n=" + dp["count"].astype(str) + ")"
        fig_dept = px.bar(dp, x="mean", y="label", orientation="h")
        fig_dept.update_traces(marker_color=AMBER, texttemplate="%{x:.2f}", textposition="outside")
        fig_dept.update_layout(xaxis_title="Average CGPA", yaxis_title="", xaxis_range=[0, 5])
        style(fig_dept, "Q3: Average CGPA by department (3+ students)")

    finding_study_txt = finding_q2_study(d)
    finding_attend_txt = finding_q2_attend(d)
    corr = spearman_with_cgpa(d)
    if corr.empty:
        fig_corr = empty_fig("Not enough data for correlations")
    else:
        cdf = pd.DataFrame({"factor": [FACTORS[k] for k in corr.index], "corr": corr.values})
        fig_corr = px.bar(cdf, x="corr", y="factor", orientation="h")
        fig_corr.update_traces(marker_color=[("#c62828" if v < 0 else GREEN) for v in cdf["corr"]])
        fig_corr.update_layout(xaxis_title="Spearman correlation with CGPA", yaxis_title="", xaxis_range=[-1, 1])
        style(fig_corr, "Q4: How strongly each factor moves with CGPA", height=520)

    sc = d[[factor, "cgpa_exact", "cgpa_band"]].dropna()
    if sc.empty:
        fig_sc = empty_fig("No data for this factor")
    else:
        fig_sc = px.strip(sc, x=factor, y="cgpa_exact", color="cgpa_band", color_discrete_map=BAND_COLORS,
                          category_orders={"cgpa_band": BANDS})
        fig_sc.update_layout(xaxis_title=FACTORS[factor], yaxis_title="CGPA")
        style(fig_sc, f"{FACTORS[factor]} against CGPA", height=420)
        fig_sc.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.25, title=""))

    return (kpis, fig_band, fig_study, fig_attend, fig_level, fig_dept, fig_corr, fig_sc,
            finding_q1(d), finding_study_txt, finding_attend_txt, finding_q3_level(d), finding_q3_dept(d), finding_q4(corr))


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=int(os.environ.get("PORT", 8050)))
