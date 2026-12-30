import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_score, recall_score, roc_auc_score, roc_curve

from churn import (CATEGORIES, FEATURES, INTERNET_ADDONS, campaign, compare, explain, load, prepare, train,
                   what_if)

st.set_page_config(page_title="RetainIQ · Churn Prediction", page_icon="💡", layout="wide")

ROSE, TEAL, AMBER, VIOLET, GRID = "#FB7185", "#2DD4BF", "#FBBF24", "#A78BFA", "rgba(220,215,245,.12)"

st.markdown("""
<style>
[data-testid="stAppViewContainer"] {background:
  radial-gradient(circle at 8% 0%, rgba(251,113,133,.24), transparent 36%),
  radial-gradient(circle at 92% 8%, rgba(167,139,250,.20), transparent 36%),
  #0B0B12;}
[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 1200px; padding-top: 3rem;}
.pill {display: inline-block; padding: .3rem .9rem; border-radius: 99px; font-size: .78rem; color: #FECDD3;
       border: 1px solid rgba(251,113,133,.5); background: rgba(251,113,133,.12);}
.hero h1 {font-size: clamp(2.1rem, 5.5vw, 3.6rem); line-height: 1.12; margin: .9rem 0 .4rem; color: #fff;}
.hero h1 .grad {font-style: normal; background: linear-gradient(90deg, #FB7185, #A78BFA);
                -webkit-background-clip: text; -webkit-text-fill-color: transparent;}
.hero p {color: #B5B3C7; max-width: 640px;}
.cards {display: flex; flex-wrap: wrap; gap: .8rem; margin: .6rem 0 1.2rem;}
.card {flex: 1 1 190px; border: 1px solid rgba(220,215,245,.15); border-radius: 16px; padding: 1rem 1.1rem;
       background: rgba(23,23,36,.9); transition: transform .2s;}
.card:hover {transform: translateY(-4px);}
.card .label {color: #B5B3C7; font-size: .76rem; text-transform: uppercase; letter-spacing: .06em;}
.card .value {font-size: 1.8rem; font-weight: 800; color: var(--c); line-height: 1.25;}
.card .note {color: #B5B3C7; font-size: .83rem;}
.footer {text-align: center; color: #8D8AA3; font-size: .82rem; padding-top: 2.5rem;}
.footer a {color: #FDA4AF;}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def customers():
    return load()


@st.cache_resource(show_spinner="Training the model...")
def trained():
    return train(customers())


@st.cache_data(show_spinner="Comparing models...")
def comparison():
    return compare(trained()["x_train"], trained()["y_train"])


def cards(items):
    st.markdown('<div class="cards">' + "".join(
        f'<div class="card" style="--c:{c}"><div class="label">{html.escape(a)}</div>'
        f'<div class="value">{html.escape(b)}</div><div class="note">{html.escape(n)}</div></div>'
        for a, b, n, c in items) + "</div>", unsafe_allow_html=True)


def style(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#F3F2F8"), legend=dict(orientation="h", y=1.14))
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


df = customers()
run = trained()
model, threshold = run["model"], run["threshold"]
churned = df["Churn"] == "Yes"

st.markdown(f"""
<div class="hero">
  <div class="pill">● {len(df):,} telecom customers · Explainable model</div>
  <h1>Keep the customers <em class="grad">you could lose</em></h1>
  <p>Find who is likely to leave, see why, test what might keep them and estimate whether an offer pays off.</p>
</div>
""", unsafe_allow_html=True)

tab_over, tab_one, tab_risk, tab_money, tab_model = st.tabs(
    ["📊 Overview", "🎯 Predict", "🚨 At-risk list", "💰 Campaign value", "🧪 Model"])

with tab_over:
    cards([("Churn rate", f"{churned.mean():.1%}", f"{churned.sum():,} customers left", ROSE),
           ("Monthly revenue lost", f"${df.loc[churned, 'MonthlyCharges'].sum():,.0f}", "from those customers", AMBER),
           ("Median tenure of leavers", f"{df.loc[churned, 'tenure'].median():.0f} months",
            f"stayers: {df.loc[~churned, 'tenure'].median():.0f} months", VIOLET)])
    groups = [("Contract", "Contract"), ("InternetService", "Internet service"),
              ("PaymentMethod", "Payment method"), ("tenure", "Tenure (months)")]
    for start in (0, 2):
        for column, (field, title) in zip(st.columns(2), groups[start:start + 2]):
            with column:
                st.subheader(f"Churn by {title.lower()}")
                key = df[field]
                if field == "tenure":
                    key = pd.cut(key, [-1, 12, 24, 48, 1000], labels=["0-12", "13-24", "25-48", "49+"])
                rate = churned.groupby(key, observed=True).mean() * 100
                fig = go.Figure(go.Bar(x=rate.index.astype(str), y=rate.values, marker_color=ROSE,
                                       text=[f"{v:.0f}%" for v in rate.values], textposition="auto"))
                fig.update_yaxes(title="Churn rate (%)")
                style(fig, 320)

with tab_one:
    presets = {
        "High risk": dict(tenure=2, Contract="Month-to-month", InternetService="Fiber optic",
                          PaymentMethod="Electronic check", MonthlyCharges=90.0, TechSupport="No"),
        "Loyal": dict(tenure=60, Contract="Two year", InternetService="DSL",
                      PaymentMethod="Credit card (automatic)", MonthlyCharges=65.0, TechSupport="Yes"),
    }

    def use(name):
        for field, value in presets[name].items():
            st.session_state[field] = value

    for field, value in presets["High risk"].items():
        st.session_state.setdefault(field, value)
    a, b, _ = st.columns([1, 1, 4])
    a.button("🔥 High-risk example", on_click=use, args=("High risk",), width="stretch")
    b.button("💚 Loyal example", on_click=use, args=("Loyal",), width="stretch")

    options = {c: sorted(df[c].unique()) for c in CATEGORIES}
    record = {}
    one, two, three = st.columns(3)
    with one:
        st.markdown("**Account**")
        record["tenure"] = st.slider("Tenure (months)", 0, 72, key="tenure")
        for field, label in [("Contract", "Contract"), ("PaymentMethod", "Payment method")]:
            record[field] = st.selectbox(label, options[field], key=field)
        record["PaperlessBilling"] = st.selectbox("Paperless billing", ["Yes", "No"])
        monthly = st.number_input("Monthly charges ($)", 0.0, 500.0, step=5.0, key="MonthlyCharges",
                                  help="Used to value the customer, not to predict churn.")
    with two:
        st.markdown("**Services**")
        phone = st.selectbox("Phone service", ["Yes", "No"])
        record["PhoneService"] = phone
        record["MultipleLines"] = (st.selectbox("Multiple lines", ["No", "Yes"]) if phone == "Yes"
                                   else "No phone service")
        net = st.selectbox("Internet service", options["InternetService"], key="InternetService")
        record["InternetService"] = net
        labels = ["Online security", "Online backup", "Device protection", "Tech support", "Streaming TV",
                  "Streaming movies"]
        for field, label in zip(INTERNET_ADDONS, labels):
            if net == "No":
                record[field] = "No internet service"
            else:
                record[field] = "Yes" if st.toggle(label, value=st.session_state.get(field) == "Yes") else "No"
    with three:
        st.markdown("**Customer**")
        record["gender"] = st.selectbox("Gender", ["Female", "Male"])
        record["SeniorCitizen"] = st.selectbox("Senior citizen", ["No", "Yes"])
        record["Partner"] = st.selectbox("Has partner", ["No", "Yes"])
        record["Dependents"] = st.selectbox("Has dependents", ["No", "Yes"])

    row = pd.DataFrame([record])[FEATURES]
    risk = float(model.predict_proba(row)[0, 1])
    colour = ROSE if risk >= threshold else AMBER if risk >= threshold / 2 else TEAL
    level = "High risk" if risk >= threshold else "Watch" if risk >= threshold / 2 else "Low risk"
    st.divider()
    left, right = st.columns([2, 3])
    with left:
        fig = go.Figure(go.Indicator(mode="gauge+number", value=risk * 100, number={"suffix": "%"},
                                     title={"text": f"Churn risk · {level}"},
                                     gauge={"axis": {"range": [0, 100]}, "bar": {"color": colour},
                                            "threshold": {"line": {"color": "#fff", "width": 3},
                                                          "value": threshold * 100}}))
        fig.update_layout(height=300, margin=dict(l=30, r=30, t=60, b=10), paper_bgcolor="rgba(0,0,0,0)",
                          font=dict(color="#F3F2F8"))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.metric("Expected monthly revenue at risk", f"${risk * monthly:,.2f}")
    with right:
        st.subheader("Why this score?")
        effect = explain(model, run["x_train"], row).head(8).iloc[::-1]
        fig = go.Figure(go.Bar(x=effect.values, y=effect.index, orientation="h",
                               marker_color=[ROSE if v > 0 else TEAL for v in effect.values]))
        fig.update_xaxes(title="← lowers risk · raises risk →  (compared with the average customer)")
        style(fig, 340)

    st.subheader("What might keep this customer?")
    ideas = what_if(model, row)
    if ideas.empty:
        st.info("None of the tested changes lowers this customer's risk.")
    else:
        cards([(r["Action"], f"{r['New risk']:.0%}", f"risk falls by {-r['Change'] * 100:.0f} points", TEAL)
               for _, r in ideas.head(4).iterrows()])
    st.caption("These show patterns the model learned. They do not prove that a change will keep a customer.")

with tab_risk:
    upload = st.file_uploader("Score your own customers (CSV in the Telco format)", type="csv")
    table = None
    if upload:
        try:
            table = prepare(pd.read_csv(upload))
            table["Churn risk"] = model.predict_proba(table[FEATURES])[:, 1]
        except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
            st.error(f"Could not use this file. {error}")
    else:
        table = df.assign(**{"Churn risk": run["unseen"]})[~churned]
        st.caption("Current customers in the dataset. Each score comes from a model that did not train on them.")
    if table is not None:
        table["Monthly value at risk"] = table["Churn risk"] * table["MonthlyCharges"]
        minimum = st.slider("Show customers with risk of at least", 0.0, 0.9, round(threshold, 2), 0.01)
        show = table[table["Churn risk"] >= minimum].sort_values("Monthly value at risk", ascending=False)
        first = ["customerID"] if "customerID" in show else []
        show = show[first + ["Churn risk", "Monthly value at risk", "Contract", "tenure", "MonthlyCharges",
                             "InternetService", "PaymentMethod"]]
        cards([("Customers flagged", f"{len(show):,}", f"of {len(table):,}", ROSE),
               ("Expected monthly revenue at risk", f"${show['Monthly value at risk'].sum():,.0f}",
                "risk × monthly charges", AMBER)])
        st.dataframe(show, width="stretch", hide_index=True,
                     column_config={"Churn risk": st.column_config.ProgressColumn(format="percent", max_value=1),
                                    "Monthly value at risk": st.column_config.NumberColumn(format="$%.2f")})
        st.download_button("⬇️ Download list", show.to_csv(index=False), "at_risk.csv", "text/csv")

with tab_money:
    st.write("Should you send a retention offer, and to how many customers? Set your assumptions.")
    a, b, c = st.columns(3)
    cost = a.slider("Cost per offer ($)", 5, 300, 50, 5)
    success = b.slider("Share of leavers the offer keeps (%)", 5, 80, 30, 5) / 100
    months = c.slider("Extra months gained if kept", 3, 36, 12, 1)
    monthly_test = df.loc[run["x_test"].index, "MonthlyCharges"]
    order, value = campaign(run["p_test"], run["y_test"], monthly_test, cost, success, months)
    expected = run["p_test"] * success * monthly_test.to_numpy() * months - cost
    contact = int((expected > 0).sum())
    cards([("Contact", f"{contact:,}", f"of {len(order):,} test customers with positive expected value", VIOLET),
           ("Net value, targeted", f"${value[contact]:,.0f}", "measured on customers who really left", TEAL),
           ("Net value, contact everyone", f"${value[-1]:,.0f}", "same assumptions", ROSE)])
    fig = go.Figure(go.Scatter(x=np.arange(len(value)), y=value, line=dict(color=TEAL, width=3), fill="tozeroy"))
    fig.add_vline(x=contact, line_dash="dot", line_color="#fff", annotation_text="model's cut-off")
    fig.update_xaxes(title="Customers contacted, highest expected value first")
    fig.update_yaxes(title="Net value ($)")
    style(fig, 420)
    st.caption("A simulation on held-out data. Offer cost, success rate and months gained are your assumptions, "
               "not measured results.")

with tab_model:
    y_test, p_test = run["y_test"], run["p_test"]
    cut = st.slider("Decision threshold", 0.05, 0.90, round(threshold, 2), 0.01)
    flagged = (p_test >= cut).astype(int)
    cards([("ROC-AUC", f"{roc_auc_score(y_test, p_test):.3f}", "held-out test set", VIOLET),
           ("Recall", f"{recall_score(y_test, flagged):.0%}", "of leavers found", TEAL),
           ("Precision", f"{precision_score(y_test, flagged, zero_division=0):.0%}", "of alerts correct", AMBER)])
    st.caption(f"The default threshold ({threshold:.2f}) was chosen by F1 score using training data only.")
    left, right = st.columns(2)
    with left:
        st.subheader("Confusion matrix")
        matrix = confusion_matrix(y_test, flagged)
        fig = go.Figure(go.Heatmap(z=matrix, x=["Predicted stay", "Predicted leave"], y=["Stayed", "Left"],
                                   text=matrix, texttemplate="%{text}", colorscale="Sunsetdark", showscale=False))
        fig.update_yaxes(autorange="reversed")
        style(fig)
    with right:
        st.subheader("ROC curve")
        fpr, tpr, _ = roc_curve(y_test, p_test)
        fig = go.Figure(go.Scatter(x=fpr, y=tpr, line=dict(color=ROSE, width=3), name="Model"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dot", color="#888"), name="Random"))
        fig.update_xaxes(title="False positive rate")
        fig.update_yaxes(title="True positive rate")
        style(fig)
    st.subheader("Model comparison")
    st.dataframe(comparison().round(3), width="stretch", hide_index=True)
    st.caption("The three are very close, so Logistic Regression is used because each score can be explained.")

st.markdown('<div class="footer">Built by <b>Ojas Savkar</b> · '
            '<a href="https://github.com/Ojas4git/customer-churn-project">Source on GitHub</a><br>'
            'Data: IBM Telco Customer Churn sample dataset.</div>', unsafe_allow_html=True)
