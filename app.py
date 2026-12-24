"""Streamlit app. Run: streamlit run app.py"""
import json

import altair as alt
import pandas as pd
import streamlit as st

from churn.model import (METRICS_PATH, TEST_PREDICTIONS_PATH, break_even,
                         campaign_result, explain, predict)

RAISES, LOWERS = "#c2410c", "#1d6fa5"
LABELS = {
    "tenure": "Months as customer", "MonthlyCharges": "Monthly charges",
    "InternetService": "Internet service", "PaymentMethod": "Payment method",
    "SeniorCitizen": "Senior citizen", "PhoneService": "Phone service",
    "MultipleLines": "Multiple lines", "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup", "DeviceProtection": "Device protection",
    "TechSupport": "Tech support", "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies", "PaperlessBilling": "Paperless billing",
    "gender": "Gender",
}
ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
          "StreamingTV", "StreamingMovies"]

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="wide")
metrics = json.loads(METRICS_PATH.read_text())
test = pd.read_csv(TEST_PREDICTIONS_PATH)
yes_no = lambda value: "Yes" if value else "No"

st.title("Customer Churn Predictor")
st.write("Estimate how likely a telecom customer is to leave, see why, "
         "and check whether a retention offer is worth sending.")
tab_customer, tab_campaign, tab_model = st.tabs(
    ["Single customer", "Retention campaign", "Model results"])

with tab_customer:
    form, result = st.columns([1, 1.2], gap="large")
    with form:
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        tenure = st.slider("Months as customer", 0, 72, 3)
        monthly = st.slider("Monthly charges ($)", 18, 120, 85)
        internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        payment = st.selectbox("Payment method", [
            "Electronic check", "Mailed check", "Bank transfer (automatic)",
            "Credit card (automatic)"])
        addons = st.multiselect("Internet add-ons", ADDONS, format_func=LABELS.get,
                                disabled=internet == "No")
        with st.expander("More details"):
            phone = st.checkbox("Phone service", True)
            lines = st.checkbox("Multiple lines", disabled=not phone)
            paperless = st.checkbox("Paperless billing", True)
            senior = st.checkbox("Senior citizen")
            partner = st.checkbox("Has a partner")
            dependents = st.checkbox("Has dependents")
            gender = st.radio("Gender", ["Female", "Male"], horizontal=True)

    customer = pd.DataFrame([{
        "tenure": tenure, "MonthlyCharges": monthly, "Contract": contract,
        "InternetService": internet, "PaymentMethod": payment, "gender": gender,
        "SeniorCitizen": yes_no(senior), "Partner": yes_no(partner),
        "Dependents": yes_no(dependents), "PhoneService": yes_no(phone),
        "MultipleLines": yes_no(lines and phone), "PaperlessBilling": yes_no(paperless),
        **{a: yes_no(a in addons and internet != "No") for a in ADDONS},
    }])
    probability = float(predict(customer)[0])

    with result:
        st.metric("Churn probability", f"{probability:.0%}",
                  f"{(probability - metrics['churn_rate']) * 100:+.0f} points vs. average customer",
                  delta_color="inverse")
        st.progress(probability)
        st.subheader("What drives this prediction")
        factors = explain(customer).head(7).rename("impact").rename_axis("feature").reset_index()
        factors["label"] = [
            f"{LABELS.get(f, f)}: {customer[f].iloc[0]}" for f in factors["feature"]]
        factors["effect"] = factors["impact"].gt(0).map(
            {True: "Raises risk", False: "Lowers risk"})
        st.altair_chart(alt.Chart(factors).mark_bar().encode(
            x=alt.X("impact", title="SHAP value (log-odds)"),
            y=alt.Y("label", sort=None, title=None, axis=alt.Axis(labelLimit=280, labelOverlap=False)),
            color=alt.Color("effect", title=None, legend=alt.Legend(orient="top"),
                            scale=alt.Scale(domain=["Raises risk", "Lowers risk"],
                                            range=[RAISES, LOWERS])),
            tooltip=["label", alt.Tooltip("impact", format="+.2f")],
        ).properties(height=300), width="stretch")
        st.caption("Compared with the average customer. These are patterns in the data, "
                   "not proof of cause.")

with tab_campaign:
    st.write("Who should get a retention offer? Change the assumptions to see the result on "
             f"the {metrics['test']:,} test customers the model never saw in training.")
    defaults = metrics["assumptions"]
    a, b, c = st.columns(3)
    cost = a.slider("Cost of one offer ($)", 5, 150, defaults["offer_cost"], 5)
    save = b.slider("Leavers who stay after an offer (%)", 5, 80,
                    int(defaults["save_rate"] * 100), 5) / 100
    value = c.slider("Value of a kept customer ($)", 100, 2000, defaults["customer_value"], 50)

    threshold = break_even(cost, save, value)
    model = campaign_result(test.churn, test.probability, cost, save, value, threshold)
    everyone = campaign_result(test.churn, test.probability, cost, save, value, 0)
    money = lambda v: f"-${abs(v):,.0f}" if v < 0 else f"${v:,.0f}"

    a, b, c = st.columns(3)
    a.metric("Send the offer above", f"{threshold:.0%} risk")
    b.metric("Customers contacted", f"{model['contacted']:,} of {len(test):,}")
    c.metric("Leavers reached", f"{model['churners_reached'] / test.churn.sum():.0%}")
    a, b, _ = st.columns(3)
    a.metric("Net benefit with model", money(model["net_benefit"]))
    b.metric("Net benefit if everyone is contacted", money(everyone["net_benefit"]))
    st.caption("Example assumptions, not real company figures. An offer pays off when "
               "risk × save rate × customer value is higher than its cost.")

with tab_model:
    default, business = metrics["default_threshold"], metrics["business_threshold"]
    a, b, c = st.columns(3)
    a.metric("ROC-AUC (test)", f"{metrics['roc_auc']:.2f}")
    b.metric("Accuracy (test)", f"{default['accuracy']:.1%}")
    c.metric("Accuracy of always guessing 'stays'", f"{metrics['baseline_accuracy']:.1%}")
    st.write("Accuracy alone says little here, because most customers stay. "
             "Lowering the cut-off finds many more leavers, with more false alarms:")
    st.dataframe(pd.DataFrame([
        {"Cut-off": f"{m['threshold']:.0%}", "Leavers found (recall)": f"{m['recall']:.0%}",
         "Alarms that are right (precision)": f"{m['precision']:.0%}",
         "Accuracy": f"{m['accuracy']:.1%}"} for m in (default, business)]),
        hide_index=True, width="stretch")
    st.subheader("Model comparison")
    st.dataframe(pd.DataFrame([
        {"Model": n, "ROC-AUC (5-fold CV)": f"{m['cv_auc']:.3f} ± {m['cv_auc_std']:.3f}"}
        for n, m in metrics["comparison"].items()]), hide_index=True, width="stretch")
    st.write(f"The three models are practically tied, so the app uses **{metrics['model']}**, "
             "the simplest one to explain.")

st.divider()
st.caption("Built by Dhruv Galani · Data: Telco Customer Churn (Kaggle), a fictional sample dataset")
