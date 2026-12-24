"""Streamlit app. Run: streamlit run app.py"""
import json

import altair as alt
import pandas as pd
import streamlit as st

from churn.model import (METRICS_PATH, TEST_PREDICTIONS_PATH, break_even,
                         campaign_result, explain, predict)

RAISES, LOWERS = "#c2410c", "#1d6fa5"
LABELS_EN = {
    "tenure": "Months as customer", "MonthlyCharges": "Monthly charges",
    "InternetService": "Internet service", "PaymentMethod": "Payment method",
    "SeniorCitizen": "Senior citizen", "PhoneService": "Phone service",
    "MultipleLines": "Multiple lines", "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup", "DeviceProtection": "Device protection",
    "TechSupport": "Tech support", "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies", "PaperlessBilling": "Paperless billing",
    "gender": "Gender", "Contract": "Contract", "Partner": "Partner",
    "Dependents": "Dependents",
}
LABELS_DE = {
    "tenure": "Monate als Kunde", "MonthlyCharges": "Monatliche Kosten",
    "InternetService": "Internet", "PaymentMethod": "Zahlungsart", "SeniorCitizen": "Senior",
    "PhoneService": "Telefon", "MultipleLines": "Mehrere Anschlüsse",
    "OnlineSecurity": "Online-Sicherheit", "OnlineBackup": "Online-Backup",
    "DeviceProtection": "Geräteschutz", "TechSupport": "Technischer Support",
    "StreamingTV": "TV-Streaming", "StreamingMovies": "Film-Streaming",
    "PaperlessBilling": "Online-Rechnung", "gender": "Geschlecht", "Contract": "Vertrag",
    "Partner": "Partner", "Dependents": "Angehörige",
}
# German names for the category values. The model itself always gets the English ones.
VALUES_DE = {
    "Month-to-month": "Monatlich kündbar", "One year": "1 Jahr", "Two year": "2 Jahre",
    "Fiber optic": "Glasfaser", "Electronic check": "Elektronischer Scheck",
    "Mailed check": "Scheck per Post", "Bank transfer (automatic)": "Überweisung (automatisch)",
    "Credit card (automatic)": "Kreditkarte (automatisch)", "Female": "Weiblich",
    "Male": "Männlich", "Yes": "Ja", "No": "Nein",
    "Baseline (always 'stays')": "Vergleich (immer „bleibt“)",
    "Logistic Regression": "Logistische Regression",
}
ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
          "StreamingTV", "StreamingMovies"]

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="wide")
# The language comes from the buttons at the top, or from the link: ?lang=de
if "lang" not in st.session_state:
    st.session_state["lang"] = "de" if st.query_params.get("lang") == "de" else "en"
lang = st.radio("Language / Sprache", ["en", "de"], key="lang", horizontal=True,
                format_func={"en": "English", "de": "Deutsch"}.get, label_visibility="collapsed")
st.query_params["lang"] = lang


def t(english: str, german: str) -> str:
    return german if lang == "de" else english


def num(value: float, spec: str = ",.0f") -> str:
    """Format a number, with German separators if needed (1,234.5 -> 1.234,5)."""
    text = f"{value:{spec}}"
    if lang == "de":
        text = text.translate(str.maketrans(",.", ".,")).replace("%", " %")
    return text


def value_name(value) -> str:
    return VALUES_DE.get(value, str(value)) if lang == "de" else str(value)


LABELS = LABELS_DE if lang == "de" else LABELS_EN
metrics = json.loads(METRICS_PATH.read_text())
test = pd.read_csv(TEST_PREDICTIONS_PATH)
yes_no = lambda value: "Yes" if value else "No"

st.title(t("Customer Churn Predictor", "Vorhersage von Kundenabwanderung"))
st.write(t("Estimate how likely a telecom customer is to leave, see why, "
           "and check whether a retention offer is worth sending.",
           "Schätzen Sie, wie wahrscheinlich ein Telekom-Kunde kündigt, sehen Sie die Gründe "
           "und prüfen Sie, ob sich ein Bleibeangebot lohnt."))
tab_customer, tab_campaign, tab_model = st.tabs(
    [t("Single customer", "Einzelner Kunde"), t("Retention campaign", "Bleibeangebote"),
     t("Model results", "Modellergebnisse")])

with tab_customer:
    form, result = st.columns([1, 1.2], gap="large")
    with form:
        contract = st.selectbox(LABELS["Contract"], ["Month-to-month", "One year", "Two year"],
                                format_func=value_name, key="contract")
        tenure = st.slider(LABELS["tenure"], 0, 72, 3, key="tenure")
        monthly = st.slider(LABELS["MonthlyCharges"] + " ($)", 18, 120, 85, key="monthly")
        internet = st.selectbox(LABELS["InternetService"], ["Fiber optic", "DSL", "No"],
                                format_func=value_name, key="internet")
        payment = st.selectbox(LABELS["PaymentMethod"], [
            "Electronic check", "Mailed check", "Bank transfer (automatic)",
            "Credit card (automatic)"], format_func=value_name, key="payment")
        addons = st.multiselect(t("Internet add-ons", "Zusatzoptionen"), ADDONS,
                                format_func=LABELS.get, key="addons",
                                placeholder=t("Choose options", "Optionen wählen"),
                                disabled=internet == "No")
        with st.expander(t("More details", "Weitere Angaben")):
            phone = st.checkbox(LABELS["PhoneService"], True, key="phone")
            lines = st.checkbox(LABELS["MultipleLines"], disabled=not phone, key="lines")
            paperless = st.checkbox(LABELS["PaperlessBilling"], True, key="paperless")
            senior = st.checkbox(LABELS["SeniorCitizen"], key="senior")
            partner = st.checkbox(t("Has a partner", "Hat Partner/in"), key="partner")
            dependents = st.checkbox(t("Has dependents", "Hat Angehörige"), key="dependents")
            gender = st.radio(LABELS["gender"], ["Female", "Male"], horizontal=True,
                              format_func=value_name, key="gender")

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
        st.metric(t("Churn probability", "Kündigungswahrscheinlichkeit"), num(probability, ".0%"),
                  num((probability - metrics["churn_rate"]) * 100, "+.0f")
                  + t(" points vs. average customer", " Prozentpunkte zum Durchschnittskunden"),
                  delta_color="inverse")
        st.progress(probability)
        st.subheader(t("What drives this prediction", "Was die Vorhersage beeinflusst"))
        factors = explain(customer).head(7).rename("impact").rename_axis("feature").reset_index()
        factors["label"] = [
            f"{LABELS[f]}: {value_name(customer[f].iloc[0])}" for f in factors["feature"]]
        raises, lowers = t("Raises risk", "Erhöht das Risiko"), t("Lowers risk", "Senkt das Risiko")
        factors["effect"] = factors["impact"].gt(0).map(
            {True: raises, False: lowers})
        st.altair_chart(alt.Chart(factors).mark_bar().encode(
            x=alt.X("impact", title=t("SHAP value (log-odds)", "SHAP-Wert (Log-Odds)")),
            y=alt.Y("label", sort=None, title=None, axis=alt.Axis(labelLimit=280, labelOverlap=False)),
            color=alt.Color("effect", title=None, legend=alt.Legend(orient="top"),
                            scale=alt.Scale(domain=[raises, lowers],
                                            range=[RAISES, LOWERS])),
            tooltip=[alt.Tooltip("label", title=t("Feature", "Merkmal")),
                     alt.Tooltip("impact", format="+.2f", title=t("Impact", "Einfluss"))],
        ).properties(height=300), width="stretch")
        st.caption(t("Compared with the average customer. These are patterns in the data, "
                     "not proof of cause.",
                     "Im Vergleich zum Durchschnittskunden. Das sind Muster in den Daten, "
                     "kein Beweis für eine Ursache."))

with tab_campaign:
    st.write(t("Who should get a retention offer? Change the assumptions to see the result on "
               f"the {num(metrics['test'])} test customers the model never saw in training.",
               "Wer sollte ein Bleibeangebot bekommen? Ändern Sie die Annahmen und sehen Sie das Ergebnis "
               f"für die {num(metrics['test'])} Testkunden, die das Modell im Training nie gesehen hat."))
    defaults = metrics["assumptions"]
    a, b, c = st.columns(3)
    cost = a.slider(t("Cost of one offer ($)", "Kosten pro Angebot ($)"), 5, 150, defaults["offer_cost"], 5,
                    key="cost")
    save = b.slider(t("Leavers who stay after an offer (%)", "Kündiger, die nach dem Angebot bleiben (%)"),
                    5, 80, int(defaults["save_rate"] * 100), 5, key="save") / 100
    value = c.slider(t("Value of a kept customer ($)", "Wert eines gehaltenen Kunden ($)"), 100, 2000,
                     defaults["customer_value"], 50, key="value")

    threshold = break_even(cost, save, value)
    model = campaign_result(test.churn, test.probability, cost, save, value, threshold)
    everyone = campaign_result(test.churn, test.probability, cost, save, value, 0)
    money = lambda v: t(("-" if v < 0 else "") + "$" + num(abs(v)), num(v) + " $")

    a, b, c = st.columns(3)
    a.metric(t("Send the offer above", "Angebot senden ab"),
             num(threshold, ".0%") + t(" risk", " Risiko"))
    b.metric(t("Customers contacted", "Kontaktierte Kunden"),
             num(model["contacted"]) + t(" of ", " von ") + num(len(test)))
    c.metric(t("Leavers reached", "Erreichte Kündiger"), num(model["churners_reached"] / test.churn.sum(), ".0%"))
    a, b, _ = st.columns(3)
    a.metric(t("Net benefit with model", "Nettonutzen mit Modell"), money(model["net_benefit"]))
    b.metric(t("Net benefit if everyone is contacted", "Nettonutzen, wenn alle kontaktiert werden"), money(everyone["net_benefit"]))
    st.caption(t("Example assumptions, not real company figures. An offer pays off when "
                 "risk × save rate × customer value is higher than its cost.",
                 "Beispielannahmen, keine echten Firmenzahlen. Ein Angebot lohnt sich, wenn "
                 "Risiko × Erfolgsquote × Kundenwert höher ist als die Kosten."))

with tab_model:
    default, business = metrics["default_threshold"], metrics["business_threshold"]
    a, b, c = st.columns(3)
    a.metric(t("ROC-AUC (test)", "ROC-AUC (Test)"), num(metrics["roc_auc"], ".2f"))
    b.metric(t("Accuracy (test)", "Genauigkeit (Test)"), num(default["accuracy"], ".1%"))
    c.metric(t("Accuracy of always guessing 'stays'", "Genauigkeit, wenn man immer „bleibt“ rät"),
             num(metrics["baseline_accuracy"], ".1%"))
    st.write(t("Accuracy alone says little here, because most customers stay. "
               "Lowering the cut-off finds many more leavers, with more false alarms:",
               "Genauigkeit allein sagt hier wenig, weil die meisten Kunden bleiben. Ein niedrigerer "
               "Schwellenwert findet deutlich mehr Kündiger, aber mit mehr Fehlalarmen:"))
    st.dataframe(pd.DataFrame([
        {t("Cut-off", "Schwellenwert"): num(m["threshold"], ".0%"),
         t("Leavers found (recall)", "Gefundene Kündiger (Recall)"): num(m["recall"], ".0%"),
         t("Alarms that are right (precision)", "Richtige Alarme (Precision)"): num(m["precision"], ".0%"),
         t("Accuracy", "Genauigkeit"): num(m["accuracy"], ".1%")} for m in (default, business)]),
        hide_index=True, width="stretch")
    st.subheader(t("Model comparison", "Modellvergleich"))
    st.dataframe(pd.DataFrame([
        {t("Model", "Modell"): value_name(n),
         t("ROC-AUC (5-fold CV)", "ROC-AUC (5-fache Kreuzvalidierung)"):
             f"{num(m['cv_auc'], '.3f')} ± {num(m['cv_auc_std'], '.3f')}"}
        for n, m in metrics["comparison"].items()]), hide_index=True, width="stretch")
    st.write(t(f"The three models are practically tied, so the app uses **{metrics['model']}**, "
               "the simplest one to explain.",
               "Die drei Modelle sind praktisch gleich gut. Deshalb nutzt die App das Modell "
               f"**{value_name(metrics['model'])}**, weil es am einfachsten zu erklären ist."))

st.divider()
st.caption(t("Built by Dhruv Galani · Data: Telco Customer Churn (Kaggle), a fictional sample dataset",
             "Erstellt von Dhruv Galani · Daten: Telco Customer Churn (Kaggle), ein fiktiver Beispieldatensatz"))
