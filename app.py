"""EduPredict AI - Student Performance Detection System (Streamlit UI)"""
import pandas as pd
import streamlit as st
import model as m

st.set_page_config(page_title="EduPredict AI", page_icon="🎓", layout="wide")
st.markdown("""<style>
html,body,[class*="css"]{font-family:Georgia,'Times New Roman',serif}
.stApp{background:#faf7f0}
[data-testid="stSidebar"]{background:#1f2a44}
[data-testid="stSidebar"] *{color:#f5f1e6!important}
[data-testid="stSidebar"] label{font-size:1.02rem;padding:3px 0}
.brand{font-size:1.4rem;font-weight:700;border-bottom:2px solid #c9a227;padding-bottom:10px;margin-bottom:10px}
.hdr{background:#fff;border:1px solid #e2dccb;border-left:6px solid #c9a227;border-radius:6px;padding:16px 22px;margin-bottom:20px}
.hdr h2{margin:0;color:#1f2a44}.hdr p{margin:2px 0 0;color:#6b6b6b}
.card{border-radius:8px;padding:20px;text-align:center;color:#fff;margin-bottom:12px}
.card h2{margin:0;font-size:2rem;color:#fff}
.stButton>button,.stFormSubmitButton>button{background:#1f2a44;color:#fff;border:1px solid #c9a227;border-radius:6px;padding:.5rem 1.4rem}
</style>""", unsafe_allow_html=True)

COLORS = {"At Risk": "#c0392b", "Average": "#d68910", "Good": "#2471a3", "Excellent": "#1e8449"}
EMOJI = {"At Risk": "⚠️", "Average": "📘", "Good": "👍", "Excellent": "🏆"}


@st.cache_resource
def get_model():
    return m.load_model()


def header(title, sub):
    st.markdown(f'<div class="hdr"><h2>{title}</h2><p>{sub}</p></div>', unsafe_allow_html=True)


def result_card(label, text):
    st.markdown(f'<div class="card" style="background:{COLORS[label]}"><p>{text}</p>'
                f'<h2>{EMOJI[label]} {label}</h2></div>', unsafe_allow_html=True)


def show_detail(row, label):
    """Full performance details of one student."""
    vals = {f: float(row[f]) for f in m.FEATURES}
    result_card(label, f"{row['name']} ({row['id']})")
    cols = st.columns(4)
    for i, f in enumerate(m.FEATURES):
        cols[i % 4].metric(f.replace("_", " ").title(), vals[f])
    _, proba = m.predict(clf, pd.DataFrame([vals]))
    a, b = st.columns(2)
    a.markdown("**AI confidence**")
    a.bar_chart(pd.Series(proba).reindex(m.LABELS))
    b.markdown("**Suggestions**")
    for t in m.suggestions(vals):
        b.info(t)


clf = get_model()
df = m.get_students()

st.sidebar.markdown('<div class="brand">🎓 EduPredict AI</div>', unsafe_allow_html=True)
st.sidebar.caption("School & College Performance Detection")
page = st.sidebar.radio("Menu", ["🏛️ Dashboard", "➕ Predict & Save", "🔍 Student Records",
                                 "⚠️ At-Risk Alerts", "📈 Analytics", "📏 Grading Criteria", "🧠 Model Comparison",
                                 "📘 AI Methodology", "📁 Batch Prediction"], label_visibility="collapsed")
st.sidebar.markdown("---")
st.sidebar.metric("Students on record", len(df))

if page.endswith("Dashboard"):
    header("Dashboard", "Overview of all students on record")
    k = st.columns(4)
    k[0].metric("Total Students", len(df))
    k[1].metric("Avg Attendance", f"{df.attendance.mean():.1f}%")
    k[2].metric("At Risk", int((df.performance == "At Risk").sum()))
    k[3].metric("Excellent", int((df.performance == "Excellent").sum()))
    a, b = st.columns(2)
    a.markdown("**Performance distribution**")
    a.bar_chart(df.performance.value_counts().reindex(m.LABELS).fillna(0))
    b.markdown("**Recently added students**")
    b.dataframe(df.tail(8)[["id", "name", "performance", "added_on"]], hide_index=True, use_container_width=True)

elif page.endswith("Predict & Save"):
    header("Predict & Save", "Detect a student's performance. The record is saved automatically.")
    with st.form("predict"):
        name = st.text_input("Student name")
        c1, c2 = st.columns(2)
        att = c1.slider("Attendance (%)", 0, 100, 80)
        assign = c1.slider("Assignment score", 0, 100, 70)
        quiz = c1.slider("Quiz score", 0, 100, 65)
        test = c1.slider("Class test score", 0, 100, 65)
        pre = c2.slider("Preboard score", 0, 100, 65)
        part = c2.slider("Class participation (teacher rating)", 0, 100, 70)
        hw = c2.slider("Homework completion (%)", 0, 100, 75)
        go = st.form_submit_button("🚀 Predict & Save")
    if go:
        if not name.strip():
            st.error("Please enter the student name.")
        else:
            vals = dict(attendance=att, assignment_score=assign, quiz_score=quiz, class_test_score=test,
                        preboard_score=pre, class_participation=part, homework_completion=hw)
            label, proba = m.predict(clf, pd.DataFrame([vals]))
            sid = m.add_student(name.strip(), vals, label)
            st.success(f"Saved as {sid}. Total students on record: {len(df) + 1}")
            result_card(label, f"{name.strip()} - predicted performance (Ensemble)")
            pm = m.predict_models(clf, pd.DataFrame([vals]))
            st.caption("Individual models:  " + "   |   ".join(f"{k}: **{v}**" for k, v in pm.items()))
            a, b = st.columns(2)
            a.markdown("**AI confidence**")
            a.bar_chart(pd.Series(proba).reindex(m.LABELS))
            b.markdown("**Suggestions**")
            for t in m.suggestions(vals):
                b.info(t)

elif page.endswith("Student Records"):
    header("Student Records", "Search by name, then click a row to see the full performance details")
    c1, c2 = st.columns([2, 1])
    q = c1.text_input("🔍 Search student name")
    flt = c2.multiselect("Filter by performance", m.LABELS)
    view = df[df.name.str.contains(q, case=False, na=False)] if q else df
    if flt:
        view = view[view.performance.isin(flt)]
    view = view.reset_index(drop=True)
    st.caption(f"{len(view)} student(s) found")
    ev = st.dataframe(view[["id", "name", "performance"]], on_select="rerun",
                      selection_mode="single-row", hide_index=True, use_container_width=True)
    if ev.selection.rows:
        s = view.iloc[ev.selection.rows[0]]
        st.markdown("---")
        show_detail(s, s["performance"])
    st.download_button("⬇️ Download all records (CSV)", df.to_csv(index=False), "student_records.csv")

elif page.endswith("At-Risk Alerts"):
    header("At-Risk Alerts", "Students who need immediate attention")
    risk = df[df.performance == "At Risk"].copy()
    risk["main_concern"] = risk.apply(lambda r: m.suggestions(r[m.FEATURES].to_dict())[0], axis=1)
    st.metric("Students at risk", len(risk))
    st.dataframe(risk[["id", "name", "attendance", "preboard_score", "homework_completion", "main_concern"]]
                 .sort_values("preboard_score"), hide_index=True, use_container_width=True)

elif page.endswith("Analytics"):
    header("Analytics", "How each factor relates to performance")
    st.markdown("**Average of each factor per performance category**")
    st.dataframe(df.groupby("performance")[m.FEATURES].mean().reindex(m.LABELS).round(1), use_container_width=True)
    f = st.selectbox("Compare a factor", m.FEATURES)
    st.bar_chart(df.groupby("performance")[f].mean().reindex(m.LABELS))

elif page.endswith("Grading Criteria"):
    header("Grading Criteria", "How much each factor counts and which score gives which category")
    a1, b1 = st.columns(2)
    a1.markdown("**1. Weight of each factor**")
    wt = pd.DataFrame({"Factor": [f.replace("_", " ").title() for f in m.WEIGHTS],
                       "Weight (%)": [int(w * 100) for w in m.WEIGHTS.values()]})
    a1.dataframe(wt.sort_values("Weight (%)", ascending=False), hide_index=True, use_container_width=True)
    b1.markdown("**2. Weighted score to category**")
    c = m.CUTS
    b1.dataframe(pd.DataFrame({"Weighted score": [f"{c[0]} or below", f"{c[0]} to {c[1]}", f"{c[1]} to {c[2]}", f"above {c[2]}"],
                               "Category": m.LABELS}), hide_index=True, use_container_width=True)
    st.info("Score = sum of (factor x weight). No single factor decides the category: "
            "for example a student with 40% attendance can still be Good if the other factors are strong. "
            "The AI was not given this formula; it learned the pattern from 5000 labelled examples.")
    st.markdown("**3. Try the calculator**")
    cols = st.columns(4)
    vals = {f: cols[i % 4].slider(f.replace("_", " ").title(), 0, 100, 70, key=f"gc_{f}") for i, f in enumerate(m.WEIGHTS)}
    sc = m.grade_score(vals)
    result_card(m.grade_category(sc), f"Weighted score: {sc:.1f}")

elif page.endswith("Model Comparison"):
    header("Model Comparison", "Softmax Regression and Neural Network (self-written) and their Ensemble, tested on unseen students")
    ev = clf["eval"]
    st.caption(f"Trained on {clf['n_train']} students, tested on {clf['n_test']} unseen students.")
    tbl = pd.DataFrame({n: {"Accuracy": e["accuracy"], "Precision": e["precision"], "Recall": e["recall"],
                            "F1-score": e["f1"], "Prediction time (s)": e["time"]} for n, e in ev.items()}).T.round(3)
    st.dataframe(tbl, use_container_width=True)
    st.bar_chart(tbl[["Accuracy", "Precision", "Recall", "F1-score"]])
    pick = st.selectbox("Show details for", list(ev))
    a, b = st.columns(2)
    a.markdown("**Confusion matrix**")
    a.dataframe(ev[pick]["cm"], use_container_width=True)
    b.markdown("**Per-class precision / recall / F1**")
    b.dataframe(ev[pick]["per_class"], use_container_width=True)
    st.info("Precision = of the students predicted in a class, how many truly belong. "
            "Recall = of the students truly in a class, how many were found.")
    if st.button("Retrain models"):
        st.success(f"Retrained. Ensemble accuracy: {m.train():.2%}")
        st.cache_resource.clear()

elif page.endswith("AI Methodology"):
    header("AI Methodology & Ethics", "Why these techniques, how they work, and their limits")
    st.markdown("""
**Problem:** Detect early which school or college students are *At Risk* so teachers can help them in time. Only factors a teacher can observe and record are used: attendance, assignments, quizzes, class tests, preboard score, class participation and homework completion.

**Why Softmax Regression?** Performance grows steadily with these factors, so a linear model that learns one weight per factor suits the problem and is easy to explain.
**Why a Neural Network?** It can also learn non-linear patterns, for example weak preboard marks matter more when attendance is also low.

**Softmax Regression - step by step**
1. Standardise the 7 factors. 2. Give each factor a weight and add them up into a score for every class.
3. Turn the scores into probabilities (softmax). 4. Compare with the true class and nudge the weights (gradient descent). 5. Repeat 2000 times.

**Neural Network - step by step**
1. Standardise the factors. 2. Pass them through 16 hidden neurons (ReLU). 3. The output layer gives the probability of each class.
4. Backpropagation sends the error backwards and adjusts all weights. 5. Repeat 2500 times.

**Integration (Ensemble):** both models output class probabilities; the system averages them (soft voting). One model's weakness is covered by the other.

**Ethics & limitations**
- **Privacy:** student records are personal data; use only with permission and keep them secure.
- **Bias:** the model must not judge a student by gender, background or similar traits. None are used here.
- **Misuse:** the result is a *support tool*, not a final judgement. A teacher must make the decision, and a label must never be used to punish.
- **Limitations:** the data is synthetic and its labels follow a clear formula, so accuracy on real students would be lower. Only 7 factors are considered.
""")

else:
    header("Batch Prediction", "Predict performance for many students from a CSV file")
    st.write(f"Required columns: `{', '.join(m.FEATURES)}`")
    st.download_button("⬇️ Sample CSV", m.generate_data(10).drop(columns="performance").to_csv(index=False), "sample.csv")
    f = st.file_uploader("Upload CSV", type="csv")
    if f:
        try:
            d = pd.read_csv(f)
        except Exception:
            st.error("Could not read this file. Please upload a valid CSV.")
            st.stop()
        miss = [c for c in m.FEATURES if c not in d.columns]
        if miss:
            st.error(f"Missing columns: {miss}")
        else:
            try:
                d["predicted_performance"] = m.predict_df(clf, d)
            except ValueError as e:
                st.error(str(e))
                st.stop()
            st.dataframe(d, use_container_width=True)
            st.download_button("⬇️ Download results", d.to_csv(index=False), "results.csv")
