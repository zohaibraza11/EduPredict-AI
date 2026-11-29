"""EduPredict AI - core AI module.
AI components (both written from scratch with NumPy):
  1. Softmax Regression (multi-class logistic regression, gradient descent)
  2. Neural Network (one hidden layer, backpropagation)
Integration: soft voting (average of both probability outputs) = Ensemble.
"""
import os, pickle, time
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
TRAIN_PATH = os.path.join(BASE, "training_data.csv")
STUDENTS_PATH = os.path.join(BASE, "student_records.csv")
MODEL_PATH = os.path.join(BASE, "model_v3.pkl")
FEATURES = ["attendance", "assignment_score", "quiz_score", "class_test_score",
            "preboard_score", "class_participation", "homework_completion"]
LABELS = ["At Risk", "Average", "Good", "Excellent"]
# Grading criteria used to label the sample data (weights add up to 1.0)
WEIGHTS = {"attendance": 0.15, "assignment_score": 0.10, "quiz_score": 0.10, "class_test_score": 0.15,
           "preboard_score": 0.25, "class_participation": 0.10, "homework_completion": 0.15}
CUTS = [62, 70, 77]          # score limits: At Risk | Average | Good | Excellent
NAMES = ["Ali Raza","Ayesha Khan","Hamza Malik","Fatima Noor","Usman Tariq","Zainab Ahmed","Bilal Hussain","Maryam Iqbal","Hassan Ali","Sana Javed","Ahmed Raza","Hira Aslam","Talha Mahmood","Noor Fatima","Saad Ahmad","Iqra Shahid","Danish Butt","Laiba Khalid","Faizan Qureshi","Amna Siddiqui","Umer Farooq","Rabia Anwar","Shahid Mehmood","Sidra Yousaf","Kamran Akbar","Mahnoor Saleem","Waqas Ahmad","Areeba Zahid","Junaid Sheikh","Komal Rashid","Imran Haider","Anam Gul","Rizwan Ali","Hina Pervaiz","Arslan Mirza","Nimra Ashraf","Adeel Chaudhry","Sobia Kanwal","Naveed Aslam","Mehwish Ali","Fahad Nawaz","Tayyaba Riaz","Owais Raza","Bushra Tahir","Haris Javed","Rida Imran","Moiz Ahmed","Saima Bashir","Zeeshan Khan","Alishba Hassan"]


def grade_score(vals):
    """Weighted score (0-100) of one student from the grading criteria."""
    return sum(w * float(vals[f]) for f, w in WEIGHTS.items())


def grade_category(score):
    """Category that belongs to a weighted score."""
    return LABELS[sum(score > c for c in CUTS)]


# ---------------------------------------------------------------- data
def generate_data(n=5000, seed=42):
    """Generates sample student data (NumPy + Pandas) and labels it from a weighted score."""
    rng = np.random.default_rng(seed)
    def pct(mu, sd):                                       # score in the range 0-100
        return rng.normal(mu, sd, n).clip(0, 100)
    df = pd.DataFrame({
        "attendance": pct(80, 12), "assignment_score": pct(70, 15), "quiz_score": pct(68, 16),
        "class_test_score": pct(66, 16), "preboard_score": pct(65, 17),
        "class_participation": pct(70, 15), "homework_completion": pct(75, 15),
    }).round(2)
    score = sum(w * df[f] for f, w in WEIGHTS.items())   # weighted score (see WEIGHTS)
    df["performance"] = pd.cut(score, [-np.inf, *CUTS, np.inf], labels=LABELS).astype(str)
    return df


def ensure_students():
    """Creates the 50 pre-saved student records on first run."""
    if os.path.exists(STUDENTS_PATH):
        return
    df = generate_data(len(NAMES), seed=7)
    df.insert(0, "name", NAMES)
    df.insert(0, "id", [f"S{i:03d}" for i in range(1, len(NAMES) + 1)])
    df["added_on"] = "Pre-saved"
    df.to_csv(STUDENTS_PATH, index=False)


def get_students():
    ensure_students()
    return pd.read_csv(STUDENTS_PATH)


def add_student(name, vals, label):
    """Saves a newly predicted student permanently."""
    df = get_students()
    row = {"id": f"S{len(df) + 1:03d}", "name": name, **vals, "performance": label,
           "added_on": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")}
    pd.concat([df, pd.DataFrame([row])]).to_csv(STUDENTS_PATH, index=False)
    return row["id"]


def _softmax(scores):
    e = np.exp(scores - scores.max(1, keepdims=True))      # subtract max for numerical stability
    return e / e.sum(1, keepdims=True)


def _prepare(X, y=None, fit_scaler=None):
    """Standardises features; one-hot encodes labels when given."""
    return (X - fit_scaler[0]) / fit_scaler[1]


# ------------------------------------- AI component 1: Softmax Regression
class SoftmaxRegression:
    """Multi-class logistic regression trained with gradient descent."""
    def __init__(self, lr=0.5, epochs=2000):
        self.lr, self.epochs = lr, epochs

    def fit(self, X, y):
        self.sc = (X.mean(0), X.std(0) + 1e-9)
        Z = _prepare(X, fit_scaler=self.sc)
        Y = (np.asarray(y)[:, None] == np.array(LABELS)[None]).astype(float)
        self.W, self.b = np.zeros((Z.shape[1], len(LABELS))), np.zeros(len(LABELS))
        for _ in range(self.epochs):
            G = (_softmax(Z @ self.W + self.b) - Y) / len(Z)   # error signal
            self.W -= self.lr * (Z.T @ G)
            self.b -= self.lr * G.sum(0)
        return self

    def proba(self, X):
        return _softmax(_prepare(X, fit_scaler=self.sc) @ self.W + self.b)


# ------------------------------------------ AI component 2: Neural Network
class NeuralNetwork:
    """Input -> 16 ReLU neurons -> softmax output, trained by backpropagation."""
    def __init__(self, hidden=16, lr=0.2, epochs=2500, seed=0):
        self.h, self.lr, self.epochs, self.seed = hidden, lr, epochs, seed

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        self.sc = (X.mean(0), X.std(0) + 1e-9)
        Z = _prepare(X, fit_scaler=self.sc)
        Y = (np.asarray(y)[:, None] == np.array(LABELS)[None]).astype(float)
        self.W1, self.b1 = rng.normal(0, 0.5, (Z.shape[1], self.h)), np.zeros(self.h)
        self.W2, self.b2 = rng.normal(0, 0.5, (self.h, len(LABELS))), np.zeros(len(LABELS))
        for _ in range(self.epochs):
            H = np.maximum(0, Z @ self.W1 + self.b1)           # forward pass
            G = (_softmax(H @ self.W2 + self.b2) - Y) / len(Z)
            dH = (G @ self.W2.T) * (H > 0)                     # backward pass
            self.W2 -= self.lr * (H.T @ G); self.b2 -= self.lr * G.sum(0)
            self.W1 -= self.lr * (Z.T @ dH); self.b1 -= self.lr * dH.sum(0)
        return self

    def proba(self, X):
        H = np.maximum(0, _prepare(X, fit_scaler=self.sc) @ self.W1 + self.b1)
        return _softmax(H @ self.W2 + self.b2)


# ------------------------------------------------------- evaluation
def metrics(y, pred):
    """Accuracy, per-class and macro precision/recall/F1, confusion matrix."""
    cm = pd.DataFrame(0, index=LABELS, columns=LABELS)
    for a, p in zip(y, pred):
        cm.loc[a, p] += 1
    tp = np.diag(cm.values).astype(float)
    prec = tp / np.maximum(cm.sum(0).values, 1)
    rec = tp / np.maximum(cm.sum(1).values, 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    cm.index, cm.columns = [f"Actual {l}" for l in LABELS], [f"Pred {l}" for l in LABELS]
    return {"accuracy": tp.sum() / len(y), "precision": prec.mean(), "recall": rec.mean(),
            "f1": f1.mean(), "cm": cm,
            "per_class": pd.DataFrame({"precision": prec, "recall": rec, "f1": f1}, index=LABELS).round(3)}


def train():
    """Trains both models on 80% of the data, tests on the unseen 20%, saves everything."""
    df = generate_data()
    df.to_csv(TRAIN_PATH, index=False)
    ensure_students()
    X, y = df[FEATURES].values, df["performance"].values
    idx = np.random.default_rng(42).permutation(len(df))
    cut = int(0.8 * len(df))
    tr, te = idx[:cut], idx[cut:]
    models = {"Softmax Regression": SoftmaxRegression().fit(X[tr], y[tr]),
              "Neural Network": NeuralNetwork().fit(X[tr], y[tr])}
    probs, ev = {}, {}
    for name, mod in models.items():
        t = time.perf_counter()
        probs[name] = mod.proba(X[te])
        dt = time.perf_counter() - t
        ev[name] = metrics(y[te], np.array(LABELS)[probs[name].argmax(1)])
        ev[name]["time"] = dt
    ens = (probs["Softmax Regression"] + probs["Neural Network"]) / 2
    ev["Ensemble"] = metrics(y[te], np.array(LABELS)[ens.argmax(1)])
    ev["Ensemble"]["time"] = ev["Softmax Regression"]["time"] + ev["Neural Network"]["time"]
    bundle = {"models": models, "eval": ev, "n_train": len(tr), "n_test": len(te)}
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)
    return ev["Ensemble"]["accuracy"]


def load_model():
    """Loads the saved models; retrains automatically if missing or incompatible."""
    try:
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    except Exception:
        train()
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)


# ------------------------------------------------------- prediction
def _clean(df):
    """Validates input: all features present, numeric, no missing values."""
    X = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    if X.isna().any().any():
        raise ValueError("Feature values must be numeric and not empty.")
    return X.values.astype(float)


def predict(bundle, row):
    """Ensemble prediction for one student: (label, probability per class)."""
    X = _clean(row)
    p = sum(mod.proba(X) for mod in bundle["models"].values())[0] / 2
    return LABELS[int(p.argmax())], dict(zip(LABELS, p))


def predict_models(bundle, row):
    """Each individual model's prediction for one student."""
    X = _clean(row)
    return {n: LABELS[int(mod.proba(X)[0].argmax())] for n, mod in bundle["models"].items()}


def predict_df(bundle, df):
    """Ensemble prediction for many students (batch)."""
    X = _clean(df)
    p = sum(mod.proba(X) for mod in bundle["models"].values()) / 2
    return np.array(LABELS)[p.argmax(1)]


def suggestions(r: dict):
    """Simple advice based on weak areas."""
    tips = []
    if r["attendance"] < 75: tips.append("Keep attendance above 75% and avoid missing classes.")
    if r["assignment_score"] < 60: tips.append("Complete assignments on time and with care.")
    if r["quiz_score"] < 60: tips.append("Revise regularly for quizzes.")
    if r["class_test_score"] < 55: tips.append("Review weak class-test topics again with your teacher.")
    if r["preboard_score"] < 55: tips.append("Practise past papers and revise weak chapters before the board exams.")
    if r["class_participation"] < 50: tips.append("Take part in class discussions and ask questions.")
    if r["homework_completion"] < 70: tips.append("Complete homework regularly.")
    return tips or ["Great job! Keep up the consistency."]


if __name__ == "__main__":
    print(f"Models trained. Ensemble test accuracy: {train():.2%}")
