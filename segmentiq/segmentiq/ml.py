import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

FEATURES = ["income", "spending_score", "frequency"]
# name: (income in lakh, spending score, orders per year), colour, business action
SEGMENTS = {
    "Premium Loyalists": ((18, 80, 24), "#a78bfa", "Offer VIP rewards and early access."),
    "Careful Affluents": ((18, 20, 6), "#60a5fa", "Show quality and value with personal offers."),
    "Steady Regulars": ((10, 50, 12), "#34d399", "Upsell bundles and loyalty points."),
    "Impulse Shoppers": ((4, 80, 18), "#f472b6", "Run flash sales and EMI offers."),
    "Budget Savers": ((4, 20, 4), "#fbbf24", "Send discounts and seasonal deals."),
}

def make_data(n_each=100, seed=42):
    """Synthetic demo customers (not real company data)."""
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(p, (1.6, 7, 2), (n_each, 3)) for p, _, _ in SEGMENTS.values()])
    X = np.clip(X, [1.5, 1, 1], [30, 100, 40])
    df = pd.DataFrame(X, columns=FEATURES).round({"income": 1, "spending_score": 0, "frequency": 0})
    df.insert(0, "age", rng.integers(18, 66, len(df)))
    df.insert(0, "customer_id", [f"C{i:04d}" for i in range(1, len(df) + 1)])
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)

class Segmenter:
    def __init__(self, df):
        self.scaler = StandardScaler().fit(df[FEATURES].to_numpy())
        X = self.scaler.transform(df[FEATURES].to_numpy())
        km = KMeans(n_clusters=5, n_init=10, random_state=42).fit(X)
        # give each cluster a unique business name (closest profile)
        protos = self.scaler.transform(np.array([s[0] for s in SEGMENTS.values()]))
        cost = np.linalg.norm(km.cluster_centers_[:, None] - protos[None], axis=2)
        rows, cols = linear_sum_assignment(cost)
        names = dict(zip(rows, np.array(list(SEGMENTS))[cols]))
        y = np.array([names[c] for c in km.labels_])
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
        self.knn = KNeighborsClassifier(n_neighbors=7).fit(Xtr, ytr)
        self.accuracy = self.knn.score(Xte, yte)
        self.silhouette = silhouette_score(X, km.labels_)
        self.elbow = [round(float(KMeans(k, n_init=10, random_state=42).fit(X).inertia_), 1) for k in range(1, 11)]
        self.df = df.assign(segment=y)

    def predict(self, income, score, freq):
        x = self.scaler.transform([[income, score, freq]])
        proba = self.knn.predict_proba(x)[0]
        i = int(proba.argmax())
        return str(self.knn.classes_[i]), round(float(proba[i]) * 100)
