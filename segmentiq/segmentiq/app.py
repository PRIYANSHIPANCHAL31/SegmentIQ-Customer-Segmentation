from datetime import datetime
from flask import Flask, Response, render_template, request
import db
from ml import SEGMENTS, Segmenter

app = Flask(__name__)
model = Segmenter(db.load_customers())
LIMITS = {"income": (1, 30), "spending_score": (1, 100), "frequency": (1, 40)}

@app.context_processor
def shared():
    return {"segments": SEGMENTS}

@app.route("/")
def dashboard():
    df = model.df
    summary = df.groupby("segment").agg(count=("age", "size"), income=("income", "mean"),
        score=("spending_score", "mean"), freq=("frequency", "mean"), age=("age", "mean")).round(1)
    points = {s: [{"x": r.income, "y": r.spending_score} for r in g.itertuples()]
              for s, g in df.groupby("segment")}
    return render_template("dashboard.html", total=len(df), summary=summary.to_dict("index"),
        points=points, elbow=model.elbow, accuracy=model.accuracy, silhouette=model.silhouette)

@app.route("/predict", methods=["GET", "POST"])
def predict():
    result = error = None
    if request.method == "POST":
        try:
            values = {k: float(request.form[k]) for k in LIMITS}
            if not all(lo <= values[k] <= hi for k, (lo, hi) in LIMITS.items()):
                raise ValueError
            segment, confidence = model.predict(*values.values())
            result = {"segment": segment, "confidence": confidence}
            db.save_prediction({**values, **result, "created_at": datetime.now().isoformat(" ", "seconds")})
        except (ValueError, KeyError):
            error = "Enter numbers within the ranges shown under each field."
    return render_template("predict.html", result=result, error=error, history=db.recent_predictions())

def filtered():
    df, seg, q = model.df, request.args.get("segment", ""), request.args.get("q", "").strip()
    if seg:
        df = df[df.segment == seg]
    if q:
        df = df[df.customer_id.str.contains(q, case=False, regex=False)]
    return df.sort_values("customer_id")

@app.route("/customers")
def customers():
    df = filtered()
    page = max(request.args.get("page", 1, type=int), 1)
    return render_template("customers.html", rows=df.iloc[(page-1)*20:page*20].to_dict("records"),
        page=page, pages=max((len(df)+19)//20, 1), total=len(df))

@app.route("/export")
def export():
    return Response(filtered().to_csv(index=False), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=customers.csv"})

if __name__ == "__main__":
    app.run(debug=False)
