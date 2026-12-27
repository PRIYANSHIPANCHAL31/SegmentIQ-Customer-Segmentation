# SegmentIQ: Customer Segmentation & Prediction System
Flask web app that segments customers with K-Means and classifies new ones with KNN.

**Features:** analytics dashboard, elbow chart, live prediction with history, search and filter, CSV export.
**Stack:** Python, Pandas, NumPy, scikit-learn, Flask, MySQL (SQLite fallback), Chart.js.
**Data:** 500 synthetic customers generated in `ml.py`.

## Run on your computer
    pip install -r requirements.txt
    python app.py          # open http://127.0.0.1:5000

## Use MySQL
Run `schema.sql` in MySQL, then set the variable before starting:

    # Windows PowerShell
    $env:DATABASE_URL="mysql+pymysql://root:PASSWORD@localhost:3306/segmentiq"
    # Mac / Linux
    export DATABASE_URL="mysql+pymysql://root:PASSWORD@localhost:3306/segmentiq"

## Get your live link (free)
1. Create a GitHub repository `segmentiq` and upload all files, keeping the folders.
2. On render.com choose New > Web Service and connect the repository.
3. Build: `pip install -r requirements.txt`  Start: `gunicorn -w 1 app:app`  Plan: Free.
4. Deploy and copy the `onrender.com` link.

Online, the app uses SQLite (history resets on restart). For cloud MySQL, add `DATABASE_URL` in Render.

## Model notes (for interviews)
- Features are scaled so that income, score and frequency count equally.
- k=5 is checked with the elbow chart and silhouette score.
- KNN learns the K-Means labels, so its accuracy shows agreement with those labels, not real-world accuracy.
