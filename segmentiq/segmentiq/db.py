import os
import pandas as pd
from sqlalchemy import create_engine, inspect, text
from ml import make_data

# MySQL: mysql+pymysql://user:password@host:3306/segmentiq  (SQLite if not set)
engine = create_engine(os.getenv("DATABASE_URL", "sqlite:///segmentiq.db"), pool_pre_ping=True)

def load_customers():
    if not inspect(engine).has_table("customers"):
        make_data().to_sql("customers", engine, index=False)
    return pd.read_sql("SELECT * FROM customers", engine)

def save_prediction(row):
    pd.DataFrame([row]).to_sql("predictions", engine, index=False, if_exists="append")

def recent_predictions():
    if not inspect(engine).has_table("predictions"):
        return []
    with engine.connect() as c:
        q = text("SELECT * FROM predictions ORDER BY created_at DESC LIMIT 8")
        return [dict(r) for r in c.execute(q).mappings()]
