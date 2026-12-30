import os, json, pymysql
from dotenv import load_dotenv
load_dotenv()

def query(sql, args=()):
    con = pymysql.connect(host=os.getenv("DB_HOST", "localhost"), port=int(os.getenv("DB_PORT", 3306)),
                user=os.getenv("DB_USER", ""), password=os.getenv("DB_PASSWORD", ""),
        database=os.getenv("DB_NAME", "automl"), autocommit=True, connect_timeout=3)
    try:
        with con.cursor() as cur:
            cur.execute(sql, args); return cur.fetchall()
    finally: con.close()

def save(run_id, filename, report):
    query("INSERT INTO experiments (id, dataset, report) VALUES (%s,%s,%s)", (run_id, filename, json.dumps(report)))

def history():
    return query("SELECT id, created, dataset, report FROM experiments ORDER BY created DESC LIMIT 50")

def delete(run_id): query("DELETE FROM experiments WHERE id=%s", (run_id,))
