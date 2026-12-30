import io, json, re, secrets, uuid
from pathlib import Path
import joblib
from werkzeug.security import generate_password_hash, check_password_hash
from flask import Flask, render_template, request, redirect, session, abort, send_file, flash
import ml, db, eda, extra

ROOT = Path(__file__).parent
UPLOADS, MODELS = ROOT/"uploads", ROOT/"saved_models"
UPLOADS.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)
app = Flask(__name__)
app.secret_key = secrets.token_hex(32)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

@app.before_request
def csrf():
    session.setdefault("token", secrets.token_hex(16))
    if request.method == "POST" and request.form.get("token") != session["token"]: abort(400)

@app.before_request
def require_login():
    if request.endpoint not in ("landing", "login", "register", "static") and "user" not in session:
        return redirect("/login")

OWNER = "JSON_UNQUOTE(JSON_EXTRACT(report, '$.owner'))"

def adopt(user):
    """Give runs made before accounts existed to the single original user."""
    for path in MODELS.glob("*.json"):
        report = json.loads(path.read_text())
        if "owner" not in report:
            path.write_text(json.dumps({**report, "owner": user}))
    db.query("UPDATE experiments SET report=JSON_SET(report, '$.owner', %s) WHERE JSON_EXTRACT(report, '$.owner') IS NULL", (user,))

def account(new):
    try:
        try: db.query("CREATE TABLE IF NOT EXISTS users (username VARCHAR(50) PRIMARY KEY, password VARCHAR(255) NOT NULL)")
        except Exception: pass   # a limited database user may not create tables
        if request.method == "POST":
            name, password = request.form["username"].strip(), request.form["password"]
            users = db.query("SELECT username FROM users LIMIT 2")
            if new:
                if not name or len(name) > 50 or len(password) < 8:
                    flash("Enter a username and a password of at least 8 characters.")
                    return redirect("/register")
                if db.query("SELECT username FROM users WHERE username=%s", (name,)):
                    flash("That username is taken.")
                    return redirect("/register")
                if len(users) == 1: adopt(users[0][0])
                db.query("INSERT INTO users VALUES (%s,%s)", (name, generate_password_hash(password)))
            rows = db.query("SELECT username, password FROM users WHERE username=%s", (name,))
            if rows and check_password_hash(rows[0][1], password):
                if len(db.query("SELECT username FROM users LIMIT 2")) == 1: adopt(rows[0][0])
                session.clear(); session["user"] = rows[0][0]
                return redirect("/app")
            flash("Wrong username or password.")
            return redirect("/login")
    except Exception:
        flash("Accounts need MySQL. Check that it is running and that .env is correct.")
    return render_template("login.html", new=new)

@app.route("/login", methods=["GET", "POST"])
def login(): return account(False)

@app.route("/register", methods=["GET", "POST"])
def register(): return account(True)

@app.after_request
def private(response):
    if "user" in session and request.endpoint != "static": response.headers["Cache-Control"] = "no-store"
    return response

def owner_of(i):
    path = MODELS/f"{valid(i)}.json"
    return json.loads(path.read_text()).get("owner") if path.exists() else None

def mine(i):
    """A model belonging to someone else looks the same as a missing one."""
    if owner_of(i) != session["user"]: abort(404)
    return i

def remember(key, value): session[key] = (session.get(key, []) + [value])[-5:]

@app.post("/logout")
def logout():
    session.clear(); return redirect("/")

def valid(i):
    if not re.fullmatch(r"[0-9a-f]{32}", i): abort(404)
    return i

def page(**kw):
    try: runs = [(i, d, f, json.loads(r)) for i, d, f, r in db.query(
        f"SELECT id, created, dataset, report FROM experiments WHERE {OWNER}=%s ORDER BY created DESC LIMIT 50", (session["user"],))]
    except Exception: runs = None
    return render_template("index.html", runs=runs, **kw)

@app.get("/")
def landing():
    team = json.loads((ROOT/"team.json").read_text(encoding="utf-8"))
    for p in team: p["has_photo"] = (ROOT/"static"/"team"/p["photo"]).is_file()
    return render_template("landing.html", team=team)

@app.get("/app")
def home(): return page()

@app.post("/upload")
def upload():
    f = request.files["file"]
    try:
        df = ml.read(f.stream, f.filename)
        i = uuid.uuid4().hex
        df.to_pickle(UPLOADS/i)
        session["name"] = f.filename
        remember("uploads", i)
        figs, outliers = eda.charts(df)
        return page(figs=figs, outliers=outliers, data=ml.profile(df), upload_id=i, preview=df.head().to_html(index=False, border=0))
    except Exception as e:
        flash(str(e)); return redirect("/app")

@app.post("/train/<i>")
def train(i):
    if valid(i) not in session.get("uploads", []): abort(404)
    path = UPLOADS/i
    try:
        bundle, report = ml.train(ml.pd.read_pickle(path), request.form["target"], request.form["task"],
            request.form.get("tune", "none"), int(request.form.get("n_iter", 8)), int(request.form.get("folds", 5)))
    except Exception as e:
        path.unlink(missing_ok=True); flash(str(e)); return redirect("/app")
    report["owner"] = session["user"]
    path.unlink()   # the dataset is not kept after training
    joblib.dump(bundle, MODELS/f"{i}.joblib")
    (MODELS/f"{i}.json").write_text(json.dumps(report))
    try: db.save(i, session.get("name", ""), report)
    except Exception: flash("Model saved, but MySQL is unavailable so history was not recorded.")
    return redirect(f"/model/{i}")

@app.get("/model/<i>")
def model(i):
    path = MODELS/f"{mine(i)}.json"
    return page(report=json.loads(path.read_text()), model_id=i)

@app.get("/model/<i>/download")
def download(i): return send_file(MODELS/f"{mine(i)}.joblib", as_attachment=True)

@app.post("/model/<i>/predict")
def predict(i):
    mine(i)
    f = request.files["file"]
    try:
        df = ml.pd.read_csv(f.stream)
        bundle = joblib.load(MODELS/f"{valid(i)}.joblib")
        out, warns = ml.predict(bundle, df)
        row, why = int(request.form.get("row", 1)), None
        if "background" not in bundle: warns.append("Train this model again to get explanations.")
        elif 1 <= row <= len(out):
            names, values = extra.explain(bundle, bundle["last_X"].iloc[[row-1]])
            why = {"row": row, "prediction": str(out["prediction"].iloc[row-1]),
                   "items": sorted(zip(names, values[0].tolist()), key=lambda t: -abs(t[1]))[:10]}
        else: warns.append(f"Row {row} does not exist.")
    except Exception as e:
        flash(str(e)); return redirect(f"/model/{i}")
    name = f"{uuid.uuid4().hex}.csv"; out.to_csv(UPLOADS/name, index=False)
    remember("results", name)
    return page(model_id=i, warns=warns, result=name, why=why, table=out.head(20).to_html(index=False, border=0))

@app.get("/result/<name>")
def result(name):
    if name not in session.get("results", []): abort(404)
    return send_file(UPLOADS/name, as_attachment=True, download_name="predictions.csv")

@app.post("/model/<i>/delete")
def delete(i):
    if owner_of(i) not in (None, session["user"]): abort(404)
    if owner_of(i): 
        for ext in ("json", "joblib"): (MODELS/f"{i}.{ext}").unlink(missing_ok=True)
    try: db.query(f"DELETE FROM experiments WHERE id=%s AND {OWNER}=%s", (i, session["user"]))
    except Exception: flash("Files deleted; MySQL history could not be updated.")
    else: flash("Run deleted.")
    return redirect("/app#history")

@app.post("/history/clear")
def clear_history():
    for path in MODELS.glob("*.json"):
        if owner_of(path.stem) == session["user"]:
            path.unlink()
            path.with_suffix(".joblib").unlink(missing_ok=True)
    try:
        db.query(f"DELETE FROM experiments WHERE {OWNER}=%s", (session["user"],))
        flash("Your history was cleared.")
    except Exception:
        flash("Your model files were deleted, but MySQL history could not be updated.")
    return redirect("/app#history")

if __name__ == "__main__": app.run(host="127.0.0.1", port=5000)
