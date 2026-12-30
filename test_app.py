import io, numpy as np, pandas as pd
from sklearn.datasets import load_iris
import ml, app as web

def samples():
    r = np.random.default_rng(0); n = 200
    area = r.integers(500, 3000, n); city = r.choice(["A", "B"], n)
    house = pd.DataFrame({"area": area, "city": city, "Price": area*100 + r.normal(0, 9000, n)})
    tenure = r.integers(1, 60, n).astype(float); tenure[:5] = np.nan
    churn = pd.DataFrame({"tenure": tenure, "plan": city, "Churn": np.where(r.random(n) < .15, "Yes", "No")})
    iris = load_iris(as_frame=True).frame.rename(columns={"target": "Species"})
    return {"house": (house, "Price"), "churn": (churn, "Churn"), "iris": (iris, "Species")}

for name, (df, target) in samples().items():
    df.to_csv(f"sample_{name}.csv", index=False)
    bundle, rep = ml.train(df, target, tune="random", n_iter=3)
    assert rep["shap"], rep["notes"]
    new = df.drop(columns=target).head()
    if "city" in new: new["city"] = "Z"
    out, warns = ml.predict(bundle, new)
    assert len(out) == 5
    assert not any("failed" in n for n in rep["notes"]), rep["notes"]
    print(name, rep["task"], rep["best"], len(rep["results"]), "models", warns)

c = web.app.test_client()
assert c.get("/app").location == "/login"
with c.session_transaction() as s: s["user"] = "tester"
assert "Meet the team" in c.get("/").text and c.get("/app").status_code == 200
with c.session_transaction() as s: t = s["token"]
def post(url, path=None, **data):
    if path: data["file"] = (io.BytesIO(open(path, "rb").read()), path)
    return c.post(url, data={"token": t, **data}, content_type="multipart/form-data")
html = post("/upload", "sample_iris.csv").text
url = html.split('action="/train/')[1].split('"')[0]
assert "Distribution of" in html
loc = post("/train/"+url, target="Species", task="auto").location
r = c.get(loc); assert r.status_code == 200 and "confusion" in r.text
assert c.get(loc+"/download").status_code == 200
p = post(loc+"/predict", "sample_iris.csv", row="1").text
assert "Download predictions" in p and "Why row 1" in p
post(loc+"/delete")
print("Web flow passed")
