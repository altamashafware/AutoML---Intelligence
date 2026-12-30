import numpy as np

def charts(df):
    """Plotly figures and outlier notes. Read-only: the data is not changed."""
    figs, notes = [], []
    def add(title, wide=False, **trace): figs.append({"title": title, "wide": wide, "data": [trace]})
    miss = df.isna().sum()
    if miss.sum():
        add("Missing values per column", True, type="bar", x=miss.index.tolist(), y=miss.tolist())
    num = df.select_dtypes("number")
    if num.shape[1] > 1:
        corr = num.iloc[:, :20].corr().round(2)
        add("Correlation between numeric columns", True, type="heatmap", x=corr.columns.tolist(),
            y=corr.columns.tolist(), z=corr.astype(object).where(corr.notna(), None).values.tolist(), zmin=-1, zmax=1)
    for c in df.columns[:12]:
        s = df[c].dropna()
        if c in num and s.nunique() > 10:
            s = s[np.isfinite(s)]
            counts, edges = np.histogram(s, bins=20)
            add(f"Distribution of {c}", type="bar", x=((edges[:-1] + edges[1:]) / 2).tolist(), y=counts.tolist(),
                width=np.diff(edges).tolist())
            add(f"Spread and outliers of {c}", type="violin", x=s.tolist()[:5000], name="", orientation="h")
            q1, q3 = s.quantile([.25, .75]); gap = 1.5 * (q3 - q1)
            n = int(((s < q1 - gap) | (s > q3 + gap)).sum())
            if n: notes.append(f"{c}: {n} possible outliers. Check them before removing any.")
        else:
            top = s.astype(str).value_counts()
            if len(top) <= 6:
                add(f"Distribution of {c}", type="pie", labels=top.index.tolist(), values=top.tolist(), hole=.62)
            else:
                top = top.head(12)[::-1]
                add(f"Distribution of {c} (top values)", type="bar", orientation="h", x=top.tolist(), y=top.index.tolist())
    return figs, notes
