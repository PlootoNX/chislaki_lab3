from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.datasets import load_iris

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"
for directory in (DATA, TABLES, FIGURES):
    directory.mkdir(exist_ok=True)

SEED = 67
COLORS = {"setosa": "#d62728", "versicolor": "#1f77b4", "virginica": "#2ca02c"}
rng = np.random.default_rng(SEED)
samples = {
    "A": rng.normal(0, 1, 1000),
    "B": rng.uniform(-3, 3, 1000),
    "C": np.concatenate((rng.normal(-2, 0.5, 500), rng.normal(2, 0.5, 500))),
}
rng.shuffle(samples["C"])
pd.DataFrame(samples).to_csv(DATA / "synthetic_samples.csv", index=False)

iris_raw = load_iris(as_frame=True)
iris = iris_raw.data.copy()
iris.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
iris["species"] = iris_raw.target.map(dict(enumerate(iris_raw.target_names)))
iris.to_csv(DATA / "iris.csv", index=False)


def summary(values):
    s = pd.Series(values)
    return {
        "n": s.count(), "min": s.min(), "max": s.max(), "mean": s.mean(),
        "median": s.median(), "std": s.std(ddof=1),
        "Q0.25": s.quantile(0.25), "Q0.75": s.quantile(0.75),
        "range": s.max() - s.min(), "IQR": s.quantile(0.75) - s.quantile(0.25),
    }

synthetic_summary = pd.DataFrame({name: summary(values) for name, values in samples.items()}).T
iris_summary = pd.DataFrame({name: summary(iris[name]) for name in iris.columns[:4]}).T
synthetic_summary.to_csv(TABLES / "synthetic_summary.csv")
iris_summary.to_csv(TABLES / "iris_summary.csv")
by_species = iris.groupby("species", sort=False)["petal_length"].agg(["count", "mean", "median", "std"])
by_species.to_csv(TABLES / "petal_length_by_species.csv")
correlations = iris.iloc[:, :4].corr(method="pearson")
correlations.to_csv(TABLES / "correlations.csv")

counts = iris["species"].value_counts(sort=False)
proportions = {species: float((iris.loc[iris.species == species, "petal_length"] <= 4).mean()) for species in counts.index}
bootstrap_rng = np.random.default_rng(SEED)
virginica = iris.loc[iris.species == "virginica", "petal_length"].to_numpy()
bootstrap_samples = bootstrap_rng.choice(virginica, size=(1000, len(virginica)), replace=True)
bootstrap = pd.DataFrame({"mean": bootstrap_samples.mean(axis=1), "median": np.median(bootstrap_samples, axis=1)})
bootstrap.to_csv(TABLES / "bootstrap.csv", index=False)

metrics = {
    "seed": SEED,
    "iris_shape": iris.shape,
    "missing": int(iris.isna().sum().sum()),
    "counts": counts.to_dict(),
    "largest_std_sample": synthetic_summary["std"].idxmax(),
    "largest_iqr_iris": iris_summary["IQR"].idxmax(),
    "A_sorted_first": np.sort(samples["A"])[:5].tolist(),
    "A_sorted_last": np.sort(samples["A"])[-5:].tolist(),
    "proportions_le_4": proportions,
    "max_correlation_pair": ["petal_length", "petal_width"],
    "max_correlation": float(correlations.loc["petal_length", "petal_width"]),
    "original_virginica_mean": float(virginica.mean()),
    "original_virginica_median": float(np.median(virginica)),
    "bootstrap_mean_std": float(bootstrap["mean"].std(ddof=1)),
    "bootstrap_median_std": float(bootstrap["median"].std(ddof=1)),
    "bootstrap_mean_range": [float(bootstrap["mean"].min()), float(bootstrap["mean"].max())],
    "bootstrap_median_range": [float(bootstrap["median"].min()), float(bootstrap["median"].max())],
}
(TABLES / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "figure.dpi": 130})
plt.rcParams["axes.titleweight"] = "bold"


def save_matplotlib(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_plotly(fig, name):
    fig.update_layout(template="plotly_white", font={"family": "Arial", "size": 12}, margin={"l": 60, "r": 30, "t": 80, "b": 60})
    fig.write_html(FIGURES / f"{name}.html", include_plotlyjs=True, full_html=True)

common_edges = np.linspace(min(v.min() for v in samples.values()), max(v.max() for v in samples.values()), 21)
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
plotly_hist = make_subplots(rows=1, cols=3, subplot_titles=list(samples), horizontal_spacing=0.08)
for i, (name, values) in enumerate(samples.items(), 1):
    axes[i - 1].hist(values, bins=common_edges, color="#4c78a8", edgecolor="white")
    for func, label, color, style in ((np.mean, "Среднее", "#d62728", "-"), (np.median, "Медиана", "#2ca02c", "--")):
        value = func(values)
        axes[i - 1].axvline(value, color=color, linestyle=style, label=f"{label}: {value:.3f}")
        plotly_hist.add_vline(x=value, line_color=color, line_dash="solid" if style == "-" else "dash", row=1, col=i)
    axes[i - 1].set(title=f"Выборка {name}", xlabel="Значение", ylabel="Число наблюдений")
    axes[i - 1].legend(fontsize=7)
    plotly_hist.add_trace(go.Histogram(x=values, xbins={"start": common_edges[0], "end": common_edges[-1], "size": common_edges[1] - common_edges[0]}, name=name, marker_color="#4c78a8"), row=1, col=i)
fig.suptitle("Гистограммы синтетических выборок (20 общих интервалов)")
save_matplotlib(fig, "01_synthetic_histograms")
plotly_hist.update_yaxes(title_text="Число наблюдений")
plotly_hist.update_xaxes(title_text="Значение")
plotly_hist.update_layout(title="Гистограммы синтетических выборок: среднее (красное), медиана (зелёное)", showlegend=False)
save_plotly(plotly_hist, "01_synthetic_histograms")

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
plotly_bins = make_subplots(rows=1, cols=3, subplot_titles=["5 интервалов", "15 интервалов", "40 интервалов"])
c_edges = np.linspace(samples["C"].min(), samples["C"].max(), 41)
for i, bins in enumerate((5, 15, 40), 1):
    edges = np.linspace(c_edges[0], c_edges[-1], bins + 1)
    axes[i - 1].hist(samples["C"], bins=edges, color="#f58518", edgecolor="white")
    axes[i - 1].set(title=f"{bins} интервалов", xlabel="Значение", ylabel="Число наблюдений")
    plotly_bins.add_trace(go.Histogram(x=samples["C"], xbins={"start": edges[0], "end": edges[-1], "size": edges[1] - edges[0]}, marker_color="#f58518"), row=1, col=i)
fig.suptitle("Влияние числа интервалов на гистограмму выборки C")
save_matplotlib(fig, "02_bin_comparison")
plotly_bins.update_layout(title="Влияние числа интервалов на гистограмму выборки C", showlegend=False)
plotly_bins.update_xaxes(title_text="Значение")
plotly_bins.update_yaxes(title_text="Число наблюдений")
save_plotly(plotly_bins, "02_bin_comparison")

fig, ax = plt.subplots(figsize=(7, 4.5))
bars = ax.bar(counts.index, counts.values, color=[COLORS[s] for s in counts.index])
for bar, value in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2, value + 0.8, f"{value} ({value / len(iris):.1%})", ha="center")
ax.set(title="Количество растений каждого вида Iris", xlabel="Вид", ylabel="Число растений", ylim=(0, 58))
save_matplotlib(fig, "03_species_counts")
fig_plotly = go.Figure(go.Bar(x=counts.index, y=counts.values, text=[f"{v} ({v / len(iris):.1%})" for v in counts.values], textposition="outside", marker_color=[COLORS[s] for s in counts.index]))
fig_plotly.update_layout(title="Количество растений каждого вида Iris", xaxis_title="Вид", yaxis_title="Число растений", yaxis_range=[0, 58])
save_plotly(fig_plotly, "03_species_counts")

species = list(counts.index)
fig, ax = plt.subplots(figsize=(8, 5))
ax.boxplot([iris.loc[iris.species == s, "petal_length"] for s in species], tick_labels=species, patch_artist=True, boxprops={"facecolor": "#aec7e8"}, medianprops={"color": "#d62728", "linewidth": 2})
ax.set(title="Длина лепестка по видам Iris", xlabel="Вид", ylabel="Длина лепестка, см")
ax.grid(axis="y", alpha=0.25)
save_matplotlib(fig, "04_petal_boxplot")
fig_plotly = go.Figure()
for s in species:
    fig_plotly.add_trace(go.Box(y=iris.loc[iris.species == s, "petal_length"], name=s, boxpoints=False, marker_color=COLORS[s]))
fig_plotly.update_layout(title="Длина лепестка по видам Iris (усы: 1,5 IQR)", xaxis_title="Вид", yaxis_title="Длина лепестка, см")
save_plotly(fig_plotly, "04_petal_boxplot")

fig, ax = plt.subplots(figsize=(8, 5.5))
fig_plotly = go.Figure()
for s in species:
    group = iris[iris.species == s]
    ax.scatter(group.petal_length, group.petal_width, label=s, color=COLORS[s], alpha=0.75, edgecolors="white", linewidths=0.4)
    fig_plotly.add_trace(go.Scatter(x=group.petal_length, y=group.petal_width, mode="markers", name=s, marker={"color": COLORS[s], "size": 9, "opacity": 0.75}))
ax.set(title="Связь длины и ширины лепестка Iris", xlabel="Длина лепестка, см", ylabel="Ширина лепестка, см")
ax.legend(title="Вид")
ax.grid(alpha=0.25)
save_matplotlib(fig, "05_petal_scatter")
fig_plotly.update_layout(title="Связь длины и ширины лепестка Iris", xaxis_title="Длина лепестка, см", yaxis_title="Ширина лепестка, см")
save_plotly(fig_plotly, "05_petal_scatter")

fig, ax = plt.subplots(figsize=(7, 6))
image = ax.imshow(correlations, vmin=-1, vmax=1, cmap="RdBu_r")
ax.set_xticks(range(4), correlations.columns, rotation=30, ha="right")
ax.set_yticks(range(4), correlations.index)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{correlations.iloc[i, j]:.2f}", ha="center", va="center")
fig.colorbar(image, ax=ax, label="Корреляция Пирсона")
ax.set_title("Корреляционная матрица признаков Iris")
save_matplotlib(fig, "06_correlations")
fig_plotly = go.Figure(go.Heatmap(z=correlations.values, x=correlations.columns, y=correlations.index, zmin=-1, zmax=1, colorscale="RdBu", reversescale=True, text=correlations.values, texttemplate="%{text:.2f}", colorbar={"title": "r"}))
fig_plotly.update_layout(title="Корреляционная матрица признаков Iris")
save_plotly(fig_plotly, "06_correlations")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
plotly_ecdf = make_subplots(rows=1, cols=2, subplot_titles=["Синтетические выборки", "petal_length по видам Iris"])
for name, values in samples.items():
    ordered = np.sort(values)
    y = np.arange(1, len(ordered) + 1) / len(ordered)
    axes[0].step(ordered, y, where="post", label=f"{name}, медиана {np.median(values):.3f}")
    axes[0].axvline(np.median(values), linestyle=":", alpha=0.4)
    plotly_ecdf.add_trace(go.Scatter(x=ordered, y=y, mode="lines", line_shape="hv", name=name), row=1, col=1)
for s in species:
    values = iris.loc[iris.species == s, "petal_length"].to_numpy()
    ordered = np.sort(values)
    y = np.arange(1, len(ordered) + 1) / len(ordered)
    axes[1].step(ordered, y, where="post", color=COLORS[s], label=f"{s}, медиана {np.median(values):.2f}")
    axes[1].axvline(np.median(values), color=COLORS[s], linestyle=":", alpha=0.6)
    plotly_ecdf.add_trace(go.Scatter(x=ordered, y=y, mode="lines", line_shape="hv", name=s, line_color=COLORS[s]), row=1, col=2)
for ax in axes:
    ax.axhline(0.5, color="black", linestyle="--", linewidth=0.8)
    ax.set(xlabel="Значение", ylabel="Накопленная доля", ylim=(0, 1.02))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
axes[0].set_title("ЭФР синтетических выборок")
axes[1].set_title("ЭФР длины лепестка по видам, см")
save_matplotlib(fig, "07_ecdf")
plotly_ecdf.add_hline(y=0.5, line_dash="dash", line_color="black")
plotly_ecdf.update_yaxes(range=[0, 1.02], title_text="Накопленная доля")
plotly_ecdf.update_xaxes(title_text="Значение")
plotly_ecdf.update_layout(title="Эмпирические функции распределения (пунктир — уровень 0,5)")
save_plotly(plotly_ecdf, "07_ecdf")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, column, original in zip(axes, ("mean", "median"), (virginica.mean(), np.median(virginica))):
    ax.hist(bootstrap[column], bins=30, color="#72b7b2", edgecolor="white")
    ax.axvline(original, color="#d62728", linewidth=2, label=f"Исходная: {original:.3f}")
    ax.set(title=f"Бутстреп: {'средние' if column == 'mean' else 'медианы'}", xlabel="Длина лепестка, см", ylabel="Число выборок")
    ax.legend()
fig.suptitle("1000 бутстреп-выборок для petal_length вида virginica")
save_matplotlib(fig, "08_bootstrap")
plotly_bootstrap = make_subplots(rows=1, cols=2, subplot_titles=["Средние", "Медианы"])
for i, (column, original) in enumerate((("mean", virginica.mean()), ("median", np.median(virginica))), 1):
    plotly_bootstrap.add_trace(go.Histogram(x=bootstrap[column], nbinsx=30, marker_color="#72b7b2"), row=1, col=i)
    plotly_bootstrap.add_vline(x=original, line_color="#d62728", row=1, col=i)
plotly_bootstrap.update_layout(title="Бутстреп для virginica: красная линия — исходная характеристика", showlegend=False, xaxis_title="Длина лепестка, см", xaxis2_title="Длина лепестка, см", yaxis_title="Число выборок")
save_plotly(plotly_bootstrap, "08_bootstrap")

print(synthetic_summary.round(4))
print(iris_summary.round(4))
print(by_species.round(4))
print(correlations.round(4))
print(json.dumps(metrics, ensure_ascii=False, indent=2))
