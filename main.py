import time
import warnings
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_svmlight_file
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

warnings.filterwarnings("ignore")

print("carregando dados")
X_train_sparse, y_train = load_svmlight_file("data/train.txt", n_features=132)
X_test_sparse, y_test = load_svmlight_file("data/test.txt", n_features=132)

X_train = X_train_sparse.toarray()
X_test = X_test_sparse.toarray()

print(f"treino: {X_train.shape[0]} exemplos, {X_train.shape[1]} features")
print(f"teste:  {X_test.shape[0]} exemplos")
print(f"classes: {np.unique(y_train).astype(int)}")

#classificadores a serem testados
classifiers = {
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Naïve Bayes": GaussianNB(),
    "LDA": LinearDiscriminantAnalysis(),
    "Logistic Regression": LogisticRegression(max_iter=1000, solver="lbfgs"),
    "Decision Tree": DecisionTreeClassifier(),
    "SVM": SVC(kernel="rbf"),
}

# acurácia × Tamanho de treino
train_sizes = list(range(1000, 20001, 1000))
results = {name: [] for name in classifiers}

print("\n=== acurácia vs. tamanho de treino ===")
for n in train_sizes:
    X_sub, y_sub = X_train[:n], y_train[:n]
    print(f"  N={n:>5d}: ", end="", flush=True)
    for name, clf in classifiers.items():
        clf_copy = clf.__class__(**clf.get_params())
        clf_copy.fit(X_sub, y_sub)
        acc = accuracy_score(y_test, clf_copy.predict(X_test))
        results[name].append(acc)
        print(f"{name}={acc:.4f}  ", end="", flush=True)
    print()

# plotar acurácia vs. tamanho de treino
plt.figure(figsize=(12, 7))
for name, accs in results.items():
    plt.plot(train_sizes, accs, marker="o", label=name)
plt.xlabel("Tamanho da base de treinamento")
plt.ylabel("Acurácia no teste")
plt.title("Desempenho dos classificadores vs. tamanho da base de treinamento")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("accuracy_vs_training_size.png", dpi=150)
plt.close()
print(" Salvo: accuracy_vs_training_size.png")

# Análise detalhada com poucos dados
small_sizes = [100, 200, 500, 1000]
small_results = {name: [] for name in classifiers}

print("\n=== Desempenho com poucos dados ===")
for n in small_sizes:
    X_sub, y_sub = X_train[:n], y_train[:n]
    for name, clf in classifiers.items():
        clf_copy = clf.__class__(**clf.get_params())
        clf_copy.fit(X_sub, y_sub)
        acc = accuracy_score(y_test, clf_copy.predict(X_test))
        small_results[name].append(acc)
    best = max(small_results, key=lambda k: small_results[k][-1])
    print(f"  N={n:>4d}: melhor = {best} ({small_results[best][-1]:.4f})")

# Gráfico: poucos dados
plt.figure(figsize=(10, 6))
for name, accs in small_results.items():
    plt.plot(small_sizes, accs, marker="s", label=name)
plt.xlabel("Tamanho da base de treinamento")
plt.ylabel("Acurácia no teste")
plt.title("Desempenho com poucos dados (< 1000 exemplos)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("accuracy_small_data.png", dpi=150)
plt.close()
print(" Salvo: accuracy_small_data.png")

# melhor classificador com todos os dados
print("\n=== Ranking com todos os dados (N=20000) ===")
full_accs = {name: results[name][-1] for name in classifiers}
for rank, (name, acc) in enumerate(sorted(full_accs.items(), key=lambda x: -x[1]), 1):
    print(f"  {rank}. {name}: {acc:.4f}")

# aqui testamos o tempo de predição de cada classificador treinado com todos os dados, para os 58k exemplos de teste
print("\n=== Tempo de predição nos 58k exemplos de teste ===")
pred_times = {}
trained_clfs = {}
for name, clf in classifiers.items():
    clf_copy = clf.__class__(**clf.get_params())
    clf_copy.fit(X_train, y_train)
    trained_clfs[name] = clf_copy
    # Medir tempo de predição (média de 3 execuções para reduzir ruído)
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        clf_copy.predict(X_test)
        times.append(time.perf_counter() - t0)
    pred_times[name] = np.mean(times)

for rank, (name, t) in enumerate(sorted(pred_times.items(), key=lambda x: x[1]), 1):
    print(f"  {rank}. {name}: {t:.4f}s")

# Gráfico: tempo de predição
names_sorted = sorted(pred_times, key=pred_times.get)
times_sorted = [pred_times[n] for n in names_sorted]
plt.figure(figsize=(10, 6))
bars = plt.barh(names_sorted, times_sorted, color=sns.color_palette("viridis", len(names_sorted)))
plt.xlabel("Tempo de predição (s)")
plt.title("Tempo para classificar 58.646 exemplos de teste")
for bar, t in zip(bars, times_sorted):
    plt.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
             f"{t:.4f}s", va="center")
plt.tight_layout()
plt.savefig("prediction_time.png", dpi=150)
plt.close()
print(" Salvo: prediction_time.png")

# mudanças nos hiperparâmetros
print("\n=== Impacto dos hipeparâmetros ===")

hyperparam_grids = {
    "KNN": ("n_neighbors", [1, 3, 5, 7, 11, 15, 21]),
    "Naïve Bayes": ("var_smoothing", [1e-12, 1e-9, 1e-6, 1e-3, 1e-1]),
    "LDA": ("solver", ["svd", "lsqr"]),
    "Logistic Regression": ("C", [0.001, 0.01, 0.1, 1, 10, 100]),
    "Decision Tree": ("max_depth", [3, 5, 10, 20, 50, None]),
    "SVM": ("C", [0.01, 0.1, 1, 10]),
}

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

for idx, (name, (param, values)) in enumerate(hyperparam_grids.items()):
    accs = []
    for val in values:
        clf = classifiers[name].__class__(**classifiers[name].get_params())
        clf.set_params(**{param: val})
        clf.fit(X_train, y_train)
        acc = accuracy_score(y_test, clf.predict(X_test))
        accs.append(acc)
        print(f"  {name} ({param}={val}): {acc:.4f}")

    ax = axes[idx]
    labels = [str(v) for v in values]
    ax.bar(labels, accs, color=sns.color_palette("muted", len(values)))
    ax.set_title(name)
    ax.set_xlabel(param)
    ax.set_ylabel("Acurácia")
    ax.set_ylim(min(accs) - 0.05, min(max(accs) + 0.02, 1.0))
    for j, acc in enumerate(accs):
        ax.text(j, acc + 0.003, f"{acc:.3f}", ha="center", fontsize=8)

plt.suptitle("Impacto dos hiperparâmetros no desempenho", fontsize=14)
plt.tight_layout()
plt.savefig("hyperparameter_impact.png", dpi=150)
plt.close()
print(" Salvo: hyperparameter_impact.png")

#gera matrizes de confusão para os classificadores treinados com
# todos os dados (N=20000) e salva em um arquivo PNG
print("\n=== Matrizes de confusão (N=20000) ===")

fig, axes = plt.subplots(2, 3, figsize=(20, 12))
axes = axes.flatten()
predictions = {}

for idx, (name, clf) in enumerate(trained_clfs.items()):
    y_pred = clf.predict(X_test)
    predictions[name] = y_pred
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=np.arange(10))
    disp.plot(ax=axes[idx], cmap="Blues", values_format="d", colorbar=False)
    axes[idx].set_title(name)

plt.suptitle("Matrizes de confusão — todos os classificadores (N=20000)", fontsize=14)
plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150)
plt.close()
print(" Salvo: confusion_matrices.png")

# análise comparativa de erros entre os classificadores treinados com todos os dados
print("\n=== Análise comparativa de erros ===")
errors = {}
for name, y_pred in predictions.items():
    err_mask = y_pred != y_test
    errors[name] = err_mask
    print(f"  {name}: {err_mask.sum()} erros ({err_mask.mean()*100:.2f}%)")

# Calcular sobreposição de erros entre pares de classificadores
clf_names = list(predictions.keys())
print("\n  Sobreposição de erros (% de erros em comum):")
overlap_matrix = np.zeros((len(clf_names), len(clf_names)))
for i, n1 in enumerate(clf_names):
    for j, n2 in enumerate(clf_names):
        common = (errors[n1] & errors[n2]).sum()
        total = max((errors[n1] | errors[n2]).sum(), 1)
        overlap_matrix[i, j] = common / total

plt.figure(figsize=(8, 6))
sns.heatmap(overlap_matrix, xticklabels=clf_names, yticklabels=clf_names,
            annot=True, fmt=".2f", cmap="YlOrRd")
plt.title("Sobreposição de erros entre classificadores (IoU)")
plt.tight_layout()
plt.savefig("error_overlap.png", dpi=150)
plt.close()
print(" Salvo: error_overlap.png")

print("fim")