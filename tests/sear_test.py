import numpy as np

from si.data.dataset import Dataset
from si.metrics.accuracy import accuracy
from si.models.knn_classifier import KNNClassifier
from si.model_selection.grid_search import grid_search_cv
from si.model_selection.randomized_search import randomized_search_cv, log_uniform

# dataset: ponto dentro/fora de um circulo
rng = np.random.default_rng(42)
X = rng.uniform(-2, 2, size=(150, 2))
y = (X[:, 0] ** 2 + X[:, 1] ** 2 < 1.5).astype(float)
ds = Dataset(X, y, features=["x1", "x2"], label="inside")

# builder que conta quantos modelos foram criados
created = []
def build_knn(k):
    created.append(k)
    return KNNClassifier(k=k)


print("=== grid_search_cv ===")
grid = {"k": [1, 3, 5, 9, 15]}
res = grid_search_cv(KNNClassifier(), ds, grid, cv=5, seed=1)
for h, s in zip(res["hyperparameters"], res["scores"]):
    print(h, round(s, 3))
print("melhor:", res["best_hyperparameters"], round(res["best_score"], 3))

assert len(res["hyperparameters"]) == len(res["scores"]) == 5
assert all(0 <= s <= 1 for s in res["scores"])
assert res["best_score"] == max(res["scores"])
assert res["best_hyperparameters"] == res["hyperparameters"][int(np.argmax(res["scores"]))]
print("OK estrutura do resultado")

# mesma seed -> mesmos resultados; seed diferente -> folds diferentes
res_b = grid_search_cv(KNNClassifier(), ds, grid, cv=5, seed=1)
assert res["scores"] == res_b["scores"]
res_c = grid_search_cv(KNNClassifier(), ds, grid, cv=5, seed=2)
assert res["scores"] != res_c["scores"]
print("OK reprodutibilidade (seed)")

# modelo (copiado) vs funcao construtora -> mesmos scores
created.clear()
res_builder = grid_search_cv(build_knn, ds, grid, cv=5, seed=1)
assert res_builder["scores"] == res["scores"]
print("OK modelo e builder dao o mesmo resultado")

# um modelo novo por fold: configuracoes x cv
assert len(created) == 5 * 5, len(created)
print("OK modelos treinados:", len(created), "(= 5 configs x 5 folds)")

# o modelo original nao e alterado (deepcopy)
base = KNNClassifier(k=7)
grid_search_cv(base, ds, grid, cv=5, seed=1)
assert base.k == 7 and base.dataset is None
print("OK o modelo original nao e modificado")

# grelha com 2 hiperparametros: produto cartesiano
created.clear()
res2 = grid_search_cv(lambda k, junk: build_knn(k), ds, {"k": [1, 3], "junk": [0, 1, 2]}, cv=3, seed=1)
assert len(res2["hyperparameters"]) == 6 and len(created) == 6 * 3
print("OK produto cartesiano:", len(res2["hyperparameters"]), "configuracoes")

# scoring personalizado
res_acc = grid_search_cv(KNNClassifier(), ds, grid, scoring=accuracy, cv=5, seed=1)
assert res_acc["scores"] == res["scores"]
print("OK scoring=accuracy igual a model.score")


print("\n=== log_uniform ===")
sampler = log_uniform(1e-4, 1e-1)
samples = np.array([sampler(np.random.default_rng(i)) for i in range(5000)])
assert samples.min() >= 1e-4 and samples.max() <= 1e-1
frac_small = np.mean(samples < 1e-2)
print("amostras < 0.01:", round(frac_small, 2), "(esperado ~0.67 em escala log; ~0.10 se fosse uniforme)")
assert 0.6 < frac_small < 0.73
print("OK log_uniform")


print("\n=== randomized_search_cv ===")
created.clear()
dists = {"k": [1, 3, 5, 7, 9], "junk": log_uniform(1e-4, 1e-1)}
res_r = randomized_search_cv(lambda k, junk: build_knn(k), ds, dists, scoring=accuracy, cv=3, n_iter=8, seed=0)
for h, s in zip(res_r["hyperparameters"], res_r["scores"]):
    print({"k": h["k"], "junk": round(h["junk"], 5)}, round(s, 3))
print("melhor:", res_r["best_hyperparameters"]["k"], round(res_r["best_score"], 3))

assert len(res_r["hyperparameters"]) == 8 and len(created) == 8 * 3
assert all(h["k"] in [1, 3, 5, 7, 9] for h in res_r["hyperparameters"])
assert all(1e-4 <= h["junk"] <= 1e-1 for h in res_r["hyperparameters"])
assert res_r["best_score"] == max(res_r["scores"])
print("OK n_iter, valores da lista e do sampler dentro dos limites,", len(created), "modelos")

res_r2 = randomized_search_cv(lambda k, junk: build_knn(k), ds, dists, scoring=accuracy, cv=3, n_iter=8, seed=0)
assert res_r["hyperparameters"] == res_r2["hyperparameters"] and res_r["scores"] == res_r2["scores"]
res_r3 = randomized_search_cv(lambda k, junk: build_knn(k), ds, dists, scoring=accuracy, cv=3, n_iter=8, seed=5)
assert res_r["hyperparameters"] != res_r3["hyperparameters"]
print("OK reprodutibilidade (seed)")

print("\nTodos os testes passaram.")