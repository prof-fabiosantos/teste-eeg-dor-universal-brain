"""Versões mais fortes do método clássico, com as mesmas pessoas e grupos. Lê cache/atributos.npz.
Gera sensibilidade.json."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import RidgeClassifierCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

H = Path(__file__).resolve().parent
F = np.load(H / "cache" / "atributos.npz"); R = json.load(open(H / "resultados.json"))["R"]
c, s = F["_cond"], F["_sub"]; k = c != 2; y = (c[k] == 0).astype(int); g = s[k]; out = {}


def per_channel(X, n):  # cada canal dividido pelo desvio típico daquela pessoa (sem usar rótulos)
    X = X.reshape(len(X), n, -1).copy()
    for i in np.unique(g):
        j = g == i; X[j] /= X[j].std(axis=(0, 2), keepdims=True) + 1e-9
    return X.reshape(len(X), -1)


for m, n in (("64", 64), ("4", 4)):
    E = F[f"{m}|ERP"][k].astype(float)
    for nome, X in {"ERP": E, "ERP normalizado por pessoa": per_channel(E, n)}.items():
        for cn, mk in {"LDA": lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"), "ridge": lambda: RidgeClassifierCV(alphas=np.logspace(0, 6, 7))}.items():
            ok = np.zeros(len(y), bool)
            for tr, te in GroupKFold(5).split(X, y, g):
                ok[te] = make_pipeline(StandardScaler(), mk()).fit(X[tr], y[tr]).predict(X[te]) == y[te]
            p = np.array([ok[g == i].mean() for i in range(26)]); d = np.array(R[f"{m}|UBM base"]["per"]) - p
            b = p[np.random.default_rng(0).integers(0, 26, (10000, 26))].mean(1)
            out[f"{m}|{nome}|{cn}"] = dict(acc=p.mean(), ci=np.percentile(b, [2.5, 97.5]).tolist(), diff=d.mean(), p=float(wilcoxon(d, zero_method="zsplit").pvalue), per=p.tolist())
            print(m, nome, cn, round(p.mean(), 3), np.round(out[f"{m}|{nome}|{cn}"]["ci"], 3), "UBM base -", round(d.mean(), 3), "p", round(out[f"{m}|{nome}|{cn}"]["p"], 5))
json.dump(out, open(H / "sensibilidade.json", "w"), indent=1)

# Escolha do alfa do ridge: deixando de fora uma janela por vez (como na análise principal)
# ou grupos de pessoas (5 grupos internos, só com o treino). Conta feita pelo kernel linear.
AL = np.logspace(0, 6, 7); t = 2.0 * y - 1; alfa = {}


def ridge(K, tr, te, a):  # ridge linear com intercepto, na forma dual
    Kt = K[np.ix_(tr, tr)]; m = Kt.mean(0); C = Kt - m - m[:, None] + Kt.mean()
    Q = K[np.ix_(te, tr)]; Q = Q - Q.mean(1, keepdims=True) - m + Kt.mean()
    b = t[tr].mean(); return Q @ np.linalg.solve(C + a * np.eye(len(tr)), t[tr] - b) + b


for m, nome in [(m, n) for m in ("64", "4") for n in ("UBM base", "UBM tiny", "sinal")]:
    X = F[f"{m}|{nome}"][k].astype(float); oj, op = np.zeros(len(y), bool), np.zeros(len(y), bool); aj, ap = [], []
    for tr, te in GroupKFold(5).split(X, y, g):
        sc = StandardScaler().fit(X[tr]); Z = sc.transform(X); K = Z @ Z.T
        a = float(RidgeClassifierCV(alphas=AL).fit(Z[tr], y[tr]).alpha_); aj.append(a); oj[te] = (ridge(K, tr, te, a) > 0) == y[te]
        nota = [np.mean(np.concatenate([(ridge(K, tr[i], tr[j], a) > 0) == y[tr[j]] for i, j in GroupKFold(5).split(tr, y[tr], g[tr])])) for a in AL]
        a = float(AL[int(np.argmax(nota))]); ap.append(a); op[te] = (ridge(K, tr, te, a) > 0) == y[te]
    ac = lambda o: float(np.mean([o[g == i].mean() for i in range(26)]))
    alfa[f"{m}|{nome}"] = dict(por_janela=ac(oj), por_pessoa=ac(op), alfas_janela=aj, alfas_pessoa=ap)
    print("alfa", m, nome, f"principal {R[f'{m}|{nome}']['acc']:.4f} | por janela {ac(oj):.4f} {aj} | por pessoa {ac(op):.4f} {ap}", flush=True)
json.dump(alfa, open(H / "alfa.json", "w"), indent=1)
