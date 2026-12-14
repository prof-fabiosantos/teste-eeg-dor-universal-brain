"""Extrai de cache/ os dados das figuras do relatório: relatorio/dados.json"""
import base64, io, json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, mne, numpy as np
H = Path(__file__).resolve().parents[1]; F = np.load(H / "cache" / "atributos.npz")
J = json.load(open(H / "resultados.json")); S = json.load(open(H / "sensibilidade.json"))
ch = [str(c) for c in F["_ch"]]; E = F["_erp"]; cz = ch.index("Cz"); ga = E.mean(0); t = np.arange(E.shape[3]) / 1024 - .2
info = mne.create_info(ch, 1024, "eeg"); info.set_montage("colin27_1005")
def png(fig):
    b = io.BytesIO(); fig.savefig(b, dpi=110, transparent=True); plt.close(fig); return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
topo = []
for ms in (100, 200, 260, 335, 500, 800):
    i = np.abs(t - ms / 1000).argmin(); fig = plt.figure(figsize=(1.7, 1.7)); ax = fig.add_axes([.02, .02, .96, .96])
    mne.viz.plot_topomap(ga[0, :, i-5:i+6].mean(1), info, axes=ax, show=False, vlim=(-8, 8), cmap="RdBu_r", contours=4, sensors=False); topo.append(dict(ms=ms, img=png(fig), cz=float(ga[0, cz, i])))
# projeção azimutal equidistante a partir da esfera ajustada às posições 3D
P = F["_xy"]; A = np.c_[2 * P, np.ones(len(P))]; c0 = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0][:3]
q = P - c0; th = np.arccos(q[:, 2] / np.linalg.norm(q, axis=1)); az = np.arctan2(q[:, 1], q[:, 0])
xy = np.c_[th * np.cos(az), th * np.sin(az)]; xy = xy / np.linalg.norm(xy, axis=1).max()
st = slice(None, None, 6); r = lambda a: np.round(a, 2).tolist()
se = E[:, :2, cz].std(0, ddof=1) / 26 ** .5
ex = F["_ex"]; a = int(119 * 128); b = int(150 * 128)
W = F["64|sinal"].reshape(-1, 64, 200); w0 = W[0]
from sklearn.model_selection import GroupKFold
k = F["_cond"] != 2; g = F["_sub"][k]; grupo = [0] * 26
for n, (_, te) in enumerate(GroupKFold(5).split(g, g, g)):
    for i in set(g[te].tolist()): grupo[i] = n
D = dict(grupo=grupo, ch=ch, xy=np.round(xy, 3).tolist(), t=r(t[st] * 1000), cz=r(ga[0, cz][st]), czr=r(ga[1, cz][st]), se=r(se[0][st]), ser=r(se[1][st]),
    ind=[r(E[i, 0, cz][st][::2]) for i in range(26)], topo=topo, ex=dict(t0=119, dt=2 / 128, v=r(ex[a:b:2])), janela=[r(w0[ch.index(c)][::2]) for c in ("Fz", "Cz", "Pz", "Oz")],
    R={k: {q: (np.round(v[q], 4).tolist()) for q in ("acc", "ci", "auc", "sens", "spec", "per", "folds", "sd_folds")} for k, v in J["R"].items()}, W=J["W"], S=S, n2=J["n2"], p2=J["p2"])
json.dump(D, open(H / "relatorio" / "dados.json", "w")); print(len(json.dumps(D)) // 1024, "KB")
print("pessoas com N2 negativo em Cz:", sum(E[i, 0, cz][(t > .15) & (t < .28)].min() < -2 for i in range(26)))
