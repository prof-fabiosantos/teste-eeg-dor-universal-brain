"""Análise completa e reprodutível do teste de EEG com laser doloroso (OpenNeuro ds005284).

Uso: python analise_completa.py      (depois de baixar os dados com baixar_dados.py)
Gera: resultados.json, predicoes.csv e cache/ (entradas e tokens por configuração)

Comparações, sempre em pessoas fora do treino (GroupKFold, 5 grupos):
  sinal            ridge sobre o sinal preparado pelo processador do modelo (64 x 200)
  ERP clássico     referência média, 1-30 Hz, linha de base, médias de 50 ms, LDA com shrinkage
  UBM tiny / base  ridge sobre os tokens do codificador congelado
  pesos embaralhados  o mesmo codificador com os pesos de cada tensor permutados (3 sementes)
Controle negativo: repouso (-2 a -1 s) contra repouso (-3 a -2 s); o esperado é 50%.
"""
import copy, csv, json, platform, time
from pathlib import Path

import mne, numpy as np, scipy, sklearn, torch
from scipy.stats import wilcoxon
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import RidgeClassifierCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from universal_brain import load_encoder, load_processor

HERE = Path(__file__).resolve().parent
ROOT = HERE / "dados_dor" / "ds005284"
CACHE = HERE / "cache"; CACHE.mkdir(exist_ok=True)
REV = {"tiny": "ff11aae548ba58e318f041e2aed581ee69f85383",
       "base": "dacd78fe5461a94a094c3fbba84858eff74de3a7"}  # versões dos pesos no Hugging Face
FAIXA = ["AF7", "AF8", "TP7", "TP8"]
OFFSETS = {"dor": 0.0, "repouso": -2.0, "repouso2": -3.0}  # s em relação ao laser
T0 = time.time()
mne.set_log_level("ERROR")
log = lambda m: print(f"[{time.time()-T0:5.0f}s] {m}", flush=True)


def tsv(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def load_raw(sub):
    base = ROOT / sub / f"{sub}_task-26ByBiosemi_"
    raw = mne.io.read_raw_bdf(f"{base}eeg.bdf", preload=True)
    names = [r["name"] for r in tsv(f"{base}channels.tsv")]
    eeg = [c for c in raw.ch_names if c[0] in "AB" and c[1:].isdigit()][: len(names)]
    assert len(eeg) == len(names) == 64, (sub, len(eeg), len(names))
    raw.pick(eeg)
    montage = mne.channels.make_standard_montage("standard_1005")
    canon = {n.upper(): n for n in montage.ch_names}; canon["LZ"] = "Iz"
    raw.rename_channels(dict(zip(eeg, [canon[n.upper()] for n in names])))
    raw.set_montage(montage)
    on = np.array([float(e["onset"]) for e in tsv(f"{base}events.tsv") if e["value"].strip() == "condition 54"])
    return raw, on


def shuffled(encoder, seed):
    g = torch.Generator().manual_seed(seed); enc = copy.deepcopy(encoder)
    with torch.no_grad():
        for p in enc.parameters():
            f = p.flatten(); p.copy_(f[torch.randperm(f.numel(), generator=g)].view_as(p))
    return enc


subs = [r["participant_id"] for r in tsv(ROOT / "participants.tsv")]
conds = list(OFFSETS)
cache = CACHE / "atributos.npz"
if cache.exists():
    F = dict(np.load(cache)); log("cache lido")
else:
    F = {}
    add = lambda k, v: F.setdefault(k, []).append(v.astype(np.float32))
    procs = {s: load_processor(s, device="eeg", revision=REV[s]) for s in REV}
    encs = {s: load_encoder(s, device="eeg", revision=REV[s]).eval() for s in REV}
    rnd = {f"embaralhado{k}": shuffled(encs["tiny"], k) for k in range(3)}
    for i, sub in enumerate(subs):
        raw, on = load_raw(sub)
        starts = [t + OFFSETS[c] for c in conds for t in on]
        if i == 0: F["_xy"] = np.array([raw.get_montage().get_positions()["ch_pos"][c] for c in raw.ch_names]); F["_ch"] = np.array(raw.ch_names)
        F.setdefault("_sub", []).append(np.full(len(starts), i))
        F.setdefault("_cond", []).append(np.repeat(np.arange(3), len(on)))
        F.setdefault("_trial", []).append(np.tile(np.arange(len(on)), 3))
        for m, pick in {"64": None, "4": FAIXA}.items():
            r = raw.copy().pick(pick) if pick else raw
            for s in REV:
                inp = procs[s](r, starts=starts, duration=1.0)
                if s == "tiny": add(f"{m}|sinal", inp["x"].flatten(1).numpy())
                with torch.no_grad():
                    add(f"{m}|UBM {s}", encs[s](**inp).flatten(1).numpy())
                    if s == "tiny":
                        for k, e in rnd.items(): add(f"{m}|{k}", e(**inp).flatten(1).numpy())
            # ERP clássico, em microvolts: 1-30 Hz, referência média dos canais disponíveis
            q = r.copy().set_eeg_reference("average").filter(1, 30)
            if q.info["sfreq"] != 1024: q.resample(1024)  # sub-018 foi gravado a 2048 Hz
            sf = q.info["sfreq"]; d = q.get_data() * 1e6
            w = np.stack([d[:, int(round((t - .2) * sf)):][:, : int(round(1.2 * sf))] for t in starts])
            nb = int(round(.2 * sf)); w = w - w[:, :, :nb].mean(2, keepdims=True)
            add(f"{m}|ERP", np.stack([a.mean(2) for a in np.array_split(w[:, :, nb:], 20, axis=2)], 2).reshape(len(w), -1))
            if not pick: F.setdefault("_erp", []).append(np.stack([w[F["_cond"][-1] == c].mean(0) for c in range(3)]))
            if i == 0 and not pick: F["_ex"] = q.copy().pick("Cz").resample(128).get_data()[0] * 1e6
        log(f"{sub} ok, {len(on)} pulsos")
    F = {k: v if isinstance(v, np.ndarray) else (np.stack(v) if k == "_erp" else np.concatenate(v)) for k, v in F.items()}
    np.savez(cache, **F)

sub_i, cond = F["_sub"], F["_cond"]
def evaluate(X, pos, neg, kind):
    keep = (cond == pos) | (cond == neg); X = X[keep].astype(np.float64); y = (cond[keep] == pos).astype(int); g = sub_i[keep]
    score = np.zeros(len(y)); folds = []
    for tr, te in GroupKFold(5).split(X, y, g):
        clf = (make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")) if kind == "lda"
               else make_pipeline(StandardScaler(), RidgeClassifierCV(alphas=np.logspace(0, 6, 7))))
        score[te] = clf.fit(X[tr], y[tr]).decision_function(X[te]); folds.append(float(((score[te] > 0) == y[te]).mean()))
    ok = (score > 0) == y
    per = np.array([ok[g == i].mean() for i in range(len(subs))])
    rng = np.random.default_rng(0); boot = per[rng.integers(0, len(per), (10000, len(per)))].mean(1)
    return dict(acc=float(per.mean()), sd_folds=float(np.std(folds)), folds=folds, ci=np.percentile(boot, [2.5, 97.5]).tolist(),
                auc=float(roc_auc_score(y, score)), sens=float(ok[y == 1].mean()), spec=float(ok[y == 0].mean()), per=per.tolist()), score, y, g, keep

R, pred = {}, {}
for m in ("64", "4"):
    for k in [c.split("|")[1] for c in F if c.startswith(m + "|")]:
        r, score, y, g, keep = evaluate(F[f"{m}|{k}"], 0, 1, "lda" if k == "ERP" else "ridge")
        R[f"{m}|{k}"] = r; pred[f"{m}|{k}"] = score
        log(f"{m} {k}: {r['acc']:.3f} IC{np.round(r['ci'],3)} AUC {r['auc']:.3f} sens {r['sens']:.3f} esp {r['spec']:.3f}")
    for k in ("sinal", "ERP", "UBM base"):
        r = evaluate(F[f"{m}|{k}"], 1, 2, "lda" if k == "ERP" else "ridge")[0]; R[f"{m}|{k}|neg"] = r
        log(f"{m} {k} CONTROLE NEGATIVO: {r['acc']:.3f} IC{np.round(r['ci'],3)}")
W = {}
for m in ("64", "4"):
    for a, b in [("UBM base", "sinal"), ("UBM base", "ERP"), ("UBM tiny", "ERP"), ("UBM base", "UBM tiny"), ("UBM tiny", "embaralhado0")]:
        d = np.array(R[f"{m}|{a}"]["per"]) - np.array(R[f"{m}|{b}"]["per"]); t = wilcoxon(d, zero_method="zsplit")
        W[f"{m}|{a} - {b}"] = dict(diff=float(d.mean()), p=float(t.pvalue), wins=int((d > 0).sum()), ties=int((d == 0).sum())); log((m, a, b, W[f"{m}|{a} - {b}"]))
erp = F["_erp"]; ga = erp.mean(0); sf = 1024; t = np.arange(ga.shape[2]) / sf - .2; cz = list(F["_ch"]).index("Cz")
a = (t > .1) & (t < .3); b = (t > .25) & (t < .6)
n2 = int(np.where(a)[0][ga[0, cz][a].argmin()]); p2 = int(np.where(b)[0][ga[0, cz][b].argmax()])
log(f"N2 {t[n2]*1e3:.0f} ms {ga[0,cz,n2]:.1f} uV; P2 {t[p2]*1e3:.0f} ms {ga[0,cz,p2]:.1f} uV")
json.dump(dict(R=R, W=W, n2=[float(t[n2]), float(ga[0, cz, n2])], p2=[float(t[p2]), float(ga[0, cz, p2])],
    versoes=dict(python=platform.python_version(), torch=torch.__version__, mne=mne.__version__, sklearn=sklearn.__version__, numpy=np.__version__, scipy=scipy.__version__), revisoes=REV),
    open(HERE / "resultados.json", "w"), indent=1)
keep = cond != 2
with open(HERE / "predicoes.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["participante", "pulso", "dor"] + list(pred))
    for j, i in enumerate(np.where(keep)[0]): w.writerow([subs[sub_i[i]], F["_trial"][i] + 1, int(cond[i] == 0)] + [round(float(pred[k][j]), 5) for k in pred])
log("fim")
