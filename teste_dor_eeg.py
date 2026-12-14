"""Teste: o Universal Brain Model distingue 1 s de EEG logo após um laser doloroso
de 1 s de EEG em repouso, em pessoas que o classificador nunca viu?

Dados: OpenNeuro ds005284 (CC0), 26 adultos saudáveis, 16 pulsos de laser doloroso
cada (intensidade calibrada para nota ~7 de 10), EEG Biosemi de 64 canais.

Janelas:
  dor     = 0 a 1 s depois do laser
  repouso = 2 a 1 s antes do laser (olhando uma cruz, esperando o próximo pulso)

Avaliação: validação cruzada por pessoa (GroupKFold, 5 grupos): o classificador é
treinado em ~21 pessoas e testado em ~5 outras, como seria com uma criança nova.
Duas montagens: 64 canais (touca de laboratório) e 4 canais (AF7, AF8, TP7, TP8,
parecido com uma faixa de cabeça de consumo).
"""

import csv
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import torch
from sklearn.linear_model import RidgeClassifierCV
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from universal_brain import load_encoder, load_processor

ROOT = Path(__file__).parent / "dados_dor" / "ds005284"
SIZES = sys.argv[1:] or ["tiny", "base"]
MONTAGES = {"64 canais": None, "4 canais (faixa)": ["AF7", "AF8", "TP7", "TP8"]}
T0 = time.time()
mne.set_log_level("ERROR")


def log(msg):
    print(f"[{time.time() - T0:5.0f}s] {msg}", flush=True)


def read_tsv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def load_raw(sub):
    folder = ROOT / sub
    raw = mne.io.read_raw_bdf(folder / f"{sub}_task-26ByBiosemi_eeg.bdf", preload=True)
    names = [r["name"] for r in read_tsv(folder / f"{sub}_task-26ByBiosemi_channels.tsv")]
    eeg = [c for c in raw.ch_names if c[0] in "AB" and c[1:].isdigit()][: len(names)]
    raw.pick(eeg)
    montage = mne.channels.make_standard_montage("standard_1005")
    canon = {n.upper(): n for n in montage.ch_names}
    canon["LZ"] = "Iz"
    raw.rename_channels(dict(zip(eeg, [canon.get(n.upper(), n) for n in names])))
    raw.set_channel_types({c: "eeg" for c in raw.ch_names})
    raw.set_montage(montage, match_case=False, on_missing="warn")
    events = read_tsv(folder / f"{sub}_task-26ByBiosemi_events.tsv")
    onsets = [float(e["onset"]) for e in events if e["value"].strip() == "condition 54"]
    return raw, np.array(onsets)


subjects = [r["participant_id"] for r in read_tsv(ROOT / "participants.tsv")]
subjects = [s for s in subjects if (ROOT / s / f"{s}_task-26ByBiosemi_eeg.bdf").exists()]
log(f"{len(subjects)} pessoas")

results = {}  # (montagem, entrada) -> acurácias por grupo
evoked = {}
for mname, picks in MONTAGES.items():
    feats = {}
    labels, groups = [], []
    for size in SIZES:
        processor = load_processor(size, device="eeg")
        encoder = load_encoder(size, device="eeg").eval()
        sig_all, tok_all = [], []
        for si, sub in enumerate(subjects):
            raw, onsets = load_raw(sub)
            if picks:
                raw.pick(picks)
            onsets = onsets[(onsets - 2.0 >= 0) & (onsets + 1.0 < raw.times[-1])]
            starts = list(onsets) + list(onsets - 2.0)
            y = [1] * len(onsets) + [0] * len(onsets)
            inputs = processor(raw, starts=starts, duration=1.0)
            with torch.no_grad():
                tokens = encoder(**inputs)
            sig_all.append(inputs["x"].flatten(1).numpy())
            tok_all.append(tokens.flatten(1).numpy())
            if size == SIZES[0]:
                labels += y
                groups += [si] * len(y)
                if picks is None:
                    cz = raw.ch_names.index("Cz")
                    x = inputs["x"][:, cz].numpy()
                    y_ = np.array(y)
                    evoked.setdefault("dor", []).append(x[y_ == 1].mean(0))
                    evoked.setdefault("repouso", []).append(x[y_ == 0].mean(0))
        if size == SIZES[0]:
            feats["sinal bruto"] = np.concatenate(sig_all)
        feats[f"UBM {size}"] = np.concatenate(tok_all)
        log(f"{mname}: {size} codificado, {feats[f'UBM {size}'].shape}")

    y = np.array(labels)
    g = np.array(groups)
    for name, X in feats.items():
        accs = []
        for train, test in GroupKFold(5).split(X, y, g):
            clf = make_pipeline(StandardScaler(), RidgeClassifierCV(alphas=np.logspace(0, 6, 7)))
            clf.fit(X[train], y[train])
            accs.append(balanced_accuracy_score(y[test], clf.predict(X[test])))
        results[mname, name] = np.array(accs)
        log(f"{mname} | {name}: {np.mean(accs):.1%} ± {np.std(accs):.1%}  (n={len(y)} janelas)")

print("\nRESULTADOS (acurácia balanceada em pessoas novas; acaso = 50%)")
for (m, n), a in results.items():
    print(f"  {m:18s} {n:12s} {a.mean():.1%} ± {a.std():.1%}")

# figura
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
ax = axes[0]
names = list(dict.fromkeys(n for _, n in results))
colors = ["#999", "#b59ae6", "#6e3ece", "#3d1f80"][: len(names)]
w = 0.8 / len(names)
for i, (n, c) in enumerate(zip(names, colors)):
    for m, mname in enumerate(MONTAGES):
        a = results[mname, n]
        xb = m + (i - (len(names) - 1) / 2) * w
        ax.bar(xb, 100 * a.mean(), w, color=c, label=n if m == 0 else None)
        ax.errorbar(xb, 100 * a.mean(), 100 * a.std(), fmt="none", ecolor="0.2", capsize=3)
        ax.text(xb, 5, f"{100 * a.mean():.0f}%", ha="center", color="white", fontsize=9)
ax.axhline(50, color="0.3", ls="--", lw=1)
ax.set_xticks(range(len(MONTAGES)), list(MONTAGES))
ax.set_ylim(0, 110)
ax.set_ylabel("acurácia balanceada (%)\nem pessoas novas")
ax.set_title("Laser doloroso × repouso, 1 s de EEG (acaso: tracejado)")
ax.legend(frameon=False, ncols=len(names), loc="upper center", fontsize=8)
ax.spines[["top", "right"]].set_visible(False)

ax = axes[1]
t = np.arange(len(evoked["dor"][0])) / 200
for k, c in [("repouso", "#999"), ("dor", "#c0392b")]:
    m = np.mean(evoked[k], 0)
    ax.plot(t * 1000, m, color=c, label=k)
ax.set_xlabel("ms (0 = início da janela)")
ax.set_title("Média em Cz, 26 pessoas")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(Path(__file__).parent / "resultado_dor_eeg.png", dpi=130)
log("figura salva")
