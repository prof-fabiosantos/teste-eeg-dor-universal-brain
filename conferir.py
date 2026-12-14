"""Compara os resultados de uma nova execução com os publicados, em referencia/."""
import json
from pathlib import Path

H = Path(__file__).resolve().parent
TOL = 0.01  # 1 ponto percentual
ruins = 0


def ler(pasta, nome):
    with open(pasta / nome, encoding="utf-8") as f:
        return json.load(f)


for nome, campo in [("resultados.json", "acc"), ("sensibilidade.json", "acc"), ("alfa.json", "por_pessoa")]:
    novo, ref = ler(H, nome), ler(H / "referencia", nome)
    novo, ref = novo.get("R", novo), ref.get("R", ref)
    for k in ref:
        a, b = novo[k][campo], ref[k][campo]
        ok = abs(a - b) <= TOL
        ruins += not ok
        print(f"{'ok     ' if ok else 'DIFERE '} {nome:19s} {k:38s} {a:7.1%}  referência {b:7.1%}")
print("\nTudo dentro de 1 ponto percentual." if not ruins else f"\n{ruins} valores diferem em mais de 1 ponto percentual.")
