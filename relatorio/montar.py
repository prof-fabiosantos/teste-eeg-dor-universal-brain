"""Junta modelo.html, dados.json e os scripts em um único arquivo: teste-eeg-dor.html"""
import json
from pathlib import Path

R = Path(__file__).resolve().parent
H = R.parent


def js(o):
    return json.dumps(o, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


arquivos = [
    ("requirements.txt", "versões dos programas"),
    ("baixar_dados.py", "baixa as 26 gravações"),
    ("analise_completa.py", "modelo, controles e estatísticas"),
    ("sensibilidade.py", "versões mais fortes do método clássico e escolha do α"),
]
codigos = [(n, d, (H / n).read_text(encoding="utf-8")) for n, d in arquivos]
s = (R / "modelo.html").read_text(encoding="utf-8")
s = s.replace("/*DADOS*/", js(json.load(open(R / "dados.json")))).replace("/*CODIGOS*/", js(codigos))
(R / "teste-eeg-dor.html").write_text(s, encoding="utf-8")
print(len(s) // 1024, "KB")
