# Teste do Universal Brain Model com EEG de estímulo doloroso

**Autor:** Prof. Fabio Santos · Dezembro de 2026

Este repositório contém tudo o que é preciso para entender e reproduzir um teste do [Universal Brain Model](https://github.com/facebookresearch/universal-brain), da Meta, com EEG de dor experimental. A pergunta foi:

> A partir de 1 segundo de EEG, dá para saber se uma pessoa acabou de receber um pulso de laser doloroso ou se estava em repouso, quando o classificador nunca viu essa pessoa?

**Relatório completo e ilustrado:** [prof-fabiosantos.github.io/teste-eeg-dor-universal-brain](https://prof-fabiosantos.github.io/teste-eeg-dor-universal-brain/)

![Primeiro teste: acerto por método e resposta média em Cz](resultado_dor_eeg.png)

*Figura do primeiro teste. Os valores finais estão na tabela abaixo.*

## Resultados

Acerto em pessoas fora do treino. O acaso é 50%.

| Entrada do classificador | 64 canais (IC 95%) | 4 canais (IC 95%) |
|---|---|---|
| **Universal Brain Model, base** | **84,0%** (79,1 a 88,2) | **69,7%** (66,5 a 72,8) |
| Universal Brain Model, tiny | 82,6% (78,1 a 86,7) | 67,1% (62,9 a 71,2) |
| Método clássico, melhor de quatro versões | 75,2% (69,4 a 80,8) | 55,2% (51,7 a 58,9) |
| Sinal sem modelo | 68,3% (63,3 a 73,0) | 64,7% (60,0 a 69,4) |
| Modelo tiny com pesos embaralhados, média de 3 sementes | 67,6% | 59,3% |
| Controle: repouso contra repouso, modelo base | 55,0% (52,6 a 57,6) | 53,5% (51,0 a 56,1) |

Com 64 canais, o modelo base superou o método clássico em 8,8 pontos (Wilcoxon pareado, p = 0,004). Com 4 canais, a vantagem sobre o sinal sem modelo não é estatisticamente clara (p = 0,058).

## O que este teste não mostra

- **Não mede dor.** Não havia estímulo intenso e indolor para comparação, e a resposta cerebral ao laser também reflete surpresa e atenção.
- **Não vale para crianças, pessoas autistas, dor contínua ou uso clínico.** Os participantes são 26 adultos jovens e saudáveis.
- **O controle negativo ficou um pouco acima de 50%.** Uma pequena parte do acerto pode não vir do laser.
- **Não houve revisão por pares nem pré-registro.** Os controles foram acrescentados depois do primeiro resultado.

O relatório discute esses e outros limites.

## Como reproduzir

É preciso ter Python 3.12 e cerca de 5 GB livres. Não é necessária placa de vídeo. A análise levou cerca de 12 minutos em um computador com 16 GB de memória.

```bash
git clone https://github.com/prof-fabiosantos/teste-eeg-dor-universal-brain.git
cd teste-eeg-dor-universal-brain
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux e macOS: source .venv/bin/activate
pip install -r requirements.txt

python baixar_dados.py        # 26 gravações do OpenNeuro, cerca de 1,7 GB, sem cadastro
python analise_completa.py    # modelo, controles e estatísticas
python sensibilidade.py       # versões do método clássico e escolha do alfa
python conferir.py            # compara o que você obteve com os resultados publicados

# opcional: refaz as figuras e o relatório
python relatorio/figuras.py
python relatorio/montar.py
```

Os scripts gravam os resultados por cima dos arquivos `.json` e `.csv` deste repositório. A cópia de referência usada por `conferir.py` fica em `referencia/`. Em outro computador, pequenas diferenças numéricas são possíveis.

Se quiser refazer a análise desde o início, apague a pasta `cache/` criada na primeira execução.

## Método em resumo

1. **Janelas.** 1 s após cada laser (0 a 1 s) e 1 s de repouso (−2 a −1 s). São 16 pulsos por pessoa e 832 janelas no total.
2. **Preparo.** Feito pelo processador oficial do modelo: 0,1 a 75 Hz, corte em 50 e 60 Hz, 200 Hz e escala robusta por canal.
3. **Embeddings.** O codificador congelado devolve 128 vetores por janela com 64 canais, de 768 números no modelo base e de 192 no tiny.
4. **Classificador.** Ridge linear (`RidgeClassifierCV`), treinado só com as pessoas do grupo de treino.
5. **Avaliação.** `GroupKFold` com 5 grupos, sem pessoas em comum entre treino e teste.

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `baixar_dados.py` | Baixa as gravações do OpenNeuro |
| `dados_sha256.txt` | Soma de verificação das 26 gravações usadas |
| `analise_completa.py` | Análise principal, controles e intervalos de confiança |
| `sensibilidade.py` | Método clássico em quatro versões e escolha do α por pessoa |
| `conferir.py` | Compara uma nova execução com a referência |
| `resultados.json`, `sensibilidade.json`, `alfa.json` | Resultados por método e por participante |
| `predicoes.csv` | Valor de decisão de cada janela em cada método |
| `log_completo.txt` | Registro da execução da análise principal |
| `teste_dor_eeg.py`, `resultado_dor_eeg.png` | Primeiro teste, mais simples, mantido como histórico |
| `relatorio/` | Relatório em HTML, dados das figuras e scripts que o montam |

## Dados e modelo

Este repositório **não** redistribui as gravações nem os pesos do modelo. Os scripts baixam ambos das fontes oficiais.

| Item | Fonte | Licença |
|---|---|---|
| EEG com laser doloroso | [OpenNeuro ds005284, v1.0.0](https://openneuro.org/datasets/ds005284/versions/1.0.0) | CC0 |
| Código do modelo | [facebookresearch/universal-brain](https://github.com/facebookresearch/universal-brain), pacote 0.1.1 | MIT |
| Pesos tiny | [facebook/universal-brain-tiny](https://huggingface.co/facebook/universal-brain-tiny), revisão `ff11aae548ba58e318f041e2aed581ee69f85383` | CC BY-NC 4.0 |
| Pesos base | [facebook/universal-brain-base](https://huggingface.co/facebook/universal-brain-base), revisão `dacd78fe5461a94a094c3fbba84858eff74de3a7` | CC BY-NC 4.0 |

Nós não coletamos dados. O consentimento dos participantes e a aprovação ética estão descritos nos artigos 1 e 3.

## Licença

- **Código** (`.py`, `requirements.txt`): [MIT](LICENSE).
- **Relatório, textos, figuras e resultados** (`relatorio/*.html`, `relatorio/dados.json`, `README.md`, `.json`, `.csv`, `.png`): [CC BY 4.0](LICENSE-CC-BY-4.0.txt). Pode reutilizar e adaptar, desde que cite o autor.

Essas licenças não alcançam as gravações nem o modelo, que seguem as licenças da tabela acima. Os pesos do modelo são só para uso não comercial.

## Referências

1. Zhao X, Zhou J, Zhang L, Zhuang Y, Duan H, Wei S, et al. A comprehensive EEG dataset of laser-evoked potentials for pain research. Sci Data. 2025;12:1536. [doi:10.1038/s41597-025-05900-1](https://doi.org/10.1038/s41597-025-05900-1)
2. Zhao X, Zhou J, Zhang L, Duan H, Wei S, Bi Y, et al. 26 By Biosemi [conjunto de dados]. Versão 1.0.0. OpenNeuro; 2024. [doi:10.18112/openneuro.ds005284.v1.0.0](https://doi.org/10.18112/openneuro.ds005284.v1.0.0)
3. Lu X, Thompson WF, Zhang L, Hu L. Music reduces pain unpleasantness: evidence from an EEG study. J Pain Res. 2019;12:3331-42. [doi:10.2147/JPR.S212080](https://doi.org/10.2147/JPR.S212080)
4. Banville H, d'Ascoli S, Dahan S, Gadonneix J, Aristimunha B, Benchetrit Y, et al. Universal Brain Model: a unified architecture to scale with human brain activity. 2026. [github.com/facebookresearch/universal-brain](https://github.com/facebookresearch/universal-brain)

A lista completa está no relatório. Ao usar este trabalho, cite também os autores dos dados e do modelo.

## Como foi feito

A análise, o código e o relatório foram feitos com auxílio do Claude, da Anthropic. O trabalho não tem vínculo com a Meta nem com os autores dos dados. Dúvidas, erros encontrados e relatos de reprodução podem ser registrados na aba **Issues**.
