# Experiment 02 – Fine-tuning DeBERTa-v3-base

## 1. Cieľ experimentu

Cieľom druhého experimentu bolo otestovať možnosti modelu **DeBERTa-v3-base** pri klasifikácii textov obsahujúcich hate speech.

Na rozdiel od prvého experimentu, v ktorom bola použitá už predtrénovaná klasifikačná verzia modelu RoBERTa bez dodatočného učenia, v tomto experimente bol model DeBERTa-v3-base dodatočne trénovaný (fine-tuning) na datasete HateBenchSet.

Úlohou modelu bolo klasifikovať texty do dvoch kategórií:

- `0 – Non-Hate`
- `1 – Hate`

## 2. Použitý dataset

**Dataset:** [TrustAIRLab/HateBenchSet](https://huggingface.co/datasets/TrustAIRLab/HateBenchSet)

Pre experiment bola vytvorená vyvážená vzorka obsahujúca 1 000 textových záznamov:

| Kategória | Počet |
|---|---:|
| Non-Hate | 500 |
| Hate | 500 |
| **Spolu** | **1 000** |

Pred spracovaním boli odstránené neplatné a prázdne záznamy a duplicitné texty.

Pri rozdeľovaní datasetu sa použil identifikátor `pid`, aby sa záznamy s rovnakým identifikátorom nedostali do rôznych dátových množín.

## 3. Rozdelenie dát

Dataset bol rozdelený na tri časti:

| Časť | Počet záznamov | Podiel |
|---|---:|---:|
| Train | 711 | 71,1 % |
| Validation | 149 | 14,9 % |
| Test | 140 | 14,0 % |
| **Spolu** | **1 000** | **100 %** |

Rozdelenie bolo realizované pomocou `GroupShuffleSplit` s náhodným seed hodnotou 42.

Kontrola prekrytia identifikátorov `pid` medzi jednotlivými množinami bola úspešná.

## 4. Použitý model

**Model:** [microsoft/deberta-v3-base](https://huggingface.co/microsoft/deberta-v3-base)

Model bol načítaný pomocou knižnice Transformers a rozšírený o klasifikačnú hlavu s dvoma výstupnými triedami.

Základná klasifikačná vrstva bola inicializovaná nanovo a následne trénovaná na pripravených dátach.

## 5. Parametre učenia

| Parameter | Hodnota |
|---|---|
| Model | DeBERTa-v3-base |
| Dataset | HateBenchSet |
| Epochs | 1 |
| Batch size | 4 |
| Max sequence length | 128 |
| Learning rate | 0.00001 |
| Weight decay | 0.01 |
| Random seed | 42 |
| Optimizer | AdamW |
| Scheduler | Linear schedule |
| Gradient clipping | 1.0 |
| Device | CPU |
| Numerical precision | float32 |

Počas experimentu sa vyskytol problém s numerickou stabilitou pri použití `float16`. Po zmene na `float32` prebehlo učenie úspešne.

Najlepšia verzia modelu bola uložená na základe hodnoty F1-score na validačnej množine.

## 6. Výsledky experimentu

Finálne hodnotenie bolo vykonané na testovacej množine obsahujúcej 140 textov.

| Metrika | Výsledok |
|---|---:|
| Accuracy | 88,57 % |
| Precision (Hate) | 85,00 % |
| Recall (Hate) | 94,44 % |
| F1-score (Hate) | 89,47 % |

### 6.1 Confusion Matrix

| Skutočná trieda | Predikcia Non-Hate | Predikcia Hate |
|---|---:|---:|
| Non-Hate | 56 | 12 |
| Hate | 4 | 68 |

Model správne klasifikoval 124 zo 140 testovacích textov.

### 6.2 Interpretácia výsledkov

Model dosiahol Accuracy 88,57 % a F1-score pre triedu Hate 89,47 %.

Najvyššiu hodnotu dosiahol Recall pre triedu Hate (94,44 %). Model správne identifikoval 68 zo 72 textov označených ako Hate.

Zároveň bolo 12 textov kategórie Non-Hate nesprávne klasifikovaných ako Hate.

Výsledky naznačujú, že model dokázal zachytiť väčšinu nenávistných textov, avšak stále dochádzalo k nesprávnej klasifikácii neutrálnych textov.

## 7. Vytvorené výstupy

Po dokončení experimentu boli uložené nasledujúce súbory:

### results/

- `metrics.json` – metriky a parametre experimentu.
- `predictions.csv` – predikcie modelu na testovacej množine.
- `misclassified.csv` – nesprávne klasifikované texty.
- `training_history.csv` – priebeh tréningovej a validačnej straty.

### figures/

- `confusion_matrix.png` – matica zámen.
- `training_history.png` – graf priebehu učenia.

### model/

- Uložený fine-tuned model DeBERTa-v3-base.
- Konfigurácia modelu a tokenizer.

## 8. Záver

Experiment 02 preukázal, že model DeBERTa-v3-base je možné dodatočne trénovať na klasifikáciu hate speech pomocou datasetu HateBenchSet.

Model dosiahol F1-score 89,47 % pre triedu Hate a Recall 94,44 %.

Keďže experiment bol realizovaný iba počas jednej epochy a na vzorke 1 000 textov, výsledky majú charakter predbežného experimentálneho hodnotenia.

V ďalšom výskume bude potrebné vykonať rozsiahlejšie testovanie, optimalizovať parametre učenia a porovnať modely na rovnakej testovacej množine.