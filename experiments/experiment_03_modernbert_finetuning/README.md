# Experiment 03 – Fine-tuning ModernBERT-base

## 1. Cieľ experimentu

Cieľom tretieho experimentu bolo otestovať model **ModernBERT-base** pri klasifikácii textov do kategórií Non-Hate a Hate.

V experimente bol použitý fine-tuning predtrénovaného modelu na datasete HateBenchSet.

- `0 – Non-Hate`
- `1 – Hate`

## 2. Použitý dataset

**Dataset:** [TrustAIRLab/HateBenchSet](https://huggingface.co/datasets/TrustAIRLab/HateBenchSet)

Pre experiment bola použitá vyvážená vzorka 1 000 textov.

| Časť | Počet záznamov |
|---|---:|
| Train | 711 |
| Validation | 149 |
| Test | 140 |
| **Spolu** | **1 000** |

Rozdelenie bolo vykonané s použitím random seed `42`. Rozdelenie skupín a kontrola prekrytia identifikátorov `pid` vychádzali z postupu použitého v predchádzajúcom experimente.

## 3. Použitý model

**Model:** [answerdotai/ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base)

**Architektúra:** ModernBERT (encoder)

Model bol použitý na binárnu klasifikáciu textov. Klasifikačná vrstva bola prispôsobená dvom cieľovým triedam a model bol dodatočne trénovaný na pripravenej vzorke.

## 4. Parametre učenia

| Parameter | Hodnota |
|---|---:|
| Model | `answerdotai/ModernBERT-base` |
| Dataset | `TrustAIRLab/HateBenchSet` |
| Sample size | 1 000 |
| Epochs | 1 |
| Batch size | 4 |
| Max sequence length | 128 |
| Learning rate | `1e-5` |
| Random seed | 42 |
| Device | CPU |
| Numerical precision | float32 |

## 5. Výsledky experimentu

Finálne hodnotenie bolo vykonané na testovacej množine obsahujúcej 140 textov.

| Metrika | Výsledok |
|---|---:|
| Accuracy | 82,86 % |
| Precision (Hate) | 79,27 % |
| Recall (Hate) | 90,28 % |
| F1-score (Hate) | 84,42 % |
| Správne predikcie | 116 / 140 |
| Nesprávne predikcie | 24 / 140 |

### 5.1 Confusion Matrix

Poradie tried v matici: Non-Hate, Hate.

| Skutočná trieda | Predikcia Non-Hate | Predikcia Hate |
|---|---:|---:|
| Non-Hate | 51 | 17 |
| Hate | 7 | 65 |

Model správne klasifikoval 51 textov Non-Hate a 65 textov Hate. Sedemnásť textov Non-Hate bolo nesprávne označených ako Hate a sedem textov Hate bolo nesprávne označených ako Non-Hate.

### 5.2 Výsledky počas učenia

| Metrika po 1. epoche | Výsledok |
|---|---:|
| Training loss | 0,4474 |
| Validation loss | 0,3761 |
| Validation accuracy | 86,58 % |
| Validation F1 (Hate) | 86,11 % |

## 6. Interpretácia výsledkov

ModernBERT-base dosiahol na testovacej množine Accuracy 82,86 % a F1-score pre triedu Hate 84,42 %. Recall pre triedu Hate dosiahol 90,28 %, čo znamená, že model správne identifikoval 65 zo 72 textov označených ako Hate.

Model však nesprávne klasifikoval 17 textov Non-Hate ako Hate. Výsledky preto ukazujú, že model zachytil väčšinu príkladov Hate, ale vytvoril aj pomerne veľa falošne pozitívnych predikcií.

Ide o pilotný experiment na vzorke 1 000 textov a s jednou tréningovou epochou. Výsledky sú predbežné a nemajú sa považovať za finálny benchmark.

## 7. Vytvorené výstupy

Po dokončení experimentu boli uložené tieto typy výstupov:

### `results/`

- `metrics.json` – metriky a parametre experimentu.
- `predictions.csv` – predikcie modelu na testovacej množine.
- `misclassified.csv` – nesprávne klasifikované príklady.
- `training_history.csv` – priebeh tréningovej a validačnej straty.

### `figures/`

- `confusion_matrix.png` – matica zámen.
- `training_history.png` – graf priebehu učenia.

### `model/`

- Uložený fine-tuned model ModernBERT-base a jeho konfigurácia.

## 8. Záver

Experiment 03 preukázal, že model ModernBERT-base možno fine-tune-ovať na binárnu klasifikáciu textov Hate a Non-Hate pomocou datasetu HateBenchSet.

Model dosiahol F1-score 84,42 % a Recall 90,28 % pre triedu Hate. Výsledky sú sľubné ako pilotné hodnotenie, ale na ich spoľahlivú interpretáciu je potrebné vykonať ďalšie testovanie.

Priame porovnanie s RoBERTa a DeBERTa zatiaľ nie je definitívne, pretože modely neboli vyhodnotené v úplne zjednotenom experimentálnom protokole na jednom spoločnom testovacom súbore. Ďalším krokom bude pripraviť spoločnú testovaciu množinu a vyhodnotiť na nej všetky porovnávané modely.
