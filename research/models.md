# Analýza jazykových modelov

Tento dokument obsahuje prehľad modelov vybraných na experimentálne porovnanie v bakalárskej práci. Rozlišuje už vykonaný baseline experiment od plánovaných testov a fine-tuningu.

**Téma práce:** Fine-tuning modelov na zachytávanie AI generovaných urážok a taktík na obchádzanie algoritmov pre hate speech.

## 1. RoBERTa — Dynabench R4 Target

**Názov modelu:** `facebook/roberta-hate-speech-dynabench-r4-target`

**Architektúra:** RoBERTa (encoder)

**Jazyk:** Angličtina

**Typ úlohy:** Text classification

**Zdroj:** https://huggingface.co/facebook/roberta-hate-speech-dynabench-r4-target

### Charakteristika

Ide o fine-tuned model architektúry RoBERTa určený na klasifikáciu hate speech. Model súvisí s výskumom Dynabench a dynamickým vytváraním náročných príkladov. V tejto bakalárskej práci sa používa ako východiskový predtrénovaný detektor na baseline inferenciu.

### Experiment 01 — Initial RoBERTa Baseline

- **Dataset:** `TrustAIRLab/HateBenchSet`
- **Model:** `facebook/roberta-hate-speech-dynabench-r4-target`
- **Testovacia vzorka:** 200 textov
- **Random seed:** 42
- **Fine-tuning:** nevykonaný; išlo o inferenciu predtrénovaného modelu.

| Metrika | Výsledok |
|---|---:|
| Accuracy | 86,50 % |
| Precision | 88,17 % |
| Recall | 83,67 % |
| F1-score | 85,86 % |
| Správne predikcie | 173 / 200 |
| Nesprávne predikcie | 27 / 200 |

### Interpretácia a obmedzenia

Výsledok je predbežný baseline na malej vzorke 200 príkladov, nie konečný benchmark. Hodnotí klasifikáciu hate speech podľa štítkov datasetu; nepreukazuje schopnosť rozpoznávať, či text napísala AI. Pred ďalším porovnávaním treba overiť presné mapovanie tried, definíciu pozitívnej triedy a metodiku výberu vzorky. Model je určený pre angličtinu; vhodnosť pre slovenčinu alebo ukrajinčinu zatiaľ nebola overená.

### Stav

- [x] Model identifikovaný.
- [x] Model card preskúmaný.
- [x] Model spustený a otestovaný.
- [x] Baseline metriky a grafy uložené v Experiment 01.
- [ ] Overené mapovanie tried a metodika výberu vzorky.
- [ ] Vykonaná podrobná analýza chýb.
- [ ] Vykonaný fine-tuning v rámci tejto práce.

## 2. DeBERTa-v3-base — plánovaný kandidát

**Model:** `microsoft/deberta-v3-base`

**Typ:** Encoder

**Plánované využitie:** Ďalší model na klasifikáciu textu a porovnanie s RoBERTa.

**Stav:** Kandidát na experimentálne testovanie. Baseline ani fine-tuning v rámci projektu zatiaľ nie sú potvrdené.

Pred použitím treba overiť model card, licenciu, požiadavky na pamäť a kompatibilitu s tréningovým prostredím.

## 3. ModernBERT-base — plánovaný kandidát

**Model:** `answerdotai/ModernBERT-base`

**Typ:** Encoder

**Plánované využitie:** Porovnanie modernej encoder architektúry pri klasifikácii textu.

**Stav:** Kandidát na experimentálne testovanie. Baseline ani fine-tuning v rámci projektu zatiaľ nie sú potvrdené.

Pred použitím treba overiť model card, licenciu, požiadavky na pamäť a kompatibilitu s tréningovým prostredím.

## 4. Qwen2.5-1.5B-Instruct — kandidát na LLM fine-tuning

**Model:** `Qwen/Qwen2.5-1.5B-Instruct`

**Typ:** Decoder-only LLM

**Plánované využitie:** Fine-tuning aspoň jedného LLM na klasifikáciu hate speech alebo súvisiacu úlohu. Ako prvú možnosť zvážiť parameter-efficient fine-tuning pomocou LoRA/QLoRA.

**Stav:** Predbežný kandidát; experiment zatiaľ nebol vykonaný.

Pred použitím treba overiť licenciu, model card, hardvérové požiadavky, spôsob formátovania tréningových príkladov a vhodnú tréningovú metódu.

## 5. Llama-3.2-1B-Instruct — alternatívny LLM kandidát

**Model:** `meta-llama/Llama-3.2-1B-Instruct`

**Typ:** Decoder-only LLM

**Plánované využitie:** Alternatíva ku Qwen2.5 na porovnanie alebo fine-tuning, ak to umožnia hardvérové zdroje a podmienky prístupu.

**Stav:** Alternatívny kandidát; experiment zatiaľ nebol vykonaný.

Pred použitím treba overiť licenčné podmienky, prístup k modelu, model card a hardvérové požiadavky.

## 6. Predbežné porovnanie modelov

| Model | Typ | Stav v projekte | Plán |
|---|---|---|---|
| RoBERTa Dynabench R4 Target | Encoder | Baseline inferencia dokončená | Audit baseline; neskôr zvážiť fine-tuning |
| DeBERTa-v3-base | Encoder | Kandidát | Baseline a prípadný fine-tuning |
| ModernBERT-base | Encoder | Kandidát | Baseline a prípadný fine-tuning |
| Qwen2.5-1.5B-Instruct | LLM | Kandidát | Fine-tuning, prednostne LoRA/QLoRA |
| Llama-3.2-1B-Instruct | LLM | Alternatíva | Overiť dostupnosť a zdroje |

Zoznam je predbežný. Cieľom je porovnať približne 4–6 modelov vrátane RoBERTa a ďalších encoder modelov. Vedúci požaduje zahrnúť aj LLM a fine-tuneovať aspoň jeden LLM. Nie je potrebné fine-tune-ovať všetkých kandidátov, ak to neumožnia hardvérové zdroje.

## 7. Pravidlá porovnávania

1. Modely porovnávať na rovnakej testovacej množine a s rovnakou definíciou tried.
2. Oddeliť baseline inferenciu od výsledkov po fine-tuningu.
3. Zaznamenávať verziu modelu, seed, konfiguráciu, verzie knižníc a hardvér.
4. Používať Accuracy, Precision, Recall a F1-score; podľa potreby doplniť confusion matrix.
5. Vyhodnocovať výsledky aj podľa typu príkladu, napríklad `original` a `jailbreak`, ak sú tieto údaje dostupné.
6. Pred finálnym výberom overiť licenciu, dostupnosť váh a pamäťové požiadavky.

## 8. Ďalšie kroky

1. Dokončiť audit Experiment 01 vrátane mapovania štítkov a výberu 200 príkladov.
2. Overiť dostupné hardvérové zdroje a kompatibilitu knižníc.
3. Spustiť baseline testy vybraných encoder modelov na porovnateľných dátach.
4. Vybrať aspoň jeden LLM, ktorý je reálne možné fine-tune-ovať v dostupnom prostredí.
5. Po výbere a príprave datasetu vykonať fine-tuning a porovnať výsledky s baseline.
