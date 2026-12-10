# Analýza jazykových modelov

Tento dokument obsahuje prehľad modelov vybraných na experimentálne porovnanie v bakalárskej práci. Rozlišuje dokončené experimenty, ich metodické obmedzenia a plánované testy.

**Téma práce:** Fine-tuning modelov na zachytávanie AI generovaných urážok a taktík na obchádzanie algoritmov pre hate speech.

## 1. RoBERTa — Dynabench R4 Target

**Názov modelu:** `facebook/roberta-hate-speech-dynabench-r4-target`

**Architektúra:** RoBERTa (encoder)

**Jazyk:** Angličtina

**Typ úlohy:** Text classification

**Zdroj:** https://huggingface.co/facebook/roberta-hate-speech-dynabench-r4-target

### Charakteristika

Ide o fine-tuned model architektúry RoBERTa určený na klasifikáciu hate speech. Model súvisí s výskumom Dynabench a dynamickým vytváraním náročných príkladov. V tejto bakalárskej práci sa používa ako východiskový predtrénovaný detektor.

### Experiment 01 — RoBERTa Baseline Inference

- **Dataset:** `TrustAIRLab/HateBenchSet`
- **Model:** `facebook/roberta-hate-speech-dynabench-r4-target`
- **Testovacia vzorka:** 200 textov
- **Random seed:** 42
- **Fine-tuning:** nevykonaný; išlo o inferenciu predtrénovaného modelu.

Pôvodný exploratívny beh na náhodnej vzorke:

| Metrika | Výsledok |
|---|---:|
| Accuracy | 86,50 % |
| Precision (Hate) | 88,17 % |
| Recall (Hate) | 83,67 % |
| F1-score (Hate) | 85,86 % |
| Správne predikcie | 173 / 200 |
| Nesprávne predikcie | 27 / 200 |

Následne bol vykonaný opakovaný beh s vyváženou vzorkou 100 textov Non-Hate a 100 textov Hate:

| Metrika | Výsledok |
|---|---:|
| Accuracy | 81,00 % |
| Precision (Hate) | 83,70 % |
| Recall (Hate) | 77,00 % |
| F1-score (Hate) | 80,21 % |
| Správne predikcie | 162 / 200 |
| Nesprávne predikcie | 38 / 200 |

Tieto dva výsledky pochádzajú z odlišného výberu vzorky, preto sa nemajú interpretovať ako priame porovnanie modelov. Pri prvom behu nebola vzorka stratifikovane vyvážená; druhý beh používal rovnaký počet príkladov oboch tried.

### Interpretácia a obmedzenia

Výsledky predstavujú baseline inferenciu, nie fine-tuning vykonaný v rámci tejto práce. Model hodnotí klasifikáciu hate speech podľa štítkov datasetu; nepreukazuje schopnosť rozpoznávať, či text napísala AI. Pred finálnym porovnávaním treba vykonať spoločné hodnotenie modelov na rovnakom testovacom súbore a potvrdiť mapovanie tried i metodiku rozdelenia dát. Model je určený pre angličtinu; vhodnosť pre slovenčinu alebo ukrajinčinu zatiaľ nebola overená.

### Stav

- [x] Model identifikovaný.
- [x] Model card preskúmaný.
- [x] Model spustený a otestovaný.
- [x] Exploratory baseline metriky a grafy uložené v Experiment 01.
- [ ] Dokončený audit baseline a metodiky výberu vzorky.
- [ ] Vykonaná podrobná analýza chýb.
- [ ] Vykonaný fine-tuning v rámci tejto práce.
- [ ] Opätovné vyhodnotenie na spoločnom testovacom súbore s ostatnými modelmi.

## 2. DeBERTa-v3-base — Experiment 02

**Model:** `microsoft/deberta-v3-base`

**Typ:** Encoder

**Zdroj:** https://huggingface.co/microsoft/deberta-v3-base

### Charakteristika a cieľ

DeBERTa-v3-base bola vybraná ako ďalšia encoder architektúra na klasifikáciu textov Hate a Non-Hate. Na rozdiel od Experiment 01 bola v tomto experimente vykonaná dodatočná klasifikácia (fine-tuning) modelu na datasete HateBenchSet.

### Experiment 02 — Fine-tuning

- **Dataset:** `TrustAIRLab/HateBenchSet`
- **Vybraná vzorka:** 1 000 textov (500 Non-Hate a 500 Hate pred rozdelením)
- **Train:** 711 záznamov
- **Validation:** 149 záznamov
- **Test:** 140 záznamov
- **Random seed:** 42
- **Epochs:** 1
- **Batch size:** 4
- **Max sequence length:** 128
- **Learning rate:** `1e-5`
- **Optimizer:** AdamW
- **Weight decay:** 0.01
- **Scheduler:** linear schedule with warmup (0 warmup steps)
- **Gradient clipping:** 1.0
- **Device:** CPU
- **Numerical precision:** float32

Rozdelenie bolo realizované pomocou `GroupShuffleSplit` s použitím identifikátora `pid` na obmedzenie úniku súvisiacich príkladov medzi množinami. Kontrola prekrytia PID medzi train, validation a test množinami prešla. Keďže ide o skupinové rozdelenie, výsledné počty a pomery tried v jednotlivých množinách nemusia byť presne rovnaké.

### Výsledky na testovacej množine

| Metrika | Výsledok |
|---|---:|
| Accuracy | 88,57 % |
| Precision (Hate) | 85,00 % |
| Recall (Hate) | 94,44 % |
| F1-score (Hate) | 89,47 % |
| Správne predikcie | 124 / 140 |
| Nesprávne predikcie | 16 / 140 |

### Confusion Matrix

| Skutočná trieda | Predikcia Non-Hate | Predikcia Hate |
|---|---:|---:|
| Non-Hate | 56 | 12 |
| Hate | 4 | 68 |

### Tréningový priebeh

| Metrika po 1. epoche | Výsledok |
|---|---:|
| Training loss | 0,4952 |
| Validation loss | 0,2948 |
| Validation accuracy | 85,91 % |
| Validation F1 (Hate) | 85,31 % |

Počas prvého pokusu sa objavili nečíselné hodnoty (`NaN`) pri výpočte loss. Po nastavení výpočtov modelu na `float32` a znížení learning rate na `1e-5` sa fine-tuning dokončil úspešne.

### Interpretácia a obmedzenia

Model dosiahol F1-score 89,47 % pre triedu Hate a Recall 94,44 %. Na testovacej množine správne identifikoval 68 zo 72 príkladov Hate; štyri príklady Hate klasifikoval ako Non-Hate a dvanásť príkladov Non-Hate klasifikoval ako Hate.

Ide o pilotný experiment založený na vzorke 1 000 textov a jednej tréningovej epoche. Výsledky sú predbežné a nepredstavujú finálny benchmark. Priame porovnanie s RoBERTa zatiaľ nie je metodicky korektné, pretože modely boli hodnotené na odlišných testovacích vzorkách a v odlišnom režime: RoBERTa bola použitá na baseline inferenciu, zatiaľ čo DeBERTa bola fine-tunovaná. Pre férové porovnanie je potrebné pripraviť spoločnú testovaciu množinu, ktorú nepoužijeme na tréning ani ladenie modelov, a na nej vyhodnotiť oba modely.

### Stav

- [x] Model identifikovaný a načítaný.
- [x] Tokenizer úspešne načítaný.
- [x] Vyvážená vzorka pripravená.
- [x] Train/validation/test rozdelenie vytvorené.
- [x] Kontrola prekrytia PID medzi množinami úspešná.
- [x] Fine-tuning dokončený.
- [x] Model, metriky, predikcie a grafy uložené v Experiment 02.
- [ ] Vykonaná podrobná analýza chybných predikcií.
- [ ] Opätovné vyhodnotenie RoBERTa a DeBERTa na spoločnom testovacom súbore.
- [ ] Experiment zopakovaný s viacerými epochami alebo optimalizovanými parametrami.

## 3. ModernBERT-base — plánovaný kandidát

**Model:** `answerdotai/ModernBERT-base`

**Typ:** Encoder

**Plánované využitie:** Porovnanie modernej encoder architektúry pri klasifikácii textu.

**Stav:** Kandidát na experimentálne testovanie. Baseline ani fine-tuning v rámci projektu zatiaľ neboli vykonané.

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
| RoBERTa Dynabench R4 Target | Encoder | Baseline inferencia dokončená | Audit baseline; spoločné testovanie |
| DeBERTa-v3-base | Encoder | Pilotný fine-tuning dokončený | Spoločné testovanie a ďalšia optimalizácia |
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
7. Pri finálnom porovnaní používať rovnaký testovací súbor pre všetky porovnávané modely.
8. Testovaciu množinu nepoužívať na učenie ani ladenie hyperparametrov.

## 8. Ďalšie kroky

1. Dokončiť audit Experiment 01 vrátane mapovania štítkov a metodiky výberu vzorky.
2. Pripraviť a zdokumentovať spoločnú testovaciu množinu pre porovnanie RoBERTa a DeBERTa.
3. Vyhodnotiť oba modely na tej istej testovacej množine.
4. Vykonať podrobnú analýzu chybných predikcií, vrátane rozdelenia `original` a `jailbreak`, ak je to možné.
5. Overiť hardvérové zdroje a kompatibilitu ModernBERT.
6. Spustiť ďalší encoder experiment s ModernBERT-base.
7. Vybrať aspoň jeden LLM, ktorý je reálne možné fine-tune-ovať v dostupnom prostredí.
8. Vykonať LLM fine-tuning a porovnať výsledky s encoder modelmi.
