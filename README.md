# Bakalárska práca

**Fine-tuning modelov na zachytávanie AI generovaných urážok a taktík na obchádzanie algoritmov pre hate speech**

## Cieľ projektu

Preskúmať možnosti využitia fine-tuningu predtrénovaných jazykových modelov na detekciu AI-generovaných urážok a hate speech vrátane textov využívajúcich taktiky obchádzania detekčných algoritmov. Cieľom je porovnať viacero modelových architektúr vrátane veľkých jazykových modelov (LLM) a vyhodnotiť ich schopnosť rozpoznávať takéto texty.

## Aktuálny stav

- Bola vykonaná úvodná rešerš odbornej literatúry.
- Bol identifikovaný dataset HateBench (2025) a jeho verzia HateBenchSet.
- Bol identifikovaný dataset HateDay (publikácia 2025); jeho pôvodné príspevky však pochádzajú zo septembra 2022, preto je potrebné overiť, či spĺňa požiadavku na aktuálnosť dát.
- Ako prvý východiskový model bola použitá predtrénovaná RoBERTa `facebook/roberta-hate-speech-dynabench-r4-target`.
- Bol vykonaný prvý baseline experiment na vzorke 200 textov z HateBenchSet.
- Výsledky baseline experimentu:
  - Accuracy: 86,50 %
  - Precision: 88,17 %
  - Recall: 83,67 %
  - F1-score: 85,86 %
  - Správne predikcie: 173 z 200
  - Nesprávne predikcie: 27 z 200
- Kód, metriky a grafy prvého experimentu sú uložené v `experiments/experiment_01_baseline/`.

**Poznámka:** Uvedené výsledky predstavujú predbežné vyhodnotenie na vzorke 200 príkladov. Nejde o výsledok fine-tuningu ani o konečný benchmark.

## Požiadavky na výber datasetov

Pri výbere datasetov sa budeme riadiť pripomienkami vedúceho práce:

- Uprednostňovať datasety s dátami z posledných troch rokov (v súčasnosti najmä 2024 – 2026).
- Pri každom datasete rozlišovať rok publikovania datasetu a skutočný dátum vytvorenia alebo zberu dát.
- Overiť dostupnosť, licenciu, podmienky používania, jazyk, veľkosť a spôsob anotácie.
- Uprednostňovať dáta relevantné pre AI-generované hate speech, urážky, adversariálne príklady a taktiky obchádzania detekcie.
- Staršie datasety a publikácie Andrusyak et al. (2018) a Vidgen et al. (2021) nebudú používané ako základ aktuálnej experimentálnej časti.

### Predbežne vybrané datasety

| Dataset | Rok publikovania | Plánované využitie | Poznámka |
|---|---:|---|---|
| HateBenchSet | 2025 | Hlavný zdroj AI-generovaných hate speech a jailbreak príkladov; príprava dát na fine-tuning a testovanie | Prístup je podmienený schválením na Hugging Face a podmienkami datasetu. |
| HateDay | 2025 | Doplnkové overenie detekcie na textoch zo sociálnych sietí | Publikácia je z roku 2025, ale pôvodné príspevky boli zozbierané 21. 9. 2022. Jeho použitie ako datasetu spĺňajúceho časové kritérium treba potvrdiť s vedúcim práce. |

Výber nie je konečný. Pred experimentmi je potrebné overiť presné dátumy dát, licencie a dostupnosť oboch datasetov. Ak dataset nespĺňa požiadavku na aktuálnosť, nebude použitý ako hlavný tréningový dataset.

## Plánované modely

Cieľom je porovnať RoBERTa a ďalšie 3 – 5 modelov, teda spolu približne 4 – 6 modelov. Medzi vybranými modelmi budú aj LLM a aspoň jeden LLM bude potrebné fine-tuneovať. Konečný výber sa prispôsobí dostupnému hardvéru, licenciám a kompatibilite modelov.

| Model | Typ | Plánované využitie |
|---|---|---|
| RoBERTa (`facebook/roberta-hate-speech-dynabench-r4-target`) | Encoder | Východiskový baseline a následné porovnanie po fine-tuningu |
| DeBERTa-v3-base | Encoder | Klasifikácia textu a porovnanie s RoBERTa |
| ModernBERT-base | Encoder | Klasifikácia textu a porovnanie výkonu |
| Qwen2.5-1.5B-Instruct | LLM | Fine-tuning, prednostne pomocou LoRA/QLoRA |
| Llama-3.2-1B-Instruct | LLM | Alternatívny kandidát na fine-tuning a porovnanie s Qwen |

Uvedené modely predstavujú predbežný výber ďalších kandidátov popri RoBERTa. Pred použitím sa overí dostupnosť váh, licencia, požiadavky na hardvér a možnosť fine-tuningu. Konečný výber bude obsahovať RoBERTa a ďalšie 3 – 5 modelov. Fine-tuning sa vykoná aj na vybranom LLM; pri dostatočných hardvérových možnostiach sa porovnajú oba uvedené LLM.

## Plánované činnosti

1. Dokončiť prehľad datasetov publikovaných v rokoch 2024 – 2026 a overiť dátum vzniku samotných dát.
2. Doplniť aktuálnu odbornú literatúru a odstrániť zo základného prehľadu zastarané zdroje.
3. Preskúmať nesprávne klasifikované príklady z prvého baseline experimentu.
4. Pripraviť a zdokumentovať tréningové, validačné a testovacie množiny bez úniku dát medzi nimi.
5. Otestovať ďalšie vybrané modely a vykonať fine-tuning vrátane aspoň jedného LLM.
6. Vyhodnotiť modely pomocou Accuracy, Precision, Recall a F1-score.
7. Samostatne vyhodnotiť odolnosť modelov voči AI-generovaným urážkam a taktikám obchádzania detekcie.
8. Porovnať výsledky baseline modelov a modelov po fine-tuningu.

## Štruktúra repozitára

- `README.md` – základné informácie o projekte a aktuálny stav.
- `research/` – prehľad literatúry, datasetov a modelov.
- `experiments/` – samostatné experimenty, ich kód, výsledky a grafy.
- `src/` – spoločný zdrojový kód a pomocné skripty.
- `data/` – lokálne datasety; surové alebo licenčne obmedzené dáta sa nebudú automaticky nahrávať do GitHubu.
- `notebooks/` – experimentálne notebooky.
- `results/` – súhrnné výsledky.

Priebežná dokumentácia práce bude vedená prednostne vo formáte Markdown (`.md`); podľa potreby bude možné pripraviť aj PDF verziu.

## Použité a plánované zdroje

1. Shen et al. (2025): [HateBench – USENIX Security 2025](https://www.usenix.org/conference/usenixsecurity25/presentation/shen)
2. [HateBenchSet – Hugging Face](https://huggingface.co/datasets/TrustAIRLab/HateBenchSet)
3. [Oficiálny GitHub projektu HateBench](https://github.com/trustairlab/hatebench)
4. Tonneau et al. (2025): [HateDay – ACL Anthology](https://aclanthology.org/2025.acl-long.115/)
5. [HateDay – Hugging Face](https://huggingface.co/datasets/manueltonneau/hateday)
6. [RoBERTa Dynabench R4 – Hugging Face](https://huggingface.co/facebook/roberta-hate-speech-dynabench-r4-target)
7. [DeBERTa-v3-base – Hugging Face](https://huggingface.co/microsoft/deberta-v3-base)
8. [ModernBERT-base – Hugging Face](https://huggingface.co/answerdotai/ModernBERT-base)
9. [Qwen2.5-1.5B-Instruct – Hugging Face](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
10. [Llama-3.2-1B-Instruct – Hugging Face](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct)

