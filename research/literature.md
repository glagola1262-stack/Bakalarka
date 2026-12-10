# Prehľad odbornej literatúry

Tento dokument obsahuje prehľad odbornej literatúry relevantnej pre bakalársku prácu zameranú na fine-tuning jazykových modelov na detekciu AI-generovaných urážok, hate speech a taktík obchádzania detekčných algoritmov.

**Téma práce:** Fine-tuning modelov na zachytávanie AI generovaných urážok a taktík na obchádzanie algoritmov pre hate speech.

## 1. Shen et al. (2025) — HateBench

**Názov:** HateBench: Benchmarking Hate Speech Detectors on LLM-Generated Content and Hate Campaigns

**Autori:** Xinyue Shen et al.

**Rok:** 2025

**Publikácia:** USENIX Security 2025

**Zdroj:** https://www.usenix.org/system/files/conference/usenixsecurity25/sec25cycle1-prepub-893-shen.pdf

**Súvisiaci dataset:** https://huggingface.co/datasets/TrustAIRLab/HateBenchSet

### Zameranie práce

Práca skúma schopnosť existujúcich detektorov rozpoznávať hate speech v obsahu generovanom veľkými jazykovými modelmi a v kontexte hate kampaní.

### Metodika a obsah

Práca predstavuje benchmark HateBench, ktorý obsahuje LLM-generované texty a adversariálne scenáre. Hodnotí viacero detektorov a skúma ich správanie pri rôznych typoch obsahu. Podľa doterajšej rešerše dataset rozlišuje pôvodné a jailbreak príklady pomocou atribútu `status`.

### Súvis s bakalárskou prácou

Publikácia je priamo relevantná pre hlavnú tému práce. Poskytuje základ pre analýzu AI-generovaného hate speech, jailbreak príkladov a limitácií existujúcich detektorov. HateBenchSet je preto hlavným kandidátom na praktickú analýzu a prípravu dát.

### Stav

- [x] Publikácia preštudovaná.
- [x] Súvisiaci dataset identifikovaný.
- [ ] Podrobne overené dátové schémy a label mapping.
- [ ] Overené dátumy vytvorenia jednotlivých príkladov.
- [ ] Overené licenčné a prístupové podmienky.

## 2. Východiskový kontext a zdroje, ktoré nie sú súčasťou aktuálnej rešerše

Nasledujúce publikácie boli v starších poznámkach, ale podľa pokynov vedúceho sa nemajú používať ako aktuálne hlavné zdroje bakalárskej práce:

- **Andrusyak et al. (2018),** *Detection of Abusive Speech for Mixed Sociolects of Russian and Ukrainian Languages*, RASLAN 2018. Zdroj: https://nlp.fi.muni.cz/raslan/2018/paper04-Andrusyak.pdf
- **Vidgen et al. (2021),** *Learning from the Worst: Dynamically Generated Datasets to Improve Online Hate Detection*, ACL-IJCNLP 2021. Zdroj: https://aclanthology.org/2021.acl-long.132/

Tieto práce sa v tomto dokumente evidujú iba kvôli transparentnosti predchádzajúcej rešerše. Nie sú zaradené medzi aktuálne hlavné zdroje a nemajú sa používať ako základ súčasného výberu datasetov alebo metodiky bez nového súhlasu vedúceho.

## 3. Predbežné zhrnutie

Doteraz spracovaným hlavným odborným zdrojom je publikácia Shen et al. (2025), ktorá predstavuje benchmark HateBench zameraný na detekciu hate speech v LLM-generovanom obsahu a adversariálnych scenároch.

Na vytvorenie dostatočného teoretického základu treba rešerš rozšíriť o ďalšie aktuálne publikácie, najmä:
- detekciu hate speech v AI-generovaných textoch;
- adversariálne útoky a taktiky obchádzania textových klasifikátorov;
- fine-tuning encoder modelov na klasifikáciu textu;
- parameter-efficient fine-tuning LLM, napríklad LoRA/QLoRA;
- metodiku hodnotenia robustnosti a generalizácie detektorov.

## 4. Ďalšie kroky

1. Nájsť ďalšie odborné publikácie, prednostne z rokov 2024–2026.
2. Pri každej publikácii zaznamenať rok vydania, dataset, dátum zberu dát (ak je uvedený), metodiku a hlavné výsledky.
3. Uprednostniť recenzované konferenčné alebo časopisecké publikácie a oficiálne technické správy.
4. Prepojiť zistenia z literatúry s výberom datasetov a modelov.
5. Aktualizovať tento dokument po každej významnej časti rešerše.
