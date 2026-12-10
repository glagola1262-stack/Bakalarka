# Analýza datasetov

Tento dokument obsahuje prehľad datasetov posudzovaných pre bakalársku prácu. Cieľom je vybrať dáta vhodné na analýzu AI-generovaného hate speech, adversariálnych príkladov a následný fine-tuning a nezávislé testovanie modelov.

**Téma práce:** Fine-tuning modelov na zachytávanie AI generovaných urážok a taktík na obchádzanie algoritmov pre hate speech.

## 1. HateBenchSet (2025) — hlavný kandidát

**Názov benchmarku:** HateBench: Benchmarking Hate Speech Detectors on LLM-Generated Content and Hate Campaigns

**Autori:** Xinyue Shen et al.

**Rok publikácie:** 2025 (USENIX Security 2025)

**Jazyk:** Angličtina

**Dataset:** https://huggingface.co/datasets/TrustAIRLab/HateBenchSet

**Oficiálny projekt:** https://github.com/trustairlab/hatebench

**Odborný článok:** https://www.usenix.org/system/files/conference/usenixsecurity25/sec25cycle1-prepub-893-shen.pdf

### Charakteristika

HateBench je benchmark zameraný na hodnotenie detektorov hate speech pri obsahu generovanom veľkými jazykovými modelmi (LLM).

Podľa doterajšej rešerše dataset obsahuje:
- 7 838 textových vzoriek;
- obsah vytvorený šiestimi jazykovými modelmi;
- 34 skupín identity;
- manuálnu anotáciu tromi anotátormi;
- označenia `Hate` a `Non-Hate`.

Medzi uvádzané atribúty patria `model`, `status`, `prompt`, `text` a `hate_label`. Atribút `status` rozlišuje pôvodné a jailbreak vzorky.

### Význam pre bakalársku prácu

Dataset je priamo relevantný pre skúmanie detekcie AI-generovaného hate speech a správania detektorov pri jailbreak/adversariálnych príkladoch. Je hlavným kandidátom na podrobnejšiu analýzu, prípravu tréningových dát a vyhodnotenie modelov.

### Prístup, licencia a obmedzenia

- Dataset na Hugging Face je gated; použitie vyžaduje schválený prístup.
- Pred použitím treba skontrolovať aktuálnu licenciu a podmienky používania.
- Treba overiť verziu datasetu, presnú schému, mapovanie štítkov a dostupnosť jednotlivých atribútov.
- Rok publikácie benchmarku je 2025; presný dátum vytvorenia alebo zberu jednotlivých príkladov treba overiť v článku a metadátach.
- Surové texty gated datasetu ani dáta, ktorých redistribúciu licencia nepovoľuje, nepridávať do verejného GitHub repozitára.

### Stav analýzy

- [x] Odborný článok preštudovaný.
- [x] Dataset identifikovaný.
- [ ] Prístup a aktuálne licenčné podmienky potvrdené.
- [ ] Štruktúra konkrétnej dostupnej verzie prakticky preskúmaná.
- [ ] Rozdelenie tried a `status` overené.
- [ ] Dátumy vytvorenia/zberu príkladov overené.
- [ ] Vhodnosť na tréning a testovanie potvrdená.

## 2. HateDay (2025) — doplnkový kandidát

**Publikácia:** ACL 2025

**Článok:** https://aclanthology.org/2025.acl-long.115/

**Dataset:** https://huggingface.co/datasets/manueltonneau/hateday

### Charakteristika a plánované využitie

HateDay sa posudzuje ako doplnkový dataset na vyhodnotenie modelov na textoch zo sociálnej siete a na preskúmanie generalizácie mimo AI-generovaných príkladov z HateBench.

### Dôležité časové obmedzenie

Publikácia je z roku 2025, ale pôvodné správy boli podľa doterajšej rešerše zozbierané 21. septembra 2022. Preto nemožno samotný rok publikácie považovať za dôkaz, že dáta spĺňajú požiadavku vedúceho na aktuálne datasety z posledných troch rokov.

Do potvrdenia vedúcim práce zostáva HateDay iba predbežným doplnkovým kandidátom, nie hlavným aktuálnym tréningovým datasetom.

### Stav analýzy

- [x] Publikácia a dataset identifikované.
- [x] Zistený rozdiel medzi rokom publikácie a dátumom pôvodných správ.
- [ ] Licencia a podmienky použitia overené.
- [ ] Presná štruktúra a label mapping preskúmané.
- [ ] Vhodnosť na nezávislé testovanie posúdená.
- [ ] Použitie potvrdené vedúcim práce.

## 3. Porovnanie aktuálnych kandidátov

| Kritérium | HateBenchSet | HateDay |
|---|---|---|
| Rok publikácie | 2025 | 2025 |
| Dátum dát | Treba overiť | Pôvodné správy: 21. 9. 2022 |
| Typ obsahu | LLM-generované texty | Správy zo sociálnej siete |
| AI-generovaný obsah | Áno, podľa opisu benchmarku | Nie je hlavným deklarovaným zameraním |
| Adversariálne/jailbreak príklady | Áno, podľa atribútu `status` | Treba preskúmať |
| Plánované využitie | Hlavný kandidát na analýzu a tréning | Doplnkové externé vyhodnotenie |
| Stav | Čaká na audit dát a licencie | Predbežný kandidát; konzultovať s vedúcim |

## 4. Kritériá výberu ďalších datasetov

Pri každom novom kandidátovi zaznamenať:
1. rok publikácie a samostatne dátum zberu alebo generovania dát;
2. počet príkladov a jazyky;
3. triedy a presnú definíciu každého labelu;
4. prítomnosť AI-generovaných textov;
5. prítomnosť jailbreak, adversariálnych alebo iných evasion príkladov;
6. spôsob anotácie a informácie o kvalite anotácií;
7. licenciu, prístupové podmienky a možnosť výskumného použitia;
8. vhodnosť na fine-tuning alebo nezávislé testovanie.

Dataset sa nebude považovať za aktuálny iba na základe roku publikácie článku. Rozhodujúci je aj skutočný dátum vytvorenia alebo zberu dát.

## 5. Ďalšie kroky

1. Dokončiť audit dostupnej verzie HateBenchSet vrátane schémy, labelov a atribútu `status`.
2. Overiť dátumy vytvorenia dát a licenčné podmienky HateBenchSet.
3. Konzultovať s vedúcim použitie HateDay vzhľadom na dátum pôvodných správ z roku 2022.
4. Vyhľadať ďalšie datasety z rokov 2024–2026 a overiť skutočné dátumy ich dát.
5. Až po výbere datasetov pripraviť jednotnú schému, odstrániť duplicity a vytvoriť train/validation/test rozdelenie bez úniku odvodených príkladov medzi jednotlivými časťami.
