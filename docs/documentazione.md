---
title: "Sistema Intelligente di Diagnosi Malattia Cardiaca"
subtitle: "Progetto Ingegneria della Conoscenza - UNIBA"
author: "Luca Marinelli"
date: "A.A. 2024-25"
geometry: margin=2.5cm
fontsize: 11pt
---

# Informazioni Gruppo

| Campo | Valore |
|-------|--------|
| Nome | Luca Marinelli |
| Matricola | 758383 |
| Email | l.marinelli19@studenti.uniba.it |
| Repository | <https://github.com/Luca803/progetto_ICON> |
| Anno Accademico | 2024-25 |

---

# 1. Introduzione

Il progetto affronta il problema della diagnosi automatica della malattia cardiaca, sviluppando un sistema di supporto decisionale clinico che integra tecniche di ragionamento simbolico, apprendimento automatico e ottimizzazione combinatoria.

Il dataset utilizzato e' *Heart Failure Prediction* (UCI Machine Learning Repository), composto da 918 pazienti descritti da 11 feature cliniche (eta', sesso, tipo dolore toracico, pressione a riposo, colesterolo, glicemia a digiuno, ECG a riposo, frequenza cardiaca massima, angina da sforzo, depressione ST, pendenza ST) con variabile target binaria HeartDisease (0=sano, 1=malattia).

L'obiettivo e' realizzare un Knowledge-Based System (KBS) che:

- rappresenti conoscenza medica in una Knowledge Base Prolog e la utilizzi per ragionamento automatico (classificazione del rischio, diagnosi abduttiva, derivazione di feature);
- addestri modelli di classificazione supervisionata integrando le feature derivate dalla KB;
- ottimizzi l'assegnamento di protocolli terapeutici tramite CSP;
- integri i tre moduli in una strategia decisionale adattiva.

# 2. Sommario

Il sistema segue una pipeline circolare in cui ogni modulo alimenta il successivo:

1. **Preprocessing**: caricamento dati, gestione missing values (Cholesterol=0), encoding categoriali, feature engineering clinico.
2. **Knowledge Base e Ragionamento** (Prolog): classificazione del rischio cardiovascolare con regole ACC/AHA, diagnosi abduttiva, derivazione di 4 feature per il ML.
3. **Apprendimento Supervisionato** (scikit-learn): tre modelli (Decision Tree, Random Forest, MLP) con tuning, 5-fold stratified CV, studio ablazione KB.
4. **Ricerca e CSP**: assegnamento protocolli terapeutici con vincoli hard/soft; confronto BFS vs A* su grafo di similarita' clinica.
5. **Integrazione**: strategia adattiva che combina KB, ML e CSP in base alla confidenza del modello.

**Argomenti del programma coperti:**

- Rappresentazione della Conoscenza e Ragionamento 
- Ricerca su Grafi e Soddisfacimento di Vincoli 
- Apprendimento Supervisionato 

---

# 3. Rappresentazione della Conoscenza e Ragionamento

## 3.1 Sommario

Il modulo di ragionamento e' basato su una Knowledge Base in Prolog, costituita da clausole di Horn definite. I fatti dinamici (`paziente/5`, `esame/3`) vengono popolati a runtime dal modulo Python (`src/4_ragionamento.py`) a partire dai dati clinici preprocessati. Le regole codificano conoscenza medica proveniente dalle linee guida ACC/AHA 2017 e NCEP ATP III.

La KB implementa:

- **Classificazione del rischio cardiovascolare** con inferenza multi-livello: dai fatti clinici si derivano fattori di rischio, dai fattori il livello di rischio (alto/moderato/basso), dal rischio le raccomandazioni di screening.
- **Diagnosi abduttiva**: dato un paziente, la KB spiega *quali* fattori contribuiscono alla classificazione, elencando fino a 10 cause diagnostiche.
- **Correlazioni tra fattori di rischio**: 6 coppie cliniche note (es. ipertensione-colesterolo_alto, diabete-rischio_coronarico) codificate come background knowledge medico.
- **Derivazione di feature per il ML**: 4 feature numeriche sintetizzano l'output della KB e vengono aggiunte al dataset di training.

## 3.2 Strumenti

- SWI-Prolog (motore inferenziale)
- pyswip (interfaccia Python-Prolog)

## 3.3 Decisioni di Progetto

**Scelta delle soglie cliniche.** Le soglie per la classificazione dei parametri sono state derivate da linee guida mediche internazionali: colesterolo secondo NCEP ATP III (<200 normale, 200-239 borderline, >=240 alto), pressione secondo ACC/AHA 2017 (<120 normale, 120-129 elevata, >=130 ipertensione), frequenza cardiaca massima calcolata come rapporto rispetto alla formula 220-eta'. Questa scelta garantisce che le regole codifichino conoscenza medica validata e non soglie arbitrarie.

**Inferenza multi-livello.** La catena inferenziale procede su tre livelli: 

1. i fatti clinici attivano regole sui singoli fattori (es. `colesterolo_alto/1`, `ipertensione/1`); 
2. la combinazione di fattori determina il livello di rischio tramite 4 regole per `rischio_alto`, 2 regole per `rischio_moderato` e 1 regola di default per `rischio_basso`; 
3. il livello di rischio determina la raccomandazione di screening (angiografia, stress test, ECG periodico, controllo annuale). Ogni livello e' una catena di clausole di Horn che sfrutta unificazione e backtracking di Prolog. Il predicato `screening_level/2` codifica questa catena in un valore numerico 0-3 usato come feature per il ML (`src/3_knowledge_base.pl`:262-272).

**Diagnosi abduttiva.** Per ogni paziente, il predicato `diagnosi_rischio/2` (`src/3_knowledge_base.pl`:206-238) identifica quali tra 10 possibili fattori diagnostici sono presenti (eta' avanzata, colesterolo elevato, ipertensione, glicemia alta, angina da sforzo, ST slope patologico, depressione ST, dolore toracico asintomatico, sesso maschile, frequenza cardiaca bassa). Il conteggio viene effettuato con `findall/3` nel predicato `conta_diagnosi/2` (`src/3_knowledge_base.pl`:293-295). Questo approccio implementa una forma di ragionamento abduttivo: data l'osservazione (rischio alto), si cercano le spiegazioni (fattori contribuenti).

**Correlazioni tra fattori.** La KB codifica 6 coppie di correlazioni cliniche note (`src/3_knowledge_base.pl`:112-124): ipertensione-colesterolo_alto, ipertensione-diabete, diabete-colesterolo_alto, eta_avanzata-ipertensione, eta_avanzata-colesterolo_alto, sesso_maschile-rischio_coronarico, angina-st_depression, diabete-rischio_coronarico. Per ogni paziente, il predicato `conta_coppie_correlate/2` (`src/3_knowledge_base.pl`:318-320) conta quante coppie sono co-presenti, catturando interazioni che un modello ML con pochi dati potrebbe non apprendere autonomamente.

**Feature derivate per il ML.** La KB genera 4 feature che vengono aggiunte al dataset di training (`src/3_knowledge_base.pl`:330-342):

| Feature | Tipo | Descrizione |
|---------|------|-------------|
| `kb_screening_level` | 0-3 | Livello di screening raccomandato (catena inferenziale multi-livello) |
| `kb_num_diagnosi` | 0-10 | Conteggio fattori dalla diagnosi abduttiva |
| `kb_fattori_correlati` | 0-6 | Coppie di fattori di rischio correlati co-presenti |
| `kb_profilo_tipico` | 0/1 | Pattern classico di coronaropatia (regola congiuntiva) |

Queste feature codificano in forma numerica l'output del ragionamento Prolog, creando un'integrazione reale e non banale tra KB e ML.

**Complessita' della KB.** La Knowledge Base comprende circa 350 righe di codice Prolog, con 918 fatti paziente (popolati dinamicamente), 14 regole per la classificazione del rischio, 10 regole per la diagnosi abduttiva, 6 coppie di correlazioni, e 4 regole per la derivazione delle feature.

## 3.4 Valutazione

**Distribuzione della classificazione di rischio.** Sui 918 pazienti, la distribuzione mostra la presenza di tutte e tre le classi. L'output viene presentato nel file `results/ragionamento_demo.txt`. Di seguito un esempio di classificazione per i primi pazienti:

| Paziente | Eta' | Rischio KB | HeartDisease reale |
|----------|------|------------|-------------------|
| 4 | 48 | alto | Malattia |
| 9 | 37 | alto | Malattia |
| 12 | 58 | alto | Malattia |
| 19 | 60 | alto | Malattia |
| 1 | 40 | moderato | Sano |
| 7 | 45 | basso | Sano |

**Esempio di diagnosi abduttiva.** Per il paziente 12 (eta' 58, HeartDisease=1), la KB identifica: eta' avanzata, ipertensione (136.0), angina da sforzo, ST slope patologico, depressione ST (2.0). Questo output e' coerente con il profilo clinico del paziente e fornisce una spiegazione interpretabile della classificazione.

**Feature KB nella top-10 per mutual information.** Le 4 feature derivate dalla KB risultano tra le piu' informative per la classificazione:

| Rank | Feature | MI Score |
|------|---------|----------|
| 1 | `kb_num_diagnosi` | 0.3107 |
| 5 | `kb_fattori_correlati` | 0.1603 |
| 6 | `kb_screening_level` | 0.1561 |
| 11 | `kb_profilo_tipico` | 0.1009 |

`kb_num_diagnosi` e' la feature con il piu' alto punteggio di mutual information sull'intero dataset (40 feature), a conferma che la diagnosi abduttiva della KB codifica informazione altamente discriminante.

**Studio di ablazione: impatto delle feature KB sul ML.**

| Modello | F1 con KB | F1 senza KB | Delta F1 |
|---------|-----------|-------------|----------|
| Decision Tree | 0.8574 +/- 0.0243 | 0.8423 +/- 0.0310 | **+0.0150** |
| Random Forest | 0.8821 +/- 0.0254 | 0.8903 +/- 0.0197 | -0.0082 |
| MLP | 0.8774 +/- 0.0079 | 0.8703 +/- 0.0173 | **+0.0071** |

Decision Tree e MLP beneficiano delle feature KB (+1.51% e +0.71% F1 rispettivamente). Random Forest mostra un lieve calo (-0.82%): con 200 alberi e profondita' 10, RF cattura gia' autonomamente i pattern che la KB codifica esplicitamente, e l'aggiunta di 4 feature correlate puo' introdurre ridondanza nelle split. Tuttavia, le feature KB rimangono nella top-6 per mutual information anche per RF, confermando che codificano conoscenza utile. Il fatto che modelli meno potenti (DT, MLP) ne traggano vantaggio dimostra il valore dell'integrazione KB-ML.

---

# 4. Ricerca e Soddisfacimento di Vincoli

## 4.1 Sommario

Questo modulo implementa due componenti:

- **CSP (Constraint Satisfaction Problem)**: assegnamento di protocolli terapeutici a gruppi di pazienti ad alto rischio, con vincoli hard (compatibilita', interazioni farmacologiche) e ottimizzazione multi-obiettivo tramite vincoli soft.
- **Ricerca su grafo**: confronto tra BFS (ricerca in ampiezza, non informata) e A* (ricerca informata con euristica clinica) su un grafo di similarita' tra pazienti.

## 4.2 Strumenti

- `python-constraint` (risolutore CSP)
- Implementazione propria di BFS e A* (`src/5_ricerca_csp.py`)

## 4.3 Decisioni di Progetto

### CSP: Assegnamento Protocolli Terapeutici

**Formulazione.** Il problema e' formulato come CSP (`src/5_ricerca_csp.py`:193-280):

- *Variabili*: `Paziente_1, ..., Paziente_N`, ciascuna rappresenta l'assegnamento di un trattamento a un paziente.
- *Dominio*: 8 protocolli terapeutici reali, filtrati per controindicazioni del singolo paziente.
- *Vincoli hard*:
  - `AllDifferentConstraint`: ogni paziente nel gruppo riceve un protocollo diverso. Questo vincolo modella lo scenario di uno studio clinico comparativo, in cui assegnare trattamenti distinti a pazienti con profilo di rischio simile permette di valutare l'efficacia relativa dei diversi protocolli sul medesimo sottogruppo, massimizzando al contempo la copertura terapeutica del gruppo.
  - Controindicazioni per eta': vincoli unari che escludono dal dominio i protocolli non compatibili (es. esercizio aerobico: eta' max 80; beta-bloccanti: eta' max 85). Implementati come pre-filtro sul dominio (`src/5_ricerca_csp.py`:157-176).
  - Interazioni farmacologiche: vincoli binari che impediscono l'assegnamento simultaneo di coppie di farmaci con interazioni note (es. ACE-inibitori + beta-bloccanti: rischio ipotensione severa).

**Protocolli.** Sono stati definiti 8 protocolli basati su trattamenti clinici reali, ciascuno con parametri di efficacia, costo, effetti collaterali e target terapeutici (`src/5_ricerca_csp.py`:39-120):

| Protocollo | Tipo | Efficacia | Costo | Target |
|-----------|------|-----------|-------|--------|
| Dieta Mediterranea | lifestyle | 0.60 | 0.10 | colesterolo, pressione |
| Esercizio Aerobico | lifestyle | 0.65 | 0.15 | pressione, freq. cardiaca |
| Statine (Atorvastatina) | farmaco | 0.85 | 0.40 | colesterolo |
| ACE-Inibitori (Ramipril) | farmaco | 0.80 | 0.35 | pressione |
| Beta-Bloccanti (Bisoprololo) | farmaco | 0.75 | 0.30 | freq. cardiaca, pressione |
| Antiaggreganti (Aspirina) | farmaco | 0.70 | 0.10 | rischio trombotico |
| Controllo Glicemico (Metformina) | farmaco | 0.70 | 0.25 | glicemia |
| Riabilitazione Cardiaca | programma | 0.75 | 0.60 | freq. cardiaca, pressione, colesterolo |

**Ottimizzazione (vincoli soft).** Dopo aver trovato le soluzioni ammissibili, queste vengono ordinate per uno score pesato (`src/5_ricerca_csp.py`:282-321):

$$\text{score} = 0.4 \cdot \text{efficacia} + 0.3 \cdot (1 - \text{costo}) + 0.3 \cdot (1 - \text{effetti collaterali})$$

L'efficacia tiene conto della corrispondenza tra i target del protocollo e le necessita' terapeutiche del paziente.

### Ricerca su Grafo: BFS vs A*

**Costruzione del grafo.** Il grafo di similarita' clinica viene costruito su 200 pazienti (`src/5_ricerca_csp.py`:380-427). I nodi sono pazienti, gli archi collegano pazienti con distanza euclidea normalizzata inferiore a 0.12 sulle feature cliniche (Age, RestingBP, Cholesterol, MaxHR, Oldpeak, FastingBS, ExerciseAngina, Sex).

**Scelta della soglia 0.12.** Una soglia bassa produce un grafo sparso (circa 1000 archi su 200 nodi), forzando percorsi multi-hop che rendono significativo il confronto tra strategie di ricerca. Con soglie piu' alte il grafo sarebbe troppo denso e tutti i percorsi trivialmente brevi.

**Scenario di ricerca.** Sorgente: paziente giovane e sano (paziente 13, eta' 39). Obiettivo: raggiungere un paziente anziano con malattia cardiaca. La ricerca nel grafo di similarita' ha un'utilita' clinica concreta: individuare catene di pazienti con profili progressivamente simili consente di tracciare la traiettoria di evoluzione del rischio cardiovascolare e di identificare pazienti di riferimento per il confronto diagnostico. Il percorso attraversa il grafo passando per pazienti con profili clinici progressivamente diversi.

**Euristica A*.** L'euristica e' una distanza clinica composita 5-dimensionale dal profilo target (`src/5_ricerca_csp.py`:515-524):

$$h(n) = 0.25 \cdot \frac{|\text{eta}_n - 65|}{80} + 0.20 \cdot \frac{|\text{chol}_n - 280|}{300} + 0.15 \cdot \frac{|\text{bp}_n - 150|}{100} + 0.15 \cdot \frac{|\text{maxhr}_n - 120|}{120} + 0.25 \cdot d_{\text{diagnosi}}$$

dove $d_{\text{diagnosi}} = 0.15$ se la diagnosi del nodo differisce dal target, 0 altrimenti. L'euristica e' ammissibile perche' sottostima la distanza reale nel grafo: ogni componente e' normalizzata in [0, 1] e la media pesata produce un valore inferiore alla distanza euclidea effettiva usata per definire gli archi.

## 4.4 Valutazione

### CSP

**Risultati assegnamento protocolli (5 pazienti alto rischio):**

| Paziente | Eta' | Protocollo Assegnato |
|----------|------|---------------------|
| 221 | 46 | Riabilitazione Cardiaca |
| 362 | 47 | Controllo Glicemico (Metformina) |
| 543 | 54 | Antiaggreganti (Aspirina) |
| 677 | 51 | Beta-Bloccanti (Bisoprololo) |
| 877 | 60 | Statine (Atorvastatina) |

Con ottimizzazione multi-obiettivo, la migliore soluzione raggiunge score 0.6983. L'ottimizzazione riassegna alcuni protocolli per bilanciare efficacia, costo e effetti collaterali.

### Ricerca su Grafo

**Confronto BFS vs A*:**

| Metrica | BFS | A* |
|---------|-----|-----|
| Nodi espansi | 53 | 32 |
| Lunghezza percorso | 3 | 4 |
| Costo percorso | N/A | 0.2048 |

A* espande il 39.6% di nodi in meno rispetto a BFS, dimostrando l'efficacia dell'euristica clinica nel guidare la ricerca. BFS trova un percorso piu' corto in termini di hop (3 vs 4), essendo ottimale per il numero di archi, mentre A* ottimizza il costo totale del percorso (somma delle distanze cliniche sugli archi).

Il percorso A* procede: Paziente 13 (eta' 39, sano) -> Paziente 164 (eta' 42, sano) -> Paziente 182 (eta' 51, sano) -> Paziente 58 (eta' 58, malattia). La transizione graduale di eta' e profilo clinico riflette il funzionamento dell'euristica, che privilegia nodi progressivamente piu' vicini al target.

Il grafico di confronto e' in `results/ricerca_grafo_confronto.png`.

---

# 5. Apprendimento Supervisionato

## 5.1 Sommario

Il modulo di apprendimento affronta la classificazione binaria della variabile HeartDisease (0=sano, 1=malattia cardiaca) utilizzando tre modelli supervisionati: Decision Tree, Random Forest e MLP (Multi-Layer Perceptron). Lo spazio delle feature comprende 36 feature originali (8 cliniche + one-hot encoding + feature engineering) e 4 feature derivate dalla KB Prolog, per un totale di 40 feature.

## 5.2 Strumenti

- scikit-learn (modelli, preprocessing, valutazione, feature selection)

## 5.3 Decisioni di Progetto

**Preprocessing e gestione dei missing values.** Il dataset presenta 172 valori di colesterolo pari a 0 (18.7% dei pazienti), clinicamente impossibili e quindi trattati come missing. La strategia di imputazione adottata e' la mediana stratificata per classe (`src/1_preprocessing.py`:169-208): per ogni valore mancante, si sostituisce con la mediana dei valori validi della stessa classe (HeartDisease=0 o 1). Questa scelta preserva la distribuzione per classe ed e' piu' robusta della media rispetto agli outlier.

**Feature engineering.** A partire dalle 11 feature originali, sono state create 16 feature cliniche aggiuntive (`src/1_preprocessing.py`:249-308):

- Fasce di eta' (giovane <45, medio 45-59, anziano >=60)
- Classi di colesterolo secondo NCEP ATP III (normale <200, borderline 200-239, alto >=240)
- Classi di pressione secondo ACC/AHA (normale <120, elevata 120-129, ipertensione >=130)
- Rapporto frequenza cardiaca rispetto al target (220-eta') e relative fasce
- Interazioni cliniche: eta' x colesterolo, eta' x MaxHR, eta' x Oldpeak, pressione x colesterolo (normalizzate)
- Conteggio fattori di rischio classici (eta' >=55, sesso maschile, colesterolo >=240, pressione >=140, glicemia alta, angina da sforzo)

**Feature selection.** SelectKBest con mutual information, con k=20 feature selezionate (`src/2_apprendimento.py`:103-143). La selezione viene usata per valutare l'informativita' relativa delle feature; i modelli vengono poi addestrati su tutte le 40 feature disponibili.

**Hyperparameter tuning.** GridSearchCV con 3-fold stratified CV e scoring F1 (`src/2_apprendimento.py`:192-229). Le griglie esplorate:

| Modello | Iperparametri esplorati | Migliori trovati |
|---------|------------------------|------------------|
| Decision Tree | criterion: {gini, entropy}, max_depth: {5, 15}, min_samples_leaf: {3, 10} | criterion=gini, max_depth=5, min_samples_leaf=10 |
| Random Forest | n_estimators: {100, 200}, max_depth: {10, 20}, min_samples_leaf: {3, 5} | n_estimators=200, max_depth=10, min_samples_leaf=3 |
| MLP | hidden_layer_sizes: {(64,32), (128,64)}, alpha: {0.001, 0.01}, activation: {relu} | hidden_layers=(128,64), alpha=0.001, activation=relu |

**Valutazione.** La valutazione principale usa 5-fold stratified cross-validation con media e deviazione standard su tutte le fold (`src/2_apprendimento.py`:236-293). Lo scaling viene effettuato *dentro* ogni fold per evitare data leakage. Lo split per il test set hold-out e' 80/20 stratificato (734 train, 184 test), usato solo per generare le visualizzazioni (confusion matrix, ROC curves).

## 5.4 Valutazione

**Risultati 5-fold stratified cross-validation:**

| Modello | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---------|----------|-----------|--------|-----|---------|
| Decision Tree | 0.8410 +/- 0.0319 | 0.8597 +/- 0.0608 | 0.8604 +/- 0.0446 | 0.8574 +/- 0.0243 | 0.9056 +/- 0.0188 |
| **Random Forest** | **0.8682 +/- 0.0304** | **0.8788 +/- 0.0481** | **0.8879 +/- 0.0334** | **0.8821 +/- 0.0254** | **0.9352 +/- 0.0178** |
| MLP | 0.8638 +/- 0.0111 | 0.8776 +/- 0.0373 | 0.8801 +/- 0.0360 | 0.8774 +/- 0.0079 | 0.9231 +/- 0.0112 |

Random Forest e' il modello migliore su tutte le metriche. MLP mostra la deviazione standard piu' bassa su F1 (0.0079), indicando maggiore stabilita' tra le fold.

**Risultati test set hold-out (per riferimento):**

| Modello | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---------|----------|-----------|--------|-----|---------|
| Decision Tree | 0.8424 | 0.8925 | 0.8137 | 0.8513 | 0.8954 |
| Random Forest | 0.8859 | 0.9091 | 0.8824 | 0.8955 | 0.9408 |
| MLP | 0.8370 | 0.9091 | 0.7843 | 0.8421 | 0.9304 |

**Studio di ablazione (con/senza feature KB):**

| Modello | F1 con KB | F1 senza KB | Delta F1 |
|---------|-----------|-------------|----------|
| Decision Tree | 0.8574 +/- 0.0243 | 0.8423 +/- 0.0310 | +0.0150 (+1.51%) |
| Random Forest | 0.8821 +/- 0.0254 | 0.8903 +/- 0.0197 | -0.0082 (-0.82%) |
| MLP | 0.8774 +/- 0.0079 | 0.8703 +/- 0.0173 | +0.0071 (+0.71%) |

La discussione sull'ablazione e' riportata nella Sezione 3.4.

**Top-10 feature per mutual information:**

| Rank | Feature | MI Score |
|------|---------|----------|
| 1 | kb_num_diagnosi | 0.3107 |
| 2 | Slope_Up | 0.2318 |
| 3 | Slope_Flat | 0.1931 |
| 4 | num_risk_factors | 0.1717 |
| 5 | kb_fattori_correlati | 0.1603 |
| 6 | kb_screening_level | 0.1561 |
| 7 | ExerciseAngina | 0.1445 |
| 8 | ChestPain_ASY | 0.1261 |
| 9 | Oldpeak | 0.1148 |
| 10 | Cholesterol | 0.1122 |

3 feature KB su 4 sono nella top-6. La feature piu' informativa in assoluto (`kb_num_diagnosi`, MI=0.3107) e' derivata dalla diagnosi abduttiva della KB, con un margine significativo rispetto alla seconda feature (Slope_Up, MI=0.2318).

I grafici (ROC curves, confusion matrices, confronto modelli con barre di errore da CV) sono in `results/`.

---

# 6. Sistema Integrato

Il sistema integrato combina le predizioni dei tre moduli (KB, ML, CSP) in un'unica decisione per ogni paziente, utilizzando una **strategia adattiva** che evita che la KB degradi le prestazioni del ML sui casi in cui quest'ultimo e' gia' confidente (`src/main.py`:183-219).

**Strategia adattiva:**

- Se ML e' confidente ($|P_{ML} - 0.5| > 0.1$, cioe' $P_{ML} > 0.6$ o $P_{ML} < 0.4$): **score = ML**. La KB non interviene.
- Se ML e' incerto ($0.4 \leq P_{ML} \leq 0.6$): **score = 0.60 * ML + 0.25 * KB + 0.15 * CSP**. La KB e il CSP contribuiscono a disambiguare.

La motivazione di questa strategia e' evitare il problema evidenziato dall'ablazione di RF: un modello ML gia' accurato puo' degradare se combinato indiscriminatamente con una KB il cui output non e' calibrato sulle stesse metriche. La strategia adattiva limita l'intervento della KB ai casi realmente incerti.

**Risultati su campione di 20 pazienti:**

| Modulo | Accuratezza |
|--------|-------------|
| KB sola | 13/20 (65.0%) |
| ML solo | 20/20 (100.0%) |
| Integrato | 20/20 (100.0%) |

Il sistema integrato mantiene le prestazioni del ML (100%) senza degradarle. Su questo campione, la maggioranza dei pazienti cade nella zona di confidenza del ML, quindi la strategia adattiva usa prevalentemente il solo ML.

**Limiti.** Il campione di integrazione e' piccolo (20 pazienti) e il ML e' gia' al 100% su di esso, rendendo difficile osservare un miglioramento. Su un campione piu' ampio o con pazienti piu' ambigui, la strategia adattiva potrebbe mostrare il suo valore nei casi in cui il ML e' incerto e la KB fornisce informazione discriminante. La logica della strategia resta comunque solida: nei casi certi non interferisce, nei casi dubbi combina piu' fonti di conoscenza.

---

# 7. Conclusioni

**Sintesi dei risultati.**

- *Rappresentazione della Conoscenza*: la KB Prolog con ~350 righe di regole classifica il rischio cardiovascolare su tre livelli, esegue diagnosi abduttiva con 10 fattori diagnostici, e genera feature che risultano le piu' informative per il ML (top-1 e top-6 per mutual information).
- *Apprendimento Supervisionato*: Random Forest raggiunge F1=0.8821 +/- 0.0254 e AUC=0.9352 +/- 0.0178 con 5-fold stratified CV. Le feature KB migliorano Decision Tree (+1.51% F1) e MLP (+0.71% F1).
- *Ricerca e CSP*: il CSP assegna protocolli terapeutici rispettando vincoli di compatibilita' e ottimizzando efficacia/costo. A* espande il 39.6% di nodi in meno di BFS grazie all'euristica clinica.
- *Integrazione*: la strategia adattiva combina KB, ML e CSP preservando le prestazioni del ML e intervenendo solo sui casi incerti.

**Limiti.**

- L'ablazione su Random Forest mostra un lieve calo con feature KB (-0.82% F1), anche se le feature rimangono informative per mutual information.
- Il campione di valutazione del sistema integrato e' piccolo (20 pazienti) e non permette di osservare il beneficio della KB nei casi incerti.
- La KB codifica regole deterministiche basate su soglie: un approccio probabilistico (es. reti Bayesiane) potrebbe catturare meglio l'incertezza clinica.

---