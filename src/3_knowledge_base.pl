/*
 * 3_knowledge_base.pl - Knowledge Base Prolog per Diagnosi Malattia Cardiaca
 *
 * Questo modulo definisce:
 * - Fatti sui pazienti (dati clinici)
 * - Fatti sugli esami clinici
 * - Fatti sui fattori di rischio
 * - Regole di classificazione del rischio cardiovascolare (linee guida ACC/AHA)
 * - Correlazioni tra fattori di rischio (background knowledge medico)
 * - Diagnosi abduttiva (spiegazione dei fattori che contribuiscono al rischio)
 * - Feature derivate per l'apprendimento automatico
 *
 * Ingegneria della Conoscenza - UNIBA 24/25
 */

/* ============================================================
   FATTI DINAMICI (caricati da Python)
   ============================================================ */

:- dynamic paziente/5.              % paziente(ID, Eta, Sesso, FastingBS, NumRiskFactors)
:- dynamic esame/3.                 % esame(PazID, TipoEsame, Valore)
:- dynamic fattore_rischio/2.       % fattore_rischio(PazID, TipoFattore)
:- dynamic diagnosi_ml/2.           % diagnosi_ml(PazID, Probabilita)

/* ============================================================
   REGOLE BASE - CLASSIFICAZIONE PER ETA' (unificazione)
   ============================================================ */

% Classificazione per fascia di eta'
fascia_eta(PazID, giovane) :-
    paziente(PazID, Eta, _, _, _),
    Eta < 45.

fascia_eta(PazID, medio) :-
    paziente(PazID, Eta, _, _, _),
    Eta >= 45, Eta < 60.

fascia_eta(PazID, anziano) :-
    paziente(PazID, Eta, _, _, _),
    Eta >= 60.

/* ============================================================
   REGOLE CLINICHE - SOGLIE PER ESAMI (linee guida ACC/AHA)
   ============================================================ */

% Colesterolo: soglie NCEP ATP III
colesterolo_normale(PazID) :-
    esame(PazID, cholesterol, Val), Val > 0, Val < 200.

colesterolo_borderline(PazID) :-
    esame(PazID, cholesterol, Val), Val >= 200, Val < 240.

colesterolo_alto(PazID) :-
    esame(PazID, cholesterol, Val), Val >= 240.

% Pressione: soglie ACC/AHA 2017
pressione_normale(PazID) :-
    esame(PazID, resting_bp, Val), Val > 0, Val < 120.

pressione_elevata(PazID) :-
    esame(PazID, resting_bp, Val), Val >= 120, Val < 130.

ipertensione(PazID) :-
    esame(PazID, resting_bp, Val), Val >= 130.

% Frequenza cardiaca massima
maxhr_bassa(PazID) :-
    esame(PazID, max_hr, Val),
    paziente(PazID, Eta, _, _, _),
    Target is 220 - Eta,
    Ratio is Val / Target,
    Ratio < 0.6.

maxhr_normale(PazID) :-
    esame(PazID, max_hr, Val),
    paziente(PazID, Eta, _, _, _),
    Target is 220 - Eta,
    Ratio is Val / Target,
    Ratio >= 0.6, Ratio < 0.85.

% Angina da sforzo con depressione ST significativa
angina_sforzo(PazID) :-
    esame(PazID, exercise_angina, 1),
    esame(PazID, oldpeak, Val),
    Val > 1.0.

% Depressione ST significativa
st_depression_significativa(PazID) :-
    esame(PazID, oldpeak, Val),
    Val > 2.0.

% ST Slope anormale (Flat o Down sono indicatori di rischio)
st_slope_anormale(PazID) :-
    esame(PazID, st_slope, flat).

st_slope_anormale(PazID) :-
    esame(PazID, st_slope, down).

% Dolore toracico asintomatico (tipo piu' pericoloso: spesso coronaropatia)
dolore_asintomatico(PazID) :-
    esame(PazID, chest_pain, asy).

% Glicemia a digiuno elevata (indicatore diabete)
diabete_probabile(PazID) :-
    paziente(PazID, _, _, 1, _).

/* ============================================================
   CORRELAZIONI TRA FATTORI DI RISCHIO (background knowledge)
   ============================================================ */

% Correlazioni cliniche note (bidirezionali)
correlazione(ipertensione, colesterolo_alto).
correlazione(colesterolo_alto, ipertensione).
correlazione(diabete, colesterolo_alto).
correlazione(colesterolo_alto, diabete).
correlazione(ipertensione, diabete).
correlazione(diabete, ipertensione).
correlazione(eta_avanzata, ipertensione).
correlazione(eta_avanzata, colesterolo_alto).
correlazione(sesso_maschile, rischio_coronarico).
correlazione(angina, st_depression).
correlazione(st_depression, angina).
correlazione(diabete, rischio_coronarico).

% Due fattori sono correlati (inferenza diretta)
fattori_correlati(F1, F2) :-
    correlazione(F1, F2).

/* ============================================================
   CLASSIFICAZIONE DEL RISCHIO CARDIOVASCOLARE
   (inferenza multi-livello basata su linee guida ACC/AHA)
   ============================================================ */

% Rischio ALTO: almeno 3 dei seguenti fattori
rischio_alto(PazID) :-
    paziente(PazID, Eta, _, _, _),
    Eta > 55,
    colesterolo_alto(PazID),
    ipertensione(PazID).

rischio_alto(PazID) :-
    angina_sforzo(PazID),
    st_slope_anormale(PazID).

rischio_alto(PazID) :-
    dolore_asintomatico(PazID),
    colesterolo_alto(PazID),
    fascia_eta(PazID, anziano).

rischio_alto(PazID) :-
    paziente(PazID, _, _, _, NumRisk),
    NumRisk >= 4.

% Rischio MODERATO: 2 fattori presenti
rischio_moderato(PazID) :-
    \+ rischio_alto(PazID),
    paziente(PazID, _, _, _, NumRisk),
    NumRisk >= 2, NumRisk < 4.

rischio_moderato(PazID) :-
    \+ rischio_alto(PazID),
    colesterolo_borderline(PazID),
    pressione_elevata(PazID).

% Rischio BASSO: pochi fattori presenti
rischio_basso(PazID) :-
    \+ rischio_alto(PazID),
    \+ rischio_moderato(PazID).

% Livello rischio unificato
livello_rischio(PazID, alto) :- rischio_alto(PazID), !.
livello_rischio(PazID, moderato) :- rischio_moderato(PazID), !.
livello_rischio(PazID, basso) :- rischio_basso(PazID).

/* ============================================================
   REGOLE DI SCREENING - RACCOMANDAZIONI CLINICHE
   (inferenza multi-livello: fattori -> rischio -> screening)
   ============================================================ */

% Raccomandazione screening avanzato per pazienti ad alto rischio
raccomanda_screening(PazID, angiografia) :-
    rischio_alto(PazID),
    angina_sforzo(PazID).

raccomanda_screening(PazID, stress_test) :-
    rischio_alto(PazID),
    \+ angina_sforzo(PazID).

raccomanda_screening(PazID, ecg_periodico) :-
    rischio_moderato(PazID).

raccomanda_screening(PazID, controllo_annuale) :-
    rischio_basso(PazID).

/* ============================================================
   DIAGNOSI ABDUTTIVA
   ============================================================

   Dato un paziente classificato ad alto rischio, spiega QUALI
   fattori contribuiscono alla classificazione.
   Analogia con la diagnosi nel progetto film (perche' nessuna
   raccomandazione? -> perche' alto rischio?).
   ============================================================ */

% Diagnosi: perche' il paziente e' ad alto rischio?
diagnosi_rischio(PazID, eta_avanzata) :-
    paziente(PazID, Eta, _, _, _),
    Eta > 55.

diagnosi_rischio(PazID, colesterolo_elevato(Val)) :-
    esame(PazID, cholesterol, Val),
    Val >= 240.

diagnosi_rischio(PazID, ipertensione(Val)) :-
    esame(PazID, resting_bp, Val),
    Val >= 130.

diagnosi_rischio(PazID, glicemia_alta) :-
    diabete_probabile(PazID).

diagnosi_rischio(PazID, angina_da_sforzo) :-
    esame(PazID, exercise_angina, 1).

diagnosi_rischio(PazID, st_slope_patologico) :-
    st_slope_anormale(PazID).

diagnosi_rischio(PazID, depressione_st(Val)) :-
    esame(PazID, oldpeak, Val),
    Val > 1.0.

diagnosi_rischio(PazID, dolore_toracico_asintomatico) :-
    dolore_asintomatico(PazID).

diagnosi_rischio(PazID, sesso_maschile) :-
    paziente(PazID, _, 1, _, _).

diagnosi_rischio(PazID, frequenza_cardiaca_bassa) :-
    maxhr_bassa(PazID).

/* ============================================================
   PROFILO TIPICO - PATTERN RECOGNITION BASATO SU REGOLE
   ============================================================ */

% Profilo tipico: paziente con pattern classico di malattia coronarica
profilo_tipico_coronaropatia(PazID) :-
    paziente(PazID, _, 1, _, _),  % maschio
    fascia_eta(PazID, anziano),
    dolore_asintomatico(PazID),
    st_slope_anormale(PazID).

profilo_tipico_coronaropatia(PazID) :-
    angina_sforzo(PazID),
    colesterolo_alto(PazID),
    ipertensione(PazID).

/* ============================================================
   SCREENING LEVEL - INFERENZA MULTI-LIVELLO
   (fattori → rischio → livello screening: catena inferenziale)
   ============================================================ */

% screening_level(PazID, Level): 0=controllo_annuale, 1=ecg, 2=stress_test, 3=angiografia
screening_level(PazID, 3) :-
    rischio_alto(PazID),
    angina_sforzo(PazID), !.

screening_level(PazID, 2) :-
    rischio_alto(PazID), !.

screening_level(PazID, 1) :-
    rischio_moderato(PazID), !.

screening_level(_, 0).

/* ============================================================
   CONTEGGIO DIAGNOSI ABDUTTIVA
   Helper per contare quanti fattori diagnostici sono presenti.
   Codifica l'output della diagnosi abduttiva come feature numerica.
   ============================================================ */

% Fattori diagnostici individuali (predicati booleani per conteggio)
ha_fattore_diag(PazID, eta_avanzata) :- paziente(PazID, Eta, _, _, _), Eta > 55.
ha_fattore_diag(PazID, colesterolo_elevato) :- esame(PazID, cholesterol, Val), Val >= 240.
ha_fattore_diag(PazID, ipertensione) :- esame(PazID, resting_bp, Val), Val >= 130.
ha_fattore_diag(PazID, glicemia_alta) :- diabete_probabile(PazID).
ha_fattore_diag(PazID, angina) :- esame(PazID, exercise_angina, 1).
ha_fattore_diag(PazID, st_slope_pat) :- st_slope_anormale(PazID).
ha_fattore_diag(PazID, depressione_st) :- esame(PazID, oldpeak, Val), Val > 1.0.
ha_fattore_diag(PazID, dolore_asint) :- dolore_asintomatico(PazID).
ha_fattore_diag(PazID, sesso_maschile) :- paziente(PazID, _, 1, _, _).
ha_fattore_diag(PazID, hr_bassa) :- maxhr_bassa(PazID).

% Conta i fattori diagnostici presenti per un paziente
conta_diagnosi(PazID, N) :-
    findall(F, ha_fattore_diag(PazID, F), Fattori),
    length(Fattori, N).

/* ============================================================
   CONTEGGIO COPPIE DI FATTORI CORRELATI CO-PRESENTI
   Cattura interazioni cliniche note (background knowledge medico).
   ML con poche righe fatica ad apprendere queste interazioni.
   ============================================================ */

% Coppie di condizioni cliniche co-presenti (non simmetriche, contate una volta)
coppia_presente(PazID, ipertensione_diabete) :-
    ipertensione(PazID), diabete_probabile(PazID).
coppia_presente(PazID, diabete_colesterolo) :-
    diabete_probabile(PazID), colesterolo_alto(PazID).
coppia_presente(PazID, eta_ipertensione) :-
    paziente(PazID, Eta, _, _, _), Eta > 55, ipertensione(PazID).
coppia_presente(PazID, eta_colesterolo) :-
    paziente(PazID, Eta, _, _, _), Eta > 55, colesterolo_alto(PazID).
coppia_presente(PazID, angina_st) :-
    esame(PazID, exercise_angina, 1), st_slope_anormale(PazID).
coppia_presente(PazID, ipertensione_colesterolo) :-
    ipertensione(PazID), colesterolo_alto(PazID).

% Conta le coppie di fattori correlati co-presenti
conta_coppie_correlate(PazID, N) :-
    findall(C, coppia_presente(PazID, C), Coppie),
    length(Coppie, N).

/* ============================================================
   FEATURE DERIVATE PER IL MACHINE LEARNING
   ============================================================

   Queste regole derivano feature dalla KB,
   che vengono poi usate come colonne aggiuntive nel modulo di
   apprendimento. Crea integrazione reale tra ragionamento e ML.
   ============================================================ */

% Feature: livello di screening raccomandato (0-3, inferenza multi-livello)
is_screening_level(PazID, Level) :- screening_level(PazID, Level).

% Feature: numero diagnosi abduttive (0-10, conta fattori diagnostici)
is_num_diagnosi(PazID, N) :- conta_diagnosi(PazID, N).

% Feature: numero coppie correlate co-presenti (0-6, interazioni cliniche)
is_num_coppie_correlate(PazID, N) :- conta_coppie_correlate(PazID, N).

% Feature: paziente con profilo tipico coronaropatia
is_profilo_tipico(PazID, 1) :- profilo_tipico_coronaropatia(PazID), !.
is_profilo_tipico(_, 0).

/* ============================================================
   ESEMPI DI UTILIZZO
   ============================================================

   ?- livello_rischio(1, Livello).
   ?- diagnosi_rischio(1, Causa).
   ?- raccomanda_screening(1, Tipo).
   ?- is_rischio_alto(1, V).
   ?- fattori_correlati(ipertensione, X).

   ============================================================ */
