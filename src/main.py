"""
main.py - Script Principale che Integra tutti i Moduli

Pipeline circolare KB -> ML -> CSP:
1. Preprocessing dei dati clinici
2. Ragionamento con Knowledge Base (genera feature derivate per ML)
3. Apprendimento Supervisionato (usa feature KB, addestra modello predittivo)
4. Ricerca con CSP (ottimizza protocolli di trattamento)
5. Sistema integrato: score combinato KB + ML + CSP

Ingegneria della Conoscenza - UNIBA 24/25
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

# Aggiungi src al path
SRC_DIR = Path(__file__).parent
BASE_DIR = SRC_DIR.parent
RESULTS_DIR = BASE_DIR / "results"
DATA_DIR = BASE_DIR / "data"
sys.path.insert(0, str(SRC_DIR))

from importlib import import_module


def run_preprocessing():
    """Esegue il preprocessing dei dati"""
    print("\n" + "=" * 60)
    print("   FASE 1: PREPROCESSING")
    print("=" * 60)

    try:
        preprocessing = import_module('1_preprocessing')
        return preprocessing.main()
    except Exception as e:
        print(f"   Errore nel preprocessing: {e}")
        raise


def run_ragionamento():
    """
    Esegue il ragionamento con KB Prolog.
    PRIMA dell'apprendimento per generare le feature derivate dalla KB.
    """
    print("\n" + "=" * 60)
    print("   FASE 2: RAGIONAMENTO CON KNOWLEDGE BASE")
    print("=" * 60)

    try:
        ragionamento = import_module('4_ragionamento')
        return ragionamento.main()
    except Exception as e:
        print(f"   Errore nel ragionamento: {e}")
        raise


def run_apprendimento():
    """
    Esegue l'apprendimento supervisionato.
    Integra automaticamente le feature KB (se disponibili da fase 2).
    """
    print("\n" + "=" * 60)
    print("   FASE 3: APPRENDIMENTO SUPERVISIONATO")
    print("=" * 60)

    try:
        apprendimento = import_module('2_apprendimento')
        return apprendimento.main()
    except Exception as e:
        print(f"   Errore nell'apprendimento: {e}")
        raise


def run_ricerca_csp():
    """Esegue la ricerca con CSP"""
    print("\n" + "=" * 60)
    print("   FASE 4: RICERCA CON CSP")
    print("=" * 60)

    try:
        ricerca = import_module('5_ricerca_csp')
        return ricerca.main()
    except Exception as e:
        print(f"   Errore nella ricerca CSP: {e}")
        raise


def demo_sistema_integrato(model, scaler, feature_cols, kb, csp_solver):
    """
    Dimostra l'integrazione dei tre moduli in un sistema unico:

    Per un campione di pazienti:
    1. KB classifica il rischio con regole mediche
    2. ML predice P(HeartDisease) per ogni paziente
    3. CSP assegna protocolli di trattamento ottimali
    4. Score integrato: KB*0.35 + ML*0.40 + CSP*0.25
    """
    print("\n" + "=" * 60)
    print("   SISTEMA INTEGRATO: KB + ML + CSP")
    print("=" * 60)

    # Carica dati
    df = pd.read_csv(RESULTS_DIR / "training_data.csv")

    # Integra feature KB se presenti
    kb_path = RESULTS_DIR / "kb_derived_features.csv"
    if kb_path.exists():
        kb_feats = pd.read_csv(kb_path)
        kb_cols = [c for c in kb_feats.columns if c.startswith('kb_')]
        if kb_cols:
            df = df.merge(kb_feats, on='patient_id', how='left')
            for col in kb_cols:
                df[col] = df[col].fillna(0).astype(int)

    # Seleziona un campione di pazienti per la demo
    sample_patients = df.sample(n=min(20, len(df)), random_state=42)

    # --- Score KB per ogni paziente ---
    print(f"\n   [KB] Classificazione Rischio (regole Prolog)")
    print("-" * 50)

    kb_scores = {}
    for _, row in sample_patients.iterrows():
        pid = int(row['patient_id'])
        risk = kb.classify_risk(pid)
        # Normalizza rischio a score conservativo (evita di dominare ML sui casi incerti)
        risk_score = {'alto': 0.7, 'moderato': 0.4, 'basso': 0.1}.get(risk, 0.0)
        kb_scores[pid] = risk_score

    # --- Score ML per ogni paziente ---
    print(f"\n   [ML] Predizioni modello (probabilita' malattia)")
    print("-" * 50)

    ml_scores = {}
    available_cols = [c for c in feature_cols if c in df.columns]
    if len(available_cols) == len(feature_cols):
        X_sample = sample_patients[feature_cols].values
        X_sample_scaled = scaler.transform(X_sample)
        ml_probs = model.predict_proba(X_sample_scaled)[:, 1]

        for i, (_, row) in enumerate(sample_patients.iterrows()):
            pid = int(row['patient_id'])
            ml_scores[pid] = float(ml_probs[i])
    else:
        print(f"   ATTENZIONE: feature mancanti, ML scores a 0")
        for _, row in sample_patients.iterrows():
            ml_scores[int(row['patient_id'])] = 0.0

    # --- Score CSP ---
    print(f"\n   [CSP] Assegnamento protocolli di trattamento")
    print("-" * 50)

    # Pazienti ad alto rischio -> CSP per protocolli
    high_risk_pids = [pid for pid, score in kb_scores.items() if score >= 0.5]
    csp_scores = {pid: 0.0 for pid in kb_scores}

    if high_risk_pids and len(high_risk_pids) >= 2:
        try:
            solutions, _, info = csp_solver.solve_csp(
                patient_ids=high_risk_pids[:5],
                num_patients=min(5, len(high_risk_pids)),
                max_solutions=10
            )
            if solutions:
                # Score CSP: 1.0 se il paziente ha un protocollo assegnato
                for slot_name in solutions[0]:
                    pid_from_slot = info[slot_name]['patient_id']
                    csp_scores[pid_from_slot] = 1.0
                    proto_id = solutions[0][slot_name]
                    proto_name = csp_solver.__class__.__name__  # placeholder
                    from importlib import import_module as _imp
                    try:
                        csp_mod = _imp('5_ricerca_csp')
                        proto_name = csp_mod.PROTOCOLLI[proto_id]['nome']
                    except:
                        proto_name = proto_id
        except Exception as e:
            print(f"   CSP integrazione: {e}")

    # --- Score integrato (strategia adattiva) ---
    print(f"\n   [Integrato] Score adattivo (KB come correttore per casi incerti ML)")
    print(f"   Strategia: ML confidente (>0.6 o <0.4) → usa ML")
    print(f"              ML incerto (0.4-0.6) → 0.60*ML + 0.25*KB + 0.15*CSP")
    print("-" * 60)

    integrated_results = []
    n_confident = 0
    n_uncertain = 0
    for _, row in sample_patients.iterrows():
        pid = int(row['patient_id'])
        age = int(row['Age'])
        actual = int(row['HeartDisease'])

        kb_s = kb_scores.get(pid, 0)
        ml_s = ml_scores.get(pid, 0)
        csp_s = csp_scores.get(pid, 0)

        # Integrazione adattiva: KB interviene solo quando ML e' veramente incerto
        if ml_s > 0.6 or ml_s < 0.4:
            # ML e' confidente → usa solo ML (KB non interferisce)
            integrated_score = ml_s
            n_confident += 1
        else:
            # ML e' incerto (0.4-0.6) → KB aiuta con regole mediche
            integrated_score = 0.60 * ml_s + 0.25 * kb_s + 0.15 * csp_s
            n_uncertain += 1

        integrated_results.append({
            'patient_id': pid,
            'age': age,
            'actual': actual,
            'kb_score': kb_s,
            'ml_score': ml_s,
            'csp_score': csp_s,
            'integrated_score': integrated_score
        })

    print(f"   ML confidente: {n_confident} pazienti | ML incerto (KB corregge): {n_uncertain} pazienti")

    # Ordina per score integrato
    integrated_results.sort(key=lambda x: x['integrated_score'], reverse=True)

    # Stampa top pazienti
    for i, r in enumerate(integrated_results[:15], 1):
        sources = []
        if r['kb_score'] > 0:
            risk_label = 'alto' if r['kb_score'] >= 0.8 else ('moderato' if r['kb_score'] >= 0.4 else 'basso')
            sources.append(f"KB:{risk_label}")
        if r['ml_score'] > 0:
            sources.append(f"ML:{r['ml_score']:.2f}")
        if r['csp_score'] > 0:
            sources.append("CSP:trattamento")

        actual_label = "Malattia" if r['actual'] == 1 else "Sano"
        predicted_label = "Rischio" if r['integrated_score'] > 0.5 else "OK"

        print(f"      {i:2d}. Paziente {r['patient_id']:3d} (Eta={r['age']:2d}) "
              f"Score: {r['integrated_score']:.4f}  "
              f"Predetto: {predicted_label:<8} Reale: {actual_label:<10} "
              f"[{', '.join(sources)}]")

    # --- Valutazione integrata ---
    print(f"\n   Valutazione Sistema Integrato:")
    correct = sum(1 for r in integrated_results
                  if (r['integrated_score'] > 0.5) == (r['actual'] == 1))
    total = len(integrated_results)
    print(f"      Accuratezza su campione: {correct}/{total} ({correct/total*100:.1f}%)")

    # Confronto singoli moduli
    kb_correct = sum(1 for r in integrated_results
                     if (r['kb_score'] >= 0.5) == (r['actual'] == 1))
    ml_correct = sum(1 for r in integrated_results
                     if (r['ml_score'] > 0.5) == (r['actual'] == 1))
    print(f"      KB sola:   {kb_correct}/{total} ({kb_correct/total*100:.1f}%)")
    print(f"      ML sola:   {ml_correct}/{total} ({ml_correct/total*100:.1f}%)")
    print(f"      Integrato: {correct}/{total} ({correct/total*100:.1f}%)")

    # --- Salvataggio ---
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / 'confronto_integrato.txt', 'w') as f:
        f.write("CONFRONTO SISTEMA INTEGRATO - DIAGNOSI CARDIACA\n")
        f.write("=" * 70 + "\n\n")

        f.write("Strategia integrazione adattiva:\n")
        f.write("  ML confidente (>0.6 o <0.4): score = ML\n")
        f.write("  ML incerto (0.4-0.6): score = 0.60*ML + 0.25*KB + 0.15*CSP\n\n")

        f.write("Risultati per paziente:\n")
        f.write(f"{'ID':>4} {'Eta':>4} {'KB':>8} {'ML':>8} {'CSP':>8} "
                f"{'Integrato':>10} {'Predetto':>10} {'Reale':>10}\n")
        f.write("-" * 70 + "\n")

        for r in integrated_results:
            actual_label = "Malattia" if r['actual'] == 1 else "Sano"
            predicted_label = "Rischio" if r['integrated_score'] > 0.5 else "OK"
            f.write(f"{r['patient_id']:4d} {r['age']:4d} "
                    f"{r['kb_score']:8.4f} {r['ml_score']:8.4f} {r['csp_score']:8.4f} "
                    f"{r['integrated_score']:10.4f} {predicted_label:>10} {actual_label:>10}\n")

        f.write(f"\nValutazione:\n")
        f.write(f"  KB sola:   {kb_correct}/{total} ({kb_correct/total*100:.1f}%)\n")
        f.write(f"  ML sola:   {ml_correct}/{total} ({ml_correct/total*100:.1f}%)\n")
        f.write(f"  Integrato: {correct}/{total} ({correct/total*100:.1f}%)\n")

    print(f"\n   Confronto salvato in confronto_integrato.txt")


def main():
    """
    Esegue il pipeline completo con ordine:
    1. Preprocessing
    2. Ragionamento (genera feature KB PRIMA del ML)
    3. Apprendimento (usa feature KB)
    4. CSP
    5. Integrazione finale
    """
    print("=" * 60)
    print("   SISTEMA DI DIAGNOSI MALATTIA CARDIACA")
    print("   Progetto Ingegneria della Conoscenza - UNIBA 24/25")
    print("=" * 60)

    try:
        # Fase 1: Preprocessing
        df_training, feature_cols = run_preprocessing()

        # Fase 2: Ragionamento (PRIMA dell'apprendimento per generare feature KB)
        kb = run_ragionamento()

        # Fase 3: Apprendimento (integra automaticamente feature KB)
        model, scaler, feature_cols = run_apprendimento()

        # Fase 4: CSP
        csp_solver = run_ricerca_csp()

        # Fase 5: Demo integrata
        demo_sistema_integrato(model, scaler, feature_cols, kb, csp_solver)

        print("\n" + "=" * 60)
        print("   ESECUZIONE COMPLETATA CON SUCCESSO!")
        print("=" * 60)

    except FileNotFoundError as e:
        print(f"\n   File non trovato: {e}")
        print("   Assicurati che il file heart.csv sia nella cartella 'data/'")
        sys.exit(1)
    except Exception as e:
        print(f"\n   Errore durante l'esecuzione: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
