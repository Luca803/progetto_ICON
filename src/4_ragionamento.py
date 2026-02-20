"""
4_ragionamento.py - Interfaccia Python-Prolog per Ragionamento Medico

Questo modulo:
- Carica i dati dei pazienti nella Knowledge Base Prolog
- Esegue query con inferenza reale (unificazione, backtracking)
- Classifica il livello di rischio cardiovascolare con regole ACC/AHA
- Esegue diagnosi abduttiva (spiega PERCHE' un paziente e' ad alto rischio)
- Deriva feature dalla KB per il modulo di apprendimento (integrazione KB->ML)

Richiede SWI-Prolog installato e pyswip. Se non disponibile, il modulo
segnala l'errore e non usa un fallback Python (l'uso di Prolog e' fondamentale
per dimostrare la componente di ragionamento del progetto).

Ingegneria della Conoscenza - UNIBA 24/25
"""

import pandas as pd
import numpy as np
from pathlib import Path

# Importa pyswip - se non disponibile, errore chiaro
try:
    from pyswip import Prolog
    PROLOG_AVAILABLE = True
except ImportError:
    PROLOG_AVAILABLE = False
    print("=" * 60)
    print("ERRORE: pyswip non installato o SWI-Prolog non trovato.")
    print("Il modulo di ragionamento richiede SWI-Prolog.")
    print("Installazione:")
    print("  1. sudo pacman -S swi-prolog    (Arch/Manjaro)")
    print("  2. pip install pyswip")
    print("=" * 60)

# Percorsi
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
SRC_DIR = Path(__file__).parent
RESULTS_DIR = BASE_DIR / "results"


class KnowledgeBaseRagionamento:
    """
    Classe per gestire la Knowledge Base Prolog per diagnosi cardiaca.

    Funzionalita' principali:
    1. Popolamento KB con fatti dal dataset clinico
    2. Query con inferenza reale: classificazione rischio, screening
    3. Diagnosi abduttiva: spiega i fattori di rischio
    4. Derivazione feature per il modulo ML (integrazione KB -> Apprendimento)
    """

    def __init__(self):
        self.df = None
        self.kb_features = None

        if not PROLOG_AVAILABLE:
            raise RuntimeError(
                "SWI-Prolog/pyswip non disponibile. "
                "Installare SWI-Prolog e pyswip per il modulo di ragionamento."
            )

        self.prolog = Prolog()
        self._load_prolog_kb()

    def _load_prolog_kb(self):
        """Carica la Knowledge Base Prolog"""
        kb_path = SRC_DIR / "3_knowledge_base.pl"
        if kb_path.exists():
            self.prolog.consult(str(kb_path))
            print("   Knowledge Base Prolog caricata")
        else:
            raise FileNotFoundError(f"Knowledge Base non trovata: {kb_path}")

    def load_data(self):
        """Carica i dati preprocessati dei pazienti"""
        print("   Caricamento dati per Knowledge Base...")

        self.df = pd.read_csv(RESULTS_DIR / "training_data.csv")

        print(f"   {len(self.df)} pazienti caricati")

        # Popola la KB Prolog con i fatti
        self._populate_prolog_kb()

    def _populate_prolog_kb(self):
        """
        Popola la KB Prolog con fatti dal dataset clinico.

        Fatti asseriti per ogni paziente:
        - paziente(ID, Eta, Sesso, FastingBS, NumRiskFactors)
        - esame(PazID, TipoEsame, Valore) per ogni esame clinico
        """
        print("   Popolamento KB Prolog con fatti clinici...")

        count = 0
        for _, row in self.df.iterrows():
            pid = int(row['patient_id'])
            age = int(row['Age'])
            sex = int(row['Sex'])
            fbs = int(row['FastingBS'])
            num_risk = int(row['num_risk_factors'])

            try:
                # Fatto principale del paziente
                self.prolog.assertz(
                    f"paziente({pid}, {age}, {sex}, {fbs}, {num_risk})"
                )

                # Esami clinici
                chol = float(row['Cholesterol'])
                bp = float(row['RestingBP'])
                maxhr = float(row['MaxHR'])
                oldpeak = float(row['Oldpeak'])
                angina = int(row['ExerciseAngina'])

                self.prolog.assertz(f"esame({pid}, cholesterol, {chol:.1f})")
                self.prolog.assertz(f"esame({pid}, resting_bp, {bp:.1f})")
                self.prolog.assertz(f"esame({pid}, max_hr, {maxhr:.1f})")
                self.prolog.assertz(f"esame({pid}, oldpeak, {oldpeak:.1f})")
                self.prolog.assertz(f"esame({pid}, exercise_angina, {angina})")

                # Tipo dolore toracico (determina dal one-hot)
                if row.get('ChestPain_ASY', 0) == 1:
                    self.prolog.assertz(f"esame({pid}, chest_pain, asy)")
                elif row.get('ChestPain_ATA', 0) == 1:
                    self.prolog.assertz(f"esame({pid}, chest_pain, ata)")
                elif row.get('ChestPain_NAP', 0) == 1:
                    self.prolog.assertz(f"esame({pid}, chest_pain, nap)")
                elif row.get('ChestPain_TA', 0) == 1:
                    self.prolog.assertz(f"esame({pid}, chest_pain, ta)")

                # ST Slope (determina dal one-hot)
                if row.get('Slope_Flat', 0) == 1:
                    self.prolog.assertz(f"esame({pid}, st_slope, flat)")
                elif row.get('Slope_Down', 0) == 1:
                    self.prolog.assertz(f"esame({pid}, st_slope, down)")
                elif row.get('Slope_Up', 0) == 1:
                    self.prolog.assertz(f"esame({pid}, st_slope, up)")

                count += 1
            except Exception:
                pass

        print(f"   {count} pazienti aggiunti alla KB Prolog")

    def classify_risk(self, patient_id):
        """
        Classifica il livello di rischio di un paziente con inferenza Prolog.
        Usa la regola livello_rischio (backward chaining multi-livello).
        """
        try:
            query = f"livello_rischio({patient_id}, Livello)"
            results = list(self.prolog.query(query))
            if results:
                return str(results[0]['Livello'])
        except Exception as e:
            print(f"   Errore classificazione rischio: {e}")
        return 'sconosciuto'

    def get_screening_recommendation(self, patient_id):
        """
        Ottiene la raccomandazione di screening per un paziente.
        Usa la regola raccomanda_screening (inferenza multi-livello).
        """
        try:
            query = f"raccomanda_screening({patient_id}, Tipo)"
            results = list(self.prolog.query(query))
            return [str(r['Tipo']) for r in results]
        except Exception as e:
            print(f"   Errore screening: {e}")
            return []

    def diagnose_patient(self, patient_id):
        """
        Esegue diagnosi abduttiva: spiega PERCHE' il paziente ha
        il livello di rischio che ha, elencando i fattori contribuenti.
        """
        try:
            query = f"diagnosi_rischio({patient_id}, Causa)"
            results = list(self.prolog.query(query))
            return [str(r['Causa']) for r in results]
        except Exception as e:
            print(f"   Errore diagnosi: {e}")
            return []

    def check_correlations(self, factor):
        """Verifica le correlazioni note per un fattore di rischio"""
        try:
            query = f"fattori_correlati({factor}, X)"
            results = list(self.prolog.query(query))
            return [str(r['X']) for r in results]
        except Exception as e:
            print(f"   Errore correlazioni: {e}")
            return []

    def derive_kb_features(self):
        """
        Deriva feature dalla KB per ogni paziente tramite query Prolog.

        Feature derivate (codificano inferenza multi-livello):
        - kb_screening_level (0-3): livello screening raccomandato
          Sintetizza catena: fattori → rischio → screening
        - kb_num_diagnosi (0-10): quanti fattori dalla diagnosi abduttiva
          Conta output dell'abduzione Prolog
        - kb_fattori_correlati (0-6): coppie di fattori correlati co-presenti
          Cattura interazioni cliniche note (background knowledge medico)
        - kb_profilo_tipico (0/1): pattern classico coronaropatia

        Queste feature vengono aggiunte al dataset di training per creare
        una integrazione reale tra ragionamento Prolog e apprendimento ML.
        """
        print("   Derivazione feature dalla Knowledge Base...")

        features = []
        for _, row in self.df.iterrows():
            pid = int(row['patient_id'])
            feat = {'patient_id': pid}

            # kb_screening_level: livello screening (0-3) da inferenza multi-livello
            try:
                results = list(self.prolog.query(f"is_screening_level({pid}, V)"))
                feat['kb_screening_level'] = int(results[0]['V']) if results else 0
            except Exception:
                feat['kb_screening_level'] = 0

            # kb_num_diagnosi: conteggio fattori diagnostici abduttivi (0-10)
            try:
                results = list(self.prolog.query(f"is_num_diagnosi({pid}, V)"))
                feat['kb_num_diagnosi'] = int(results[0]['V']) if results else 0
            except Exception:
                feat['kb_num_diagnosi'] = 0

            # kb_fattori_correlati: coppie di fattori correlati co-presenti (0-6)
            try:
                results = list(self.prolog.query(f"is_num_coppie_correlate({pid}, V)"))
                feat['kb_fattori_correlati'] = int(results[0]['V']) if results else 0
            except Exception:
                feat['kb_fattori_correlati'] = 0

            # kb_profilo_tipico: pattern classico coronaropatia (0/1)
            try:
                results = list(self.prolog.query(f"is_profilo_tipico({pid}, V)"))
                feat['kb_profilo_tipico'] = int(results[0]['V']) if results else 0
            except Exception:
                feat['kb_profilo_tipico'] = 0

            features.append(feat)

        self.kb_features = pd.DataFrame(features)

        # Statistiche feature derivate
        kb_cols = [c for c in self.kb_features.columns if c.startswith('kb_')]
        print(f"   {len(kb_cols)} feature derivate dalla KB:")
        for col in kb_cols:
            vals = self.kb_features[col]
            if vals.max() <= 1:
                n_positive = (vals == 1).sum()
                print(f"      {col}: {n_positive} pazienti positivi su {len(self.kb_features)}")
            else:
                print(f"      {col}: media={vals.mean():.2f}, min={vals.min()}, max={vals.max()}")

        # Salva feature derivate
        RESULTS_DIR.mkdir(exist_ok=True)
        self.kb_features.to_csv(RESULTS_DIR / 'kb_derived_features.csv', index=False)
        print(f"   Feature KB salvate in kb_derived_features.csv")

        return self.kb_features


def demo_ragionamento():
    """Demo del sistema di ragionamento con inferenza reale"""
    print("=" * 60)
    print("   DEMO RAGIONAMENTO CON KNOWLEDGE BASE")
    print("=" * 60)

    # Inizializza KB
    kb = KnowledgeBaseRagionamento()
    kb.load_data()

    # --- Classificazione rischio per campione di pazienti ---
    print(f"\n   Classificazione Rischio Cardiovascolare")
    print("-" * 50)

    risk_counts = {'alto': 0, 'moderato': 0, 'basso': 0}
    sample_results = []

    for pid in range(1, min(len(kb.df) + 1, 21)):  # primi 20 pazienti
        risk = kb.classify_risk(pid)
        risk_counts[risk] = risk_counts.get(risk, 0) + 1
        row = kb.df[kb.df['patient_id'] == pid].iloc[0]
        sample_results.append({
            'patient_id': pid,
            'age': int(row['Age']),
            'risk': risk,
            'actual': int(row['HeartDisease'])
        })
        if pid <= 10:
            print(f"      Paziente {pid:3d}: Eta={int(row['Age']):2d}, "
                  f"Rischio={risk:<10} | Reale={'Malattia' if row['HeartDisease']==1 else 'Sano'}")

    # Classificazione completa per statistiche
    print(f"\n   Classificazione rischio su primi 20 pazienti:")
    for level, count in risk_counts.items():
        print(f"      {level}: {count}")

    # --- Diagnosi abduttiva per pazienti ad alto rischio ---
    print(f"\n   Diagnosi Abduttiva (pazienti ad alto rischio)")
    print("-" * 50)

    high_risk_patients = [r for r in sample_results if r['risk'] == 'alto']
    for patient in high_risk_patients[:5]:
        pid = patient['patient_id']
        diagnosi = kb.diagnose_patient(pid)
        print(f"      Paziente {pid} (Eta={patient['age']}):")
        if diagnosi:
            for d in diagnosi[:5]:
                print(f"         -> {d}")
        else:
            print(f"         Nessuna causa specifica identificata")

    # --- Raccomandazioni screening ---
    print(f"\n   Raccomandazioni Screening")
    print("-" * 50)

    for patient in sample_results[:10]:
        pid = patient['patient_id']
        screening = kb.get_screening_recommendation(pid)
        if screening:
            print(f"      Paziente {pid}: {', '.join(screening)}")

    # --- Correlazioni tra fattori ---
    print(f"\n   Correlazioni tra Fattori di Rischio")
    print("-" * 50)
    for factor in ['ipertensione', 'diabete', 'colesterolo_alto']:
        corr = kb.check_correlations(factor)
        if corr:
            print(f"      {factor} -> {', '.join(corr)}")

    # --- Scenario sintetico per diagnosi abduttiva ---
    print(f"\n   Scenario Controllato: Paziente Sintetico ad Alto Rischio")
    print("-" * 50)
    try:
        # Paziente sintetico: maschio, 65 anni, tutti i fattori di rischio
        kb.prolog.assertz("paziente(9999, 65, 1, 1, 5)")
        kb.prolog.assertz("esame(9999, cholesterol, 280.0)")
        kb.prolog.assertz("esame(9999, resting_bp, 160.0)")
        kb.prolog.assertz("esame(9999, max_hr, 90.0)")
        kb.prolog.assertz("esame(9999, oldpeak, 2.5)")
        kb.prolog.assertz("esame(9999, exercise_angina, 1)")
        kb.prolog.assertz("esame(9999, chest_pain, asy)")
        kb.prolog.assertz("esame(9999, st_slope, flat)")

        risk = kb.classify_risk(9999)
        diagnosi = kb.diagnose_patient(9999)
        screening = kb.get_screening_recommendation(9999)

        print(f"      Paziente sintetico 9999: maschio, 65 anni")
        print(f"      Colesterolo=280, BP=160, MaxHR=90, Oldpeak=2.5")
        print(f"      Rischio: {risk}")
        print(f"      Cause:")
        for d in diagnosi:
            print(f"         -> {d}")
        print(f"      Screening: {', '.join(screening)}")
    except Exception as e:
        print(f"      Errore scenario sintetico: {e}")

    # --- Feature derivate dalla KB ---
    print(f"\n   Derivazione Feature KB per ML")
    print("-" * 50)
    kb_features = kb.derive_kb_features()

    # --- Salva risultati ---
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / 'ragionamento_demo.txt', 'w') as f:
        f.write("RAGIONAMENTO CON KNOWLEDGE BASE PROLOG - DIAGNOSI CARDIACA\n")
        f.write("=" * 60 + "\n\n")

        f.write("Classificazione Rischio (primi 20 pazienti):\n")
        for r in sample_results:
            f.write(f"  Paziente {r['patient_id']:3d}: Eta={r['age']:2d}, "
                    f"Rischio={r['risk']:<10}, "
                    f"Reale={'Malattia' if r['actual']==1 else 'Sano'}\n")
        f.write("\n")

        f.write("Diagnosi Abduttiva (pazienti alto rischio):\n")
        for patient in high_risk_patients[:5]:
            pid = patient['patient_id']
            diagnosi = kb.diagnose_patient(pid)
            f.write(f"  Paziente {pid} (Eta={patient['age']}):\n")
            for d in diagnosi[:5]:
                f.write(f"    -> {d}\n")
        f.write("\n")

        f.write("Correlazioni tra Fattori di Rischio:\n")
        for factor in ['ipertensione', 'diabete', 'colesterolo_alto', 'eta_avanzata']:
            corr = kb.check_correlations(factor)
            if corr:
                f.write(f"  {factor} -> {', '.join(corr)}\n")
        f.write("\n")

        f.write("Feature KB derivate:\n")
        kb_cols = [c for c in kb_features.columns if c.startswith('kb_')]
        for col in kb_cols:
            n_pos = (kb_features[col] == 1).sum()
            f.write(f"  {col}: {n_pos}/{len(kb_features)} pazienti\n")

    print("\n   Risultati salvati in ragionamento_demo.txt")

    print("\n" + "=" * 60)
    print("   DEMO RAGIONAMENTO COMPLETATA!")
    print("=" * 60)

    return kb


def main():
    """Esegue il modulo di ragionamento"""
    return demo_ragionamento()


if __name__ == "__main__":
    main()
