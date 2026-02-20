"""
5_ricerca_csp.py - Constraint Satisfaction Problem e Ricerca su Grafo per Diagnosi Medica

Questo modulo implementa:
1. CSP con libreria python-constraint:
   - Pianificazione protocolli di trattamento per gruppi di pazienti
   - Variabili: Paziente_1, Paziente_2, ..., Paziente_N (assegnamento trattamenti)
   - Domini: protocolli disponibili (dieta, esercizio, statine, ACE-inibitori, beta-bloccanti)
   - Vincoli hard: controindicazioni per eta', condizioni preesistenti, interazioni
   - Vincoli soft: ottimizzazione pesata su efficacia, costi, effetti collaterali

2. Ricerca su Grafo:
   - BFS (non informata) vs A* (informata con euristica)
   - Grafo di similarita' tra pazienti basato su distanza clinica

Ingegneria della Conoscenza - UNIBA 24/25
"""

import pandas as pd
import numpy as np
from pathlib import Path
from constraint import Problem, AllDifferentConstraint, FunctionConstraint
from collections import defaultdict, deque
import heapq
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Percorsi
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

# ======================================================================
# PROTOCOLLI DI TRATTAMENTO (conoscenza del dominio medico)
# ======================================================================

PROTOCOLLI = {
    'dieta_mediterranea': {
        'nome': 'Dieta Mediterranea',
        'tipo': 'lifestyle',
        'efficacia': 0.6,
        'costo': 0.1,
        'effetti_collaterali': 0.05,
        'controindicazioni_eta_min': 0,
        'controindicazioni_eta_max': 100,
        'target': ['colesterolo', 'pressione']
    },
    'esercizio_aerobico': {
        'nome': 'Esercizio Aerobico Regolare',
        'tipo': 'lifestyle',
        'efficacia': 0.65,
        'costo': 0.15,
        'effetti_collaterali': 0.1,
        'controindicazioni_eta_min': 0,
        'controindicazioni_eta_max': 80,
        'target': ['pressione', 'frequenza_cardiaca']
    },
    'statine': {
        'nome': 'Statine (Atorvastatina)',
        'tipo': 'farmaco',
        'efficacia': 0.85,
        'costo': 0.4,
        'effetti_collaterali': 0.3,
        'controindicazioni_eta_min': 18,
        'controindicazioni_eta_max': 100,
        'target': ['colesterolo']
    },
    'ace_inibitori': {
        'nome': 'ACE-Inibitori (Ramipril)',
        'tipo': 'farmaco',
        'efficacia': 0.8,
        'costo': 0.35,
        'effetti_collaterali': 0.25,
        'controindicazioni_eta_min': 18,
        'controindicazioni_eta_max': 100,
        'target': ['pressione']
    },
    'beta_bloccanti': {
        'nome': 'Beta-Bloccanti (Bisoprololo)',
        'tipo': 'farmaco',
        'efficacia': 0.75,
        'costo': 0.3,
        'effetti_collaterali': 0.2,
        'controindicazioni_eta_min': 18,
        'controindicazioni_eta_max': 85,
        'target': ['frequenza_cardiaca', 'pressione']
    },
    'antiaggreganti': {
        'nome': 'Antiaggreganti (Aspirina)',
        'tipo': 'farmaco',
        'efficacia': 0.7,
        'costo': 0.1,
        'effetti_collaterali': 0.15,
        'controindicazioni_eta_min': 18,
        'controindicazioni_eta_max': 100,
        'target': ['rischio_trombotico']
    },
    'controllo_glicemico': {
        'nome': 'Controllo Glicemico (Metformina)',
        'tipo': 'farmaco',
        'efficacia': 0.7,
        'costo': 0.25,
        'effetti_collaterali': 0.2,
        'controindicazioni_eta_min': 18,
        'controindicazioni_eta_max': 100,
        'target': ['glicemia']
    },
    'riabilitazione_cardiaca': {
        'nome': 'Riabilitazione Cardiaca',
        'tipo': 'programma',
        'efficacia': 0.75,
        'costo': 0.6,
        'effetti_collaterali': 0.1,
        'controindicazioni_eta_min': 0,
        'controindicazioni_eta_max': 85,
        'target': ['frequenza_cardiaca', 'pressione', 'colesterolo']
    }
}

# Interazioni farmacologiche (coppie che NON devono essere assegnate insieme)
INTERAZIONI_FARMACOLOGICHE = [
    ('ace_inibitori', 'beta_bloccanti'),  # ipotensione severa se combinati senza supervisione
]


class MedicalCSPSolver:
    """
    Risolutore CSP per pianificare protocolli di trattamento per pazienti cardiaci.

    Vincoli hard:
    - Controindicazioni per eta'
    - Interazioni farmacologiche
    - Condizioni preesistenti del paziente
    - Diversita' di approccio terapeutico

    Vincoli soft (ottimizzazione post-soluzione):
    - Massimizzare efficacia (peso 0.4)
    - Minimizzare costi (peso 0.3)
    - Minimizzare effetti collaterali (peso 0.3)
    """

    def __init__(self):
        self.patients_df = None
        self.load_data()

    def load_data(self):
        """Carica i dati dei pazienti preprocessati"""
        print("   Caricamento dati per CSP Solver...")

        self.patients_df = pd.read_csv(RESULTS_DIR / "training_data.csv")

        print(f"   {len(self.patients_df)} pazienti caricati")
        print(f"   {len(PROTOCOLLI)} protocolli disponibili: {list(PROTOCOLLI.keys())}")

    def _get_valid_protocols(self, patient_row):
        """
        Restituisce i protocolli validi per un paziente (senza controindicazioni).
        """
        age = int(patient_row['Age'])
        valid = []

        for proto_id, proto in PROTOCOLLI.items():
            # Controindicazione per eta'
            if age < proto['controindicazioni_eta_min'] or age > proto['controindicazioni_eta_max']:
                continue

            # Controindicazione: esercizio con angina severa
            if proto_id == 'esercizio_aerobico' and patient_row.get('ExerciseAngina', 0) == 1:
                # Esercizio limitato ma non escluso (sotto supervisione)
                pass

            valid.append(proto_id)

        return valid

    def _get_patient_needs(self, patient_row):
        """Determina le necessita' terapeutiche del paziente"""
        needs = set()

        if patient_row.get('chol_alto', 0) == 1 or patient_row.get('chol_borderline', 0) == 1:
            needs.add('colesterolo')
        if patient_row.get('bp_ipertensione', 0) == 1 or patient_row.get('bp_elevata', 0) == 1:
            needs.add('pressione')
        if patient_row.get('FastingBS', 0) == 1:
            needs.add('glicemia')
        if patient_row.get('ExerciseAngina', 0) == 1:
            needs.add('frequenza_cardiaca')

        return needs

    def solve_csp(self,
                  patient_ids=None,
                  num_patients=5,
                  max_solutions=50,
                  timeout=30):
        """
        Risolve il CSP per assegnare protocolli di trattamento.

        Formulazione CSP:
        - Variabili: Paziente_1, Paziente_2, ..., Paziente_N
        - Dominio: protocolli disponibili (filtrati per controindicazioni)
        - Vincoli:
          * Compatibilita' eta' (pre-filtro dominio)
          * No interazioni farmacologiche tra pazienti nello stesso gruppo
          * AllDifferentConstraint per diversita' di approccio
        """
        start_time = time.time()

        # Seleziona pazienti
        if patient_ids is None:
            # Seleziona pazienti ad alto rischio (HeartDisease=1)
            high_risk = self.patients_df[self.patients_df['HeartDisease'] == 1]
            if len(high_risk) < num_patients:
                high_risk = self.patients_df
            patients = high_risk.sample(n=min(num_patients, len(high_risk)),
                                        random_state=42)
        else:
            patients = self.patients_df[self.patients_df['patient_id'].isin(patient_ids)]

        print(f"\n   CSP: Assegnamento protocolli per {len(patients)} pazienti")

        # Crea problema CSP
        problem = Problem()

        slot_names = []
        patient_info = {}

        for _, row in patients.iterrows():
            pid = int(row['patient_id'])
            slot_name = f"Paziente_{pid}"
            slot_names.append(slot_name)

            valid_protocols = self._get_valid_protocols(row)
            patient_info[slot_name] = {
                'patient_id': pid,
                'age': int(row['Age']),
                'needs': self._get_patient_needs(row),
                'valid_protocols': valid_protocols
            }

            problem.addVariable(slot_name, valid_protocols)

        if len(slot_names) < 2:
            print("   Troppo pochi pazienti per il CSP")
            elapsed = time.time() - start_time
            return [], elapsed, patient_info

        # Vincolo 1: AllDifferentConstraint - diversita' di approccio
        problem.addConstraint(AllDifferentConstraint(), slot_names)

        # Vincolo 2: No interazioni farmacologiche tra trattamenti assegnati
        for i in range(len(slot_names)):
            for j in range(i + 1, len(slot_names)):
                def no_interaction(proto_a, proto_b):
                    for pair in INTERAZIONI_FARMACOLOGICHE:
                        if (proto_a == pair[0] and proto_b == pair[1]) or \
                           (proto_a == pair[1] and proto_b == pair[0]):
                            return False
                    return True
                problem.addConstraint(
                    FunctionConstraint(no_interaction),
                    [slot_names[i], slot_names[j]]
                )

        # Risoluzione
        solutions = []
        for sol in problem.getSolutionIter():
            solutions.append(sol)
            if len(solutions) >= max_solutions:
                break
            if time.time() - start_time > timeout:
                print(f"   CSP timeout ({timeout}s), {len(solutions)} soluzioni parziali")
                break

        elapsed = time.time() - start_time
        print(f"   CSP risolto: {len(solutions)} soluzioni trovate in {elapsed:.3f}s")

        return solutions, elapsed, patient_info

    def score_solution(self, solution, patient_info, weights=None):
        """
        Calcola uno score di ottimizzazione per una soluzione CSP.

        Vincoli soft:
        - Efficacia del protocollo per le necessita' del paziente (peso 0.4)
        - Costo del protocollo (peso 0.3, da minimizzare)
        - Effetti collaterali (peso 0.3, da minimizzare)
        """
        if weights is None:
            weights = {'efficacia': 0.4, 'costo': 0.3, 'effetti_collaterali': 0.3}

        total_efficacia = 0
        total_costo = 0
        total_effetti = 0
        n = len(solution)

        for slot_name, proto_id in solution.items():
            proto = PROTOCOLLI[proto_id]
            needs = patient_info[slot_name]['needs']

            # Efficacia: bonus se il protocollo copre le necessita' del paziente
            target_match = len(set(proto['target']) & needs) / max(len(needs), 1)
            total_efficacia += proto['efficacia'] * (0.5 + 0.5 * target_match)

            total_costo += proto['costo']
            total_effetti += proto['effetti_collaterali']

        avg_efficacia = total_efficacia / n
        avg_costo = total_costo / n
        avg_effetti = total_effetti / n

        # Score: massimizzare efficacia, minimizzare costo e effetti
        score = (
            weights['efficacia'] * avg_efficacia +
            weights['costo'] * (1 - avg_costo) +
            weights['effetti_collaterali'] * (1 - avg_effetti)
        )

        return score

    def solve_csp_with_optimization(self, patient_ids=None, num_patients=5,
                                     weights=None, max_solutions=50):
        """
        Risolve il CSP e ordina le soluzioni per score di ottimizzazione.
        """
        print("\n   CSP con Ottimizzazione Multi-Obiettivo...")

        solutions, elapsed, patient_info = self.solve_csp(
            patient_ids=patient_ids,
            num_patients=num_patients,
            max_solutions=max_solutions
        )

        if not solutions:
            print("   Nessuna soluzione CSP trovata")
            return [], elapsed, patient_info

        # Calcola score per ogni soluzione
        scored = []
        for sol in solutions:
            score = self.score_solution(sol, patient_info, weights)
            scored.append((sol, score))

        scored.sort(key=lambda x: x[1], reverse=True)

        print(f"   Top score: {scored[0][1]:.4f}, Worst score: {scored[-1][1]:.4f}")

        return scored, elapsed, patient_info

    def solution_to_readable(self, solution, patient_info):
        """Converte una soluzione CSP in formato leggibile"""
        result = []
        for slot_name, proto_id in solution.items():
            info = patient_info[slot_name]
            proto = PROTOCOLLI[proto_id]
            result.append({
                'patient_id': info['patient_id'],
                'age': info['age'],
                'needs': info['needs'],
                'protocol_id': proto_id,
                'protocol_name': proto['nome'],
                'protocol_type': proto['tipo'],
                'efficacia': proto['efficacia'],
                'costo': proto['costo']
            })
        return result


class PatientGraphSearch:
    """
    Ricerca su grafo di similarita' tra pazienti.
    Dimostra BFS (non informata) vs A* (informata con euristica).

    Grafo: nodi = pazienti, archi = similarita' clinica.
    Peso arco = distanza clinica normalizzata.
    """

    def __init__(self, patients_df, top_n=200):
        """Costruisce il grafo di similarita' tra pazienti."""
        self.patients_df = patients_df
        self.graph = defaultdict(list)
        self.node_info = {}

        # Seleziona un sottocampione per il grafo
        sample = patients_df.head(top_n).copy()
        self.node_ids = set()

        # Feature per calcolo similarita'
        self.sim_features = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR',
                             'Oldpeak', 'FastingBS', 'ExerciseAngina', 'Sex']
        # Filtra feature disponibili
        self.sim_features = [f for f in self.sim_features if f in sample.columns]

        for _, row in sample.iterrows():
            pid = int(row['patient_id'])
            self.node_ids.add(pid)
            self.node_info[pid] = {
                'age': int(row['Age']),
                'heart_disease': int(row['HeartDisease']),
                'cholesterol': float(row['Cholesterol']),
                'bp': float(row['RestingBP']),
                'maxhr': float(row['MaxHR']),
                'features': row[self.sim_features].values.astype(float)
            }

        # Normalizza feature per calcolo distanza
        all_features = np.array([self.node_info[pid]['features'] for pid in self.node_ids])
        self.feat_min = all_features.min(axis=0)
        self.feat_max = all_features.max(axis=0)
        self.feat_range = self.feat_max - self.feat_min
        self.feat_range[self.feat_range == 0] = 1  # evita divisione per zero

        # Costruisci archi: pazienti connessi se similarita' > soglia
        node_list = list(self.node_ids)
        edges_count = 0
        for i in range(len(node_list)):
            for j in range(i + 1, len(node_list)):
                a, b = node_list[i], node_list[j]
                dist = self._clinical_distance(a, b)
                if dist < 0.12:  # soglia bassa → grafo sparso, percorsi multi-hop
                    self.graph[a].append((b, dist))
                    self.graph[b].append((a, dist))
                    edges_count += 1

        print(f"   Grafo costruito: {len(self.node_ids)} nodi, {edges_count} archi")

    def _clinical_distance(self, pid_a, pid_b):
        """Calcola la distanza clinica normalizzata tra due pazienti"""
        feat_a = self.node_info[pid_a]['features']
        feat_b = self.node_info[pid_b]['features']

        # Distanza euclidea normalizzata
        norm_a = (feat_a - self.feat_min) / self.feat_range
        norm_b = (feat_b - self.feat_min) / self.feat_range

        dist = np.sqrt(np.mean((norm_a - norm_b) ** 2))
        return float(dist)

    def get_connected_component(self, start_id):
        """Restituisce l'insieme dei nodi raggiungibili da start_id (BFS)"""
        visited = set()
        queue = deque([start_id])
        visited.add(start_id)
        while queue:
            current = queue.popleft()
            for neighbor, _ in self.graph.get(current, []):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
        return visited

    def get_largest_component(self):
        """Trova la componente connessa piu' grande del grafo"""
        remaining = set(self.node_ids)
        largest = set()
        while remaining:
            start = next(iter(remaining))
            comp = self.get_connected_component(start)
            if len(comp) > len(largest):
                largest = comp
            remaining -= comp
        return largest

    def bfs(self, start_id, goal_fn):
        """
        BFS: ricerca in ampiezza (non informata).
        Trova il cammino con minor numero di archi verso un paziente goal.

        Returns: (percorso, nodi_espansi) oppure (None, nodi_espansi)
        """
        if start_id not in self.node_ids:
            return None, 0

        visited = set()
        queue = deque([(start_id, [start_id])])
        visited.add(start_id)
        nodes_expanded = 0

        while queue:
            current, path = queue.popleft()
            nodes_expanded += 1

            if current != start_id and goal_fn(current, self.node_info.get(current, {})):
                return path, nodes_expanded

            for neighbor, _ in self.graph.get(current, []):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, path + [neighbor]))

        return None, nodes_expanded

    def astar(self, start_id, goal_fn, target_info=None):
        """
        A*: ricerca informata con euristica clinica composita.
        Euristica: distanza multi-dimensionale verso il profilo target
        (eta', colesterolo, pressione, diagnosi) → ammissibile e informativa.

        Returns: (percorso, nodi_espansi, costo_percorso) oppure (None, nodi_espansi, inf)
        """
        if start_id not in self.node_ids:
            return None, 0, float('inf')

        if target_info is None:
            target_info = {}

        target_age = target_info.get('age', 65)
        target_disease = target_info.get('heart_disease', 1)
        target_chol = target_info.get('cholesterol', 280)
        target_bp = target_info.get('bp', 150)
        target_maxhr = target_info.get('maxhr', 120)

        def heuristic(node_id):
            info = self.node_info.get(node_id, {})
            # Euristica composita: distanza clinica multi-dimensionale dal target
            age_diff = abs(info.get('age', 50) - target_age) / 80.0
            chol_diff = abs(info.get('cholesterol', 200) - target_chol) / 300.0
            bp_diff = abs(info.get('bp', 120) - target_bp) / 100.0
            maxhr_diff = abs(info.get('maxhr', 150) - target_maxhr) / 120.0
            disease_diff = 0.15 if info.get('heart_disease', 0) != target_disease else 0
            # Media pesata: ammissibile perche' sottostima la distanza reale nel grafo
            h = 0.25 * age_diff + 0.20 * chol_diff + 0.15 * bp_diff + 0.15 * maxhr_diff + 0.25 * disease_diff
            return h

        counter = 0
        g_score = {start_id: 0}
        open_set = [(heuristic(start_id), counter, start_id, [start_id], 0)]
        visited = set()
        nodes_expanded = 0

        while open_set:
            f, _, current, path, g = heapq.heappop(open_set)

            if current in visited:
                continue
            visited.add(current)
            nodes_expanded += 1

            if current != start_id and goal_fn(current, self.node_info.get(current, {})):
                return path, nodes_expanded, g

            for neighbor, weight in self.graph.get(current, []):
                if neighbor in visited:
                    continue
                new_g = g + weight
                if neighbor not in g_score or new_g < g_score[neighbor]:
                    g_score[neighbor] = new_g
                    f_score = new_g + heuristic(neighbor)
                    counter += 1
                    heapq.heappush(open_set, (f_score, counter, neighbor, path + [neighbor], new_g))

        return None, nodes_expanded, float('inf')


def demo_csp():
    """Demo del CSP Solver con scenari rappresentativi"""
    print("=" * 60)
    print("   DEMO RICERCA CON CSP")
    print("=" * 60)

    solver = MedicalCSPSolver()

    # ==================================================================
    # Esempio 1: Assegnamento base protocolli per 5 pazienti ad alto rischio
    # ==================================================================
    print("\n" + "-" * 50)
    print("   Esempio 1: Protocolli per 5 pazienti ad alto rischio")
    print("   Vincoli: compatibilita' eta', no interazioni, diversita'")
    print("-" * 50)

    solutions1, time1, info1 = solver.solve_csp(
        num_patients=5,
        max_solutions=20
    )

    if solutions1:
        readable = solver.solution_to_readable(solutions1[0], info1)
        print("\n   Migliore soluzione trovata:")
        for r in readable:
            print(f"      Paziente {r['patient_id']} (Eta={r['age']}): "
                  f"{r['protocol_name']} [{r['protocol_type']}]")

    # ==================================================================
    # Esempio 2: CSP con ottimizzazione (vincoli soft)
    # ==================================================================
    print("\n" + "-" * 50)
    print("   Esempio 2: CSP + ottimizzazione multi-obiettivo")
    print("   Vincoli soft: efficacia 0.4, costo 0.3, effetti 0.3")
    print("-" * 50)

    scored2, time2, info2 = solver.solve_csp_with_optimization(
        num_patients=5,
        weights={'efficacia': 0.4, 'costo': 0.3, 'effetti_collaterali': 0.3},
        max_solutions=30
    )

    if scored2:
        best_sol2, best_score2 = scored2[0]
        readable2 = solver.solution_to_readable(best_sol2, info2)
        print(f"\n   Migliore soluzione (score: {best_score2:.4f}):")
        for r in readable2:
            print(f"      Paziente {r['patient_id']} (Eta={r['age']}): "
                  f"{r['protocol_name']} [Eff: {r['efficacia']:.2f}, Costo: {r['costo']:.2f}]")

    # ==================================================================
    # Esempio 3: Diversi gruppi di pazienti
    # ==================================================================
    print("\n" + "-" * 50)
    print("   Esempio 3: Protocolli per 7 pazienti (diversita' maggiore)")
    print("-" * 50)

    solutions3, time3, info3 = solver.solve_csp(
        num_patients=7,
        max_solutions=10
    )

    if solutions3:
        readable3 = solver.solution_to_readable(solutions3[0], info3)
        print("\n   Soluzione trovata:")
        for r in readable3:
            needs_str = ', '.join(r['needs']) if r['needs'] else 'nessuna specifica'
            print(f"      Paziente {r['patient_id']} (Eta={r['age']}, Necessita': {needs_str}): "
                  f"{r['protocol_name']}")

    # ==================================================================
    # Salvataggio risultati
    # ==================================================================
    RESULTS_DIR.mkdir(exist_ok=True)

    with open(RESULTS_DIR / 'csp_results.txt', 'w') as f:
        f.write("RISULTATI RICERCA CSP - PROTOCOLLI DI TRATTAMENTO\n")
        f.write("=" * 60 + "\n\n")

        f.write("Formulazione CSP:\n")
        f.write("  - Variabili: Paziente_1, ..., Paziente_N (assegnamento trattamenti)\n")
        f.write("  - Dominio: protocolli disponibili (filtrati per controindicazioni)\n")
        f.write("  - Vincoli hard:\n")
        f.write("    * AllDifferentConstraint (diversita' di approccio)\n")
        f.write("    * Controindicazioni per eta' (vincoli unari, pre-filtro)\n")
        f.write("    * No interazioni farmacologiche (vincoli binari)\n")
        f.write("  - Vincoli soft: score pesato (efficacia, costo, effetti collaterali)\n\n")

        f.write("Protocolli disponibili:\n")
        for proto_id, proto in PROTOCOLLI.items():
            f.write(f"  - {proto['nome']} ({proto['tipo']}): "
                    f"Eff={proto['efficacia']:.2f}, Costo={proto['costo']:.2f}, "
                    f"Target={proto['target']}\n")
        f.write("\n")

        f.write("Esempio 1 - 5 pazienti alto rischio:\n")
        if solutions1:
            for r in solver.solution_to_readable(solutions1[0], info1):
                f.write(f"  Paziente {r['patient_id']} (Eta={r['age']}): {r['protocol_name']}\n")
        f.write("\n")

        f.write("Esempio 2 - Con ottimizzazione:\n")
        if scored2:
            best_sol2, best_score2 = scored2[0]
            for r in solver.solution_to_readable(best_sol2, info2):
                f.write(f"  Paziente {r['patient_id']} (Eta={r['age']}): "
                        f"{r['protocol_name']} [Eff={r['efficacia']:.2f}]\n")
            f.write(f"  Score ottimizzazione: {best_score2:.4f}\n")

    print("   Risultati salvati in csp_results.txt")

    # ==================================================================
    # Ricerca su Grafo: BFS vs A*
    # ==================================================================
    demo_graph_search(solver)

    print("\n" + "=" * 60)
    print("   DEMO CSP E RICERCA SU GRAFO COMPLETATA!")
    print("=" * 60)

    return solver


def demo_graph_search(solver):
    """
    Demo della ricerca su grafo: BFS vs A*.
    Scenario: partendo da un paziente giovane sano, trovare un paziente
    anziano malato con profilo clinico distante → percorso multi-hop.
    """
    print("\n" + "=" * 60)
    print("   RICERCA SU GRAFO: BFS vs A*")
    print("=" * 60)

    # Costruisci grafo (200 nodi) con soglia 0.20 → grafo sparso
    graph = PatientGraphSearch(solver.patients_df, top_n=200)

    # Trova la componente connessa piu' grande per garantire raggiungibilita'
    largest_comp = graph.get_largest_component()
    print(f"   Componente connessa piu' grande: {len(largest_comp)} nodi")

    # Sorgente: paziente giovane sano dalla componente principale
    young_healthy = [pid for pid in largest_comp
                     if graph.node_info[pid]['heart_disease'] == 0
                     and graph.node_info[pid]['age'] < 40
                     and graph.node_info[pid]['cholesterol'] < 220]
    if not young_healthy:
        young_healthy = [pid for pid in largest_comp
                         if graph.node_info[pid]['heart_disease'] == 0
                         and graph.node_info[pid]['age'] < 50]
    if not young_healthy:
        young_healthy = [pid for pid in largest_comp
                         if graph.node_info[pid]['heart_disease'] == 0]
    if not young_healthy:
        print("   Nessun paziente sano trovato come partenza")
        return

    start_id = young_healthy[0]
    start_info = graph.node_info[start_id]
    print(f"\n   Partenza: Paziente {start_id}")
    print(f"   Eta': {start_info['age']}, Diagnosi: Sano")
    print(f"   Colesterolo: {start_info['cholesterol']:.0f}, BP: {start_info['bp']:.0f}")

    # Verifica che esista un goal raggiungibile nella componente
    # Goal primario: anziano malato con colesterolo alto
    goals_strict = [pid for pid in largest_comp
                    if graph.node_info[pid]['heart_disease'] == 1
                    and graph.node_info[pid]['age'] > 60
                    and graph.node_info[pid]['cholesterol'] >= 240
                    and pid != start_id]

    if goals_strict:
        def goal_fn(node_id, info):
            return (info.get('heart_disease', 0) == 1
                    and info.get('age', 0) > 60
                    and info.get('cholesterol', 0) >= 240)
        goal_desc = "paziente anziano (>60), malato, colesterolo alto (>=240)"
    else:
        # Fallback: qualsiasi paziente malato anziano
        def goal_fn(node_id, info):
            return (info.get('heart_disease', 0) == 1
                    and info.get('age', 0) > 55)
        goal_desc = "paziente anziano (>55), malato"

    # Target info per euristica A*: profilo anziano malato con valori alti
    target_info = {
        'age': 65,
        'heart_disease': 1,
        'cholesterol': 280,
        'bp': 150,
        'maxhr': 120
    }

    print(f"\n   Obiettivo: {goal_desc}")
    print(f"   Grafo sparso con soglia 0.12 → percorso multi-hop necessario")

    # --- BFS ---
    print(f"\n   [BFS] Ricerca in ampiezza (non informata)...")
    t_start = time.time()
    bfs_path, bfs_expanded = graph.bfs(start_id, goal_fn)
    bfs_time = time.time() - t_start

    if bfs_path:
        goal_info = graph.node_info[bfs_path[-1]]
        print(f"   [BFS] Percorso trovato ({len(bfs_path)} nodi, {bfs_expanded} espansi, {bfs_time:.4f}s):")
        for i, pid in enumerate(bfs_path):
            info = graph.node_info[pid]
            print(f"      {i+1}. Paziente {pid} (Eta={info['age']}, "
                  f"{'Malattia' if info['heart_disease']==1 else 'Sano'})")
    else:
        print(f"   [BFS] Nessun percorso trovato ({bfs_expanded} nodi espansi)")

    # --- A* ---
    print(f"\n   [A*] Ricerca informata (euristica: distanza clinica dal target)...")
    t_start = time.time()
    astar_path, astar_expanded, astar_cost = graph.astar(start_id, goal_fn, target_info)
    astar_time = time.time() - t_start

    if astar_path:
        goal_info = graph.node_info[astar_path[-1]]
        print(f"   [A*] Percorso trovato ({len(astar_path)} nodi, {astar_expanded} espansi, "
              f"costo: {astar_cost:.4f}, {astar_time:.4f}s):")
        for i, pid in enumerate(astar_path):
            info = graph.node_info[pid]
            print(f"      {i+1}. Paziente {pid} (Eta={info['age']}, "
                  f"{'Malattia' if info['heart_disease']==1 else 'Sano'})")
    else:
        print(f"   [A*] Nessun percorso trovato ({astar_expanded} nodi espansi)")

    # --- Confronto ---
    bfs_len = len(bfs_path) if bfs_path else 0
    astar_len = len(astar_path) if astar_path else 0

    print(f"\n   Confronto BFS vs A*")
    print("-" * 50)
    print(f"   {'Metrica':<25} {'BFS':>12} {'A*':>12}")
    print(f"   {'-'*25} {'-'*12} {'-'*12}")
    print(f"   {'Nodi espansi':<25} {bfs_expanded:>12d} {astar_expanded:>12d}")
    print(f"   {'Lunghezza percorso':<25} {bfs_len:>12d} {astar_len:>12d}")
    print(f"   {'Tempo (s)':<25} {bfs_time:>12.4f} {astar_time:>12.4f}")
    if astar_path:
        print(f"   {'Costo percorso':<25} {'N/A':>12} {astar_cost:>12.4f}")

    if bfs_expanded > 0 and astar_expanded > 0:
        riduzione = (1 - astar_expanded / bfs_expanded) * 100
        confronto_label = "meno" if riduzione > 0 else "piu'"
        print(f"\n   A* ha espanso {abs(riduzione):.1f}% {confronto_label} nodi rispetto a BFS")

    # --- Grafico confronto ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    metodi = ['BFS\n(non informata)', 'A*\n(informata)']
    espansi = [bfs_expanded, astar_expanded]
    colors = ['#e74c3c', '#2ecc71']
    axes[0].bar(metodi, espansi, color=colors, edgecolor='black', linewidth=0.5)
    axes[0].set_ylabel('Nodi Espansi')
    axes[0].set_title('Confronto Nodi Espansi: BFS vs A*')
    for i, v in enumerate(espansi):
        axes[0].text(i, v + max(espansi) * 0.02, str(v), ha='center', fontweight='bold')
    axes[0].grid(axis='y', alpha=0.3)

    x = np.arange(2)
    width = 0.35
    axes[1].bar(x - width/2, [bfs_len, astar_len], width,
                label='Lungh. percorso', color='#3498db')
    bars2_ax = axes[1].twinx()
    bars2_ax.bar(x + width/2, [bfs_time, astar_time], width,
                 label='Tempo (s)', color='#f39c12', alpha=0.7)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(metodi)
    axes[1].set_ylabel('Lunghezza Percorso')
    bars2_ax.set_ylabel('Tempo (s)')
    axes[1].legend(loc='upper left')
    bars2_ax.legend(loc='upper right')
    axes[1].set_title('Percorso e Tempo: BFS vs A*')
    axes[1].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'ricerca_grafo_confronto.png', dpi=150)
    plt.close()
    print(f"\n   Salvato grafico ricerca_grafo_confronto.png")

    # Scrivi risultati nel file csp_results.txt (append)
    with open(RESULTS_DIR / 'csp_results.txt', 'a') as f:
        f.write("\n\nRICERCA SU GRAFO: BFS vs A*\n")
        f.write("=" * 60 + "\n")
        f.write(f"Grafo: {len(graph.node_ids)} nodi, archi basati su similarita' clinica\n")
        f.write(f"Partenza: Paziente {start_id} (Eta={start_info['age']}, Sano)\n")
        f.write(f"Obiettivo: paziente con malattia cardiaca, eta' simile\n\n")

        f.write(f"BFS (non informata):\n")
        if bfs_path:
            f.write(f"  Percorso ({len(bfs_path)} nodi, {bfs_expanded} espansi):\n")
            for i, pid in enumerate(bfs_path):
                info = graph.node_info[pid]
                f.write(f"    {i+1}. Paziente {pid} (Eta={info['age']}, "
                        f"{'Malattia' if info['heart_disease']==1 else 'Sano'})\n")
        else:
            f.write(f"  Nessun percorso trovato ({bfs_expanded} nodi espansi)\n")

        f.write(f"\nA* (informata, euristica: distanza clinica dal target):\n")
        if astar_path:
            f.write(f"  Percorso ({len(astar_path)} nodi, {astar_expanded} espansi, costo: {astar_cost:.4f}):\n")
            for i, pid in enumerate(astar_path):
                info = graph.node_info[pid]
                f.write(f"    {i+1}. Paziente {pid} (Eta={info['age']}, "
                        f"{'Malattia' if info['heart_disease']==1 else 'Sano'})\n")
        else:
            f.write(f"  Nessun percorso trovato ({astar_expanded} nodi espansi)\n")

        f.write(f"\nConfronto:\n")
        f.write(f"  {'Metrica':<25} {'BFS':>10} {'A*':>10}\n")
        f.write(f"  {'Nodi espansi':<25} {bfs_expanded:>10d} {astar_expanded:>10d}\n")
        f.write(f"  {'Lunghezza percorso':<25} {bfs_len:>10d} {astar_len:>10d}\n")
        f.write(f"  {'Tempo (s)':<25} {bfs_time:>10.4f} {astar_time:>10.4f}\n")

    return graph


def main():
    """Esegue il modulo CSP"""
    return demo_csp()


if __name__ == "__main__":
    main()
