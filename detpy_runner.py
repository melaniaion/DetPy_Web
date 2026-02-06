import os
os.environ["MPLBACKEND"] = "Agg"
os.environ["DISPLAY"] = ""  
from detpy.models.algorithm_result import AlgorithmResult
AlgorithmResult.plot_results = lambda *args, **kwargs: None

import numpy as np
from typing import List, Dict
from detpy.models.enums.boundary_constrain import BoundaryFixing
from detpy.models.enums.optimization import OptimizationType
from detpy.models.fitness_function import BenchmarkFitnessFunction

from detpy.DETAlgs.data.alg_data import SADEData, DEData, JADEData, LShadeData
from detpy.DETAlgs.sade import SADE
from detpy.DETAlgs.de import DE
from detpy.DETAlgs.jade import JADE
from detpy.DETAlgs.lshade import LSHADE

class KnapsackProblem:
    def __init__(self, values, weights, capacity, threshold=0.5):
        self.values = values
        self.weights = weights
        self.capacity = capacity
        self.threshold = threshold
        self.n_dimensions = len(values)
        self.name = "knapsack"

        self.penalty =  10 * max(values)

        #best solution found during evaluation
        self.best_fitness = float("inf")
        self.best_selection = None

    def evaluate_func(self, r):
        x = [1 if ri >= self.threshold else 0 for ri in r]

        total_weight = sum(w * xi for w, xi in zip(self.weights, x))
        total_value = sum(v * xi for v, xi in zip(self.values, x))
        overweight = max(0, total_weight - self.capacity)

        fitness = -total_value + self.penalty * overweight

        if fitness < self.best_fitness:
            self.best_fitness = fitness
            self.best_selection = x.copy()

        return fitness


ALGORITHMS = {
    "sade": (SADE, SADEData),
    "de": (DE, DEData),
    "jade": (JADE, JADEData),
    "lshade": (LSHADE, LShadeData),
}


def _run_algo(problem, algo_key: str, max_nfe: int, pop: int):
    AlgClass, DataClass = ALGORITHMS[algo_key]

    params = DataClass(
        max_nfe=max_nfe,
        population_size=pop,
        dimension=problem.n_dimensions,
        lb=[0.0] * problem.n_dimensions,
        ub=[1.0] * problem.n_dimensions,
        optimization_type=OptimizationType.MINIMIZATION,
        boundary_constraints_fun=BoundaryFixing.RANDOM,
        function=BenchmarkFitnessFunction(problem),
    )

    algo = AlgClass(params, db_conn="Differential_evolution.db", db_auto_write=False)
    algo.run()


def run_knapsack(values: List[int], weights: List[int], capacity: int,
                 algorithm_key: str, max_nfe: int, pop: int, threshold: float) -> Dict:

    problem = KnapsackProblem(values, weights, capacity, threshold)

    if algorithm_key == "all":
        for key in ALGORITHMS.keys():
            _run_algo(problem, key, max_nfe, pop)
    else:
        _run_algo(problem, algorithm_key, max_nfe, pop)

    if problem.best_selection is None:
        raise RuntimeError("No solution found.")

    used_weight = sum(w * x for w, x in zip(weights, problem.best_selection))
    selected_items = [i for i, x in enumerate(problem.best_selection) if x == 1]
    
    selected_details = [
        {"index": i, "value": values[i], "weight": weights[i]}
        for i in selected_items
    ]

    instance_items = [
        {"index": i, "value": values[i], "weight": weights[i]}
        for i in range(len(values))
    ]


    return {
        "problem": "knapsack",
        "fitness": problem.best_fitness,
        "capacity": capacity,
        "used_weight": used_weight,
        "selected_items": selected_items, 
        
        "values": values,
        "weights": weights,
        "selected_details": selected_details,
        "instance_items": instance_items,
    }
    


class SetCoverProblem:
    def __init__(self, n_elements, subsets, costs, threshold=0.5, penalty=1e8):
        self.n_elements = n_elements
        self.subsets = subsets
        self.costs = costs
        self.threshold = threshold
        self.penalty = penalty

        self.n_dimensions = len(subsets)
        self.name = "setcover"

        self.best_fitness = float("inf")
        self.best_selection = None

    def evaluate_func(self, r):
        x = [1 if ri >= self.threshold else 0 for ri in r]

        total_cost = sum(c * xi for c, xi in zip(self.costs, x))

        uncovered = 0
        for element in range(1, self.n_elements + 1):
            covered = False
            for i, s in enumerate(self.subsets):
                if x[i] == 1 and element in s:
                    covered = True
                    break
            if not covered:
                uncovered += 1

        fitness = total_cost + self.penalty * uncovered

        if fitness < self.best_fitness:
            self.best_fitness = fitness
            self.best_selection = x.copy()

        return fitness

def run_setcover(n_elements: int, subsets: List[List[int]], costs: List[float],
                 algorithm_key: str, max_nfe: int, pop: int, threshold: float, penalty: float) -> Dict:

    problem = SetCoverProblem(n_elements, subsets, costs, threshold, penalty)

    if algorithm_key == "all":
        for key in ALGORITHMS.keys():
            _run_algo(problem, key, max_nfe, pop)
    else:
        _run_algo(problem, algorithm_key, max_nfe, pop)

    if problem.best_selection is None:
        raise RuntimeError("No solution found.")

    selected_sets = [i for i, x in enumerate(problem.best_selection) if x == 1]
    min_cost = sum(costs[i] for i in selected_sets)

    selected_details = [
        {"index": i, "cost": costs[i], "elements": subsets[i]}
        for i in selected_sets
    ]

    instance_sets = [
        {"index": i, "cost": costs[i], "elements": subsets[i]}
        for i in range(len(subsets))
    ]

    return {
        "problem": "setcover",
        "fitness": problem.best_fitness,
        "min_cost": min_cost,
        "n_elements": n_elements,
        "selected_sets": selected_sets,
        "selected_details": selected_details,
        "instance_sets": instance_sets,
    }


class SAT3Problem:
    def __init__(self, n_vars: int, clauses: List[List[int]], threshold: float = 0.5):
        self.n_vars = n_vars
        self.clauses = clauses
        self.threshold = threshold

        self.n_dimensions = n_vars
        self.name = "3sat"

        self.best_fitness = float("inf")
        self.best_assignment = None  #list[bool]

    def evaluate_func(self, r):
        #decode real -> boolean assignment
        assign = [ri >= self.threshold for ri in r]

        #count unsatisfied clauses
        unsatisfied = 0
        for clause in self.clauses:
            clause_true = False
            for lit in clause:
                var_i = abs(lit) - 1
                val = assign[var_i]
                if (lit > 0 and val) or (lit < 0 and not val):
                    clause_true = True
                    break
            if not clause_true:
                unsatisfied += 1

        fitness = float(unsatisfied)

        if fitness < self.best_fitness:
            self.best_fitness = fitness
            self.best_assignment = assign.copy()

        return fitness

def run_3sat(n_vars: int, clauses: List[List[int]],
             algorithm_key: str, max_nfe: int, pop: int, threshold: float) -> Dict:

    problem = SAT3Problem(n_vars, clauses, threshold)

    if algorithm_key == "all":
        for key in ALGORITHMS.keys():
            _run_algo(problem, key, max_nfe, pop)
    else:
        _run_algo(problem, algorithm_key, max_nfe, pop)

    if problem.best_assignment is None:
        raise RuntimeError("No assignment found.")

    #assignment as 0/1
    assignment01 = [1 if v else 0 for v in problem.best_assignment]

    #show which clauses are satisfied
    satisfied_count = len(clauses) - int(problem.best_fitness)

    instance_clauses = [{"index": i, "clause": c} for i, c in enumerate(clauses)]
    
    assign = problem.best_assignment  # list[bool]
    assignment01 = [1 if v else 0 for v in assign]

    clause_rows = []
    satisfied_idx = []
    unsatisfied_idx = []

    for i, clause in enumerate(clauses):
        ok = eval_clause(clause, assign)
        if ok:
            satisfied_idx.append(i)
        else:
            unsatisfied_idx.append(i)

        clause_rows.append({
            "index": i,
            "clause": clause,
            "clause_str": clause_to_str(clause),
            "satisfied": ok
        })

    cnf_str = cnf_to_str(clauses)


    return {
        "problem": "3sat",
        "fitness": problem.best_fitness,          #number of unsatisfied clauses (0 is best)
        "n_vars": n_vars,
        "n_clauses": len(clauses),
        "satisfied_clauses": satisfied_count,
        "unsatisfied_clauses": int(problem.best_fitness),
        "assignment": assignment01,               #x1..xn values
        "clauses": instance_clauses,              
        "cnf_str": cnf_str,
        "satisfied_clause_indices": satisfied_idx,
        "unsatisfied_clause_indices": unsatisfied_idx,
        "clause_rows": clause_rows,
    }


def clause_to_str(clause):
    #clause is like [1, -2, 3] -> "(x1 ∨ ¬x2 ∨ x3)"
    parts = []
    for lit in clause:
        v = abs(lit)
        parts.append(f"x{v}" if lit > 0 else f"¬x{v}")
    return "(" + " ∨ ".join(parts) + ")"


def cnf_to_str(clauses):
    #join clauses with ∧
    return " ∧ ".join(clause_to_str(c) for c in clauses)


def eval_clause(clause, assignment_bool):
    #returns True if clause satisfied by assignment
    for lit in clause:
        var_i = abs(lit) - 1
        val = assignment_bool[var_i]
        if (lit > 0 and val) or (lit < 0 and not val):
            return True
    return False


class MaxCliqueProblem:
    def __init__(self, n_nodes: int, adj: np.ndarray, threshold=0.5, penalty=None):
        self.name = "maxclique"
        self.n_dimensions = n_nodes
        self.threshold = threshold
        self.adj = adj

        self.penalty = penalty if penalty is not None else 10 * n_nodes

        self.best_fitness = float("inf")
        self.best_selection = None  #list[int] 0/1

    def decode(self, r):
        return [1 if ri >= self.threshold else 0 for ri in r]

    def _selected_nodes(self, x01):
        return [i for i, v in enumerate(x01) if v == 1]

    def _missing_edges(self, nodes):
        #count how many edges are missing inside the induced subgraph
        k = len(nodes)
        if k < 2:
            return 0
        missing = 0
        for a_i in range(k):
            for b_i in range(a_i + 1, k):
                a = nodes[a_i]
                b = nodes[b_i]
                if self.adj[a, b] == 0:
                    missing += 1
        return missing

    def evaluate_func(self, r):
        x01 = self.decode(r)
        nodes = self._selected_nodes(x01)

        clique_size = len(nodes)
        missing = self._missing_edges(nodes)

        #minimize: -|clique| + penalty * missing_edges
        fitness = -clique_size + self.penalty * missing

        if fitness < self.best_fitness:
            self.best_fitness = fitness
            self.best_selection = x01.copy()

        return float(fitness)
    
def run_maxclique(n_nodes: int, density: float,
                  algorithm_key: str, max_nfe: int, pop: int, threshold: float,
                  penalty=None, seed=None) -> Dict:

    adj = generate_random_undirected_graph(n_nodes, density, seed)
    problem = MaxCliqueProblem(n_nodes, adj, threshold, penalty)

    if algorithm_key == "all":
        for key in ALGORITHMS.keys():
            _run_algo(problem, key, max_nfe, pop)
    else:
        _run_algo(problem, algorithm_key, max_nfe, pop)

    if problem.best_selection is None:
        raise RuntimeError("No clique found.")

    selected_nodes = [i for i, v in enumerate(problem.best_selection) if v == 1]

    missing_edges = 0
    k = len(selected_nodes)
    for a_i in range(k):
        for b_i in range(a_i + 1, k):
            a = selected_nodes[a_i]
            b = selected_nodes[b_i]
            if adj[a, b] == 0:
                missing_edges += 1

    is_valid = (missing_edges == 0)

    #for instance table: show degrees
    degrees = [int(adj[i].sum()) for i in range(n_nodes)]
    instance_nodes = [{"index": i, "degree": degrees[i]} for i in range(n_nodes)]

    return {
        "problem": "maxclique",
        "fitness": problem.best_fitness,
        "clique_size": len(selected_nodes),
        "selected_nodes": selected_nodes,
        "valid": is_valid,
        "missing_edges": missing_edges,

        "n_nodes": n_nodes,
        "density": density,
        "seed": seed,
        "penalty": problem.penalty,
        "instance_nodes": instance_nodes,
    }
    
def generate_random_undirected_graph(n_nodes: int, density: float, seed=None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    adj = np.zeros((n_nodes, n_nodes), dtype=int)

    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            edge = 1 if rng.random() < density else 0
            adj[i, j] = edge
            adj[j, i] = edge

    return adj
