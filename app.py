from flask import Flask, render_template, request
from detpy_runner import run_knapsack, run_setcover, run_3sat, run_maxclique

app = Flask(__name__)


def parse_csv_ints(text: str):
    parts = [p.strip() for p in (text or "").split(",")]
    parts = [p for p in parts if p]
    return [int(p) for p in parts]

def parse_csv_floats(text: str):
    parts = [p.strip() for p in (text or "").split(",")]
    parts = [p for p in parts if p]
    return [float(p) for p in parts]


def parse_subsets(text: str):
    groups = [g.strip() for g in (text or "").split(";")]
    groups = [g for g in groups if g]

    subsets = []
    for g in groups:
        elems = parse_csv_ints(g)
        subsets.append(elems)
    return subsets

def parse_3sat_clauses(text: str):
    groups = [g.strip() for g in (text or "").split(";")]
    groups = [g for g in groups if g]

    clauses = []
    for g in groups:
        lits = [int(x.strip()) for x in g.split(",") if x.strip()]
        if len(lits) != 3:
            raise ValueError("Each clause must have exactly 3 literals (e.g. 1,-2,3).")
        clauses.append(lits)

    return clauses



@app.get("/")
def index():
    return render_template("index.html", error=None)


@app.post("/run")
def run():
    try:
        problem = request.form.get("problem", "knapsack")
        algorithm = request.form.get("algorithm", "sade")
        max_nfe = int(request.form.get("max_nfe", "300"))
        pop = int(request.form.get("population_size", "20"))
        threshold = float(request.form.get("threshold", "0.5"))

        if problem == "knapsack":
            capacity = int(request.form.get("capacity", "0"))
            values = parse_csv_ints(request.form.get("values", ""))
            weights = parse_csv_ints(request.form.get("weights", ""))

            #penalty_raw = request.form.get("penalty", "").strip()
            #penalty = float(penalty_raw) if penalty_raw else None

            if capacity <= 0:
                raise ValueError("Capacity must be > 0.")
            if len(values) == 0 or len(weights) == 0:
                raise ValueError("Values and weights must not be empty.")
            if len(values) != len(weights):
                raise ValueError("Values and weights must have the same length.")

            result = run_knapsack(values, weights, capacity, algorithm, max_nfe, pop, threshold)
            return render_template("result.html", result=result)

        elif problem == "setcover":
            n_elements = int(request.form.get("sc_n_elements", "0"))
            costs = parse_csv_floats(request.form.get("sc_costs", ""))
            subsets = parse_subsets(request.form.get("sc_subsets", ""))

            penalty_raw = request.form.get("sc_penalty", "").strip()
            penalty = float(penalty_raw) if penalty_raw else 1e8

            if n_elements <= 0:
                raise ValueError("Total elements (n) must be > 0.")
            if len(costs) == 0:
                raise ValueError("Costs must not be empty.")
            if len(subsets) == 0:
                raise ValueError("Subsets must not be empty.")
            if len(costs) != len(subsets):
                raise ValueError("Costs and subsets must have the same count (one cost per subset).")

            result = run_setcover(n_elements, subsets, costs, algorithm, max_nfe, pop, threshold, penalty)
            return render_template("result.html", result=result)
        
        elif problem == "3sat":
            n_vars = int(request.form.get("sat_n_vars", "0"))
            clauses = parse_3sat_clauses(request.form.get("sat_clauses", ""))

            if n_vars <= 0:
                raise ValueError("n_vars must be > 0.")
            if len(clauses) == 0:
                raise ValueError("Clauses must not be empty.")

            #validate literals are in range
            for c in clauses:
                for lit in c:
                    if abs(lit) < 1 or abs(lit) > n_vars:
                        raise ValueError(f"Literal {lit} out of range for n_vars={n_vars}.")

            result = run_3sat(n_vars, clauses, algorithm, max_nfe, pop, threshold)
            return render_template("result.html", result=result)
        
        elif problem == "maxclique":
            n_nodes = int(request.form.get("mc_n_nodes", "0"))
            density = float(request.form.get("mc_density", "0.5"))

            penalty_raw = request.form.get("mc_penalty", "").strip()
            penalty = float(penalty_raw) if penalty_raw else None

            seed_raw = request.form.get("mc_seed", "").strip()
            seed = int(seed_raw) if seed_raw else None

            if n_nodes < 2:
                raise ValueError("Number of nodes must be >= 2.")
            if not (0.0 <= density <= 1.0):
                raise ValueError("Density must be between 0 and 1.")

            result = run_maxclique(n_nodes, density, algorithm, max_nfe, pop, threshold, penalty, seed)
            return render_template("result.html", result=result)

        else:
            raise ValueError("Unknown problem selected.")

    except Exception as e:
        return render_template("index.html", error=str(e))


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
