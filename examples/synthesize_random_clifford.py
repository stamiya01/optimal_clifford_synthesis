from clifford_depth import maslov_zindorf, random_clifford, synthesize

n = 64
target = random_clifford(n, seed=1)

circuits = {
    "heuristic": synthesize(target, method="heuristic"),
    "guaranteed": synthesize(target, method="guaranteed"),
    "Maslov-Zindorf": maslov_zindorf.synthesize(target),
}
for name, circuit in circuits.items():
    print(f"{name}: depth {circuit.two_qubit_depth()}")
