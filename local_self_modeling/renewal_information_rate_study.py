"""Check the controlled information rate and finite calibration examples."""

from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import product
from pathlib import Path

from .attribution_route_revocation_study import allocation_weight
from .attribution_sequential_routes_study import fraction_pair
from .evidence import check_replay
from .framework_drift_study import load
from .framework_noise_study import EvidenceDigest
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "renewal-information-rate.json"
STATES = ACTIONS = (0, 1)
SWITCH = ((Fraction(1, 8), Fraction(3, 4)), (Fraction(1, 8), Fraction(3, 4)))
BITS = ((1, 0), (2, 0))
REWARD = tuple(tuple(Fraction(bits, 2) for bits in row) for row in BITS)
STEP_MASS = 2 * 8 * 16


def policy_rows(switch, reward, policy):
    if policy is None:
        return tuple(sum(row) / len(row) for row in switch), tuple(sum(row) / len(row) for row in reward)
    return tuple(switch[s][policy[s]] for s in STATES), tuple(reward[s][policy[s]] for s in STATES)


def gain_and_bias(switch, reward, policy):
    (forward, backward), (first, second) = policy_rows(switch, reward, policy)
    gain = (backward * first + forward * second) / (forward + backward)
    return gain, (Fraction(0), (gain - first) / forward)


def best_feedback(switch, reward):
    return max(product(ACTIONS, repeat=len(STATES)), key=lambda policy: gain_and_bias(switch, reward, policy)[0])


def verify_bellman(switch, reward, policy, gain, bias):
    for state in STATES:
        values = tuple(reward[state][action] + (1 - switch[state][action]) * bias[state]
                       + switch[state][action] * bias[1 - state] - bias[state] for action in ACTIONS)
        check_replay(max(values), gain, "the potential upper-bounds every action")
        check_replay(values[policy[state]], gain, "feedback attains the bound at each state")


def grid_checks(transitions, rewards):
    digest = EvidenceDigest()
    for move_rows in product(transitions, repeat=4):
        switch = (move_rows[:2], move_rows[2:])
        for reward_rows in product(rewards, repeat=4):
            reward = (reward_rows[:2], reward_rows[2:])
            policy = best_feedback(switch, reward)
            gain, bias = gain_and_bias(switch, reward, policy)
            verify_bellman(switch, reward, policy, gain, bias)
            span = max(bias) - min(bias)
            values = (Fraction(0), Fraction(0))
            for trials in range(1, 7):
                values = tuple(max(reward[state][action] + (1 - switch[state][action]) * values[state]
                                   + switch[state][action] * values[1 - state] for action in ACTIONS) for state in STATES)
                check_replay(all(abs(value - trials * gain) <= span for value in values), True,
                             "independent finite-horizon optimization stays within the potential bound")
            digest.record([tuple(map(fraction_pair, move_rows)), tuple(map(fraction_pair, reward_rows)), policy,
                           fraction_pair(gain), tuple(map(fraction_pair, bias)), tuple(map(fraction_pair, values))])
    return digest.summary()


def receipt_masses(bits, law):
    outcomes = defaultdict(int)
    for word in product((0, 1), repeat=bits):
        hits = sum(word)
        exponent = 2 * hits - bits
        mass = 3 ** (hits if law == 1 else bits - hits)
        outcomes[exponent] += mass * 4 ** (2 - bits)
    return outcomes


def physical_rows(policy, law):
    rows = []
    for state in STATES:
        outcomes = defaultdict(int)
        for action in ACTIONS:
            choose = 1 if policy is None else 2 * int(action == policy[state])
            for target in STATES:
                weight = SWITCH[state][action] if target != state else 1 - SWITCH[state][action]
                for exponent, mass in receipt_masses(BITS[state][action], law).items():
                    outcomes[target, exponent] += choose * int(8 * weight) * mass
        check_replay(sum(outcomes.values()), STEP_MASS, "exact physical one-move normalization")
        rows.append(tuple((target, k, mass) for (target, k), mass in outcomes.items() if mass))
    return rows


def propagate(distribution, rows):
    after = defaultdict(int)
    for (state, exponent), mass in distribution.items():
        for target, increment, weight in rows[state]:
            after[target, exponent + increment] += mass * weight
    return after


def threshold_exponent(alpha):
    value, exponent = Fraction(1), 0
    while alpha * value < 1:
        value *= 3
        exponent += 1
    return exponent


def verify_physical_likelihood(null, alternative, total):
    check_replay((sum(null.values()), sum(alternative.values())), (total, total), "physical probability is conserved")
    check_replay(set(null), set(alternative), "both physical laws have the same positive support")
    for (state, exponent), mass in null.items():
        p1 = alternative[state, exponent]
        if exponent >= 0:
            check_replay(p1, mass * 3 ** exponent, "exact likelihood ratio above one")
        else:
            check_replay(p1 * 3 ** -exponent, mass, "exact likelihood ratio below one")


def finite_example(policy, horizons, epochs, alpha, beta):
    rows = [physical_rows(policy, law) for law in (0, 1)]
    by_entry = [[{(entry, 0): 1}, {(entry, 0): 1}] for entry in STATES]
    gain, bias = gain_and_bias(SWITCH, REWARD, policy)
    span = max(bias) - min(bias)
    thresholds = {epoch: (alpha * allocation_weight("dyadic", epoch - 1)) for epoch in epochs}
    cutoffs = {epoch: threshold_exponent(spend) for epoch, spend in thresholds.items()}
    first_budgets, checks = {}, []
    total = 1
    for trials in range(1, max(horizons) + 1):
        total *= STEP_MASS
        by_entry = [[propagate(d, r) for d, r in zip(pair, rows)] for pair in by_entry]
        if trials in horizons:
            means = []
            for null, alternative in by_entry:
                verify_physical_likelihood(null, alternative, total)
                mean = Fraction(sum(k * mass for (_, k), mass in alternative.items()), total)
                check_replay(abs(mean - trials * gain) <= span, True, "actual physical evidence realizes the stationary information rate")
                means.append(fraction_pair(mean))
            checks.append({"trials": trials, "expected_log_three_exponents": means})

        for epoch, boundary in cutoffs.items():
            if epoch in first_budgets:
                continue
            alternative_power = min(Fraction(sum(mass for (_, k), mass in d1.items() if k >= boundary), total) for _, d1 in by_entry)
            if alternative_power >= 1 - beta:
                false_alarm = max(Fraction(sum(mass for (_, k), mass in d0.items() if k >= boundary), total) for d0, _ in by_entry)
                check_replay(false_alarm <= thresholds[epoch], True, "the exact finite experiment respects its spent error")
                first_budgets[epoch] = {"moves": trials, "power": fraction_pair(alternative_power), "false_alarm": fraction_pair(false_alarm)}
    return {"policy": policy, "rate_in_log_three_units": fraction_pair(gain), "bias": tuple(map(fraction_pair, bias)),
            "physical_checks": checks, "epochs": [{"epoch": j, "cutoff": cutoffs[j], "first_budget": first_budgets.get(j)} for j in epochs]}


def evidence(relearning_path):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    source = load(relearning_path, plan["attribution_route_relearning_sha256"])
    check_replay(source["study"], "attribution-route-relearning", "pinned repeated-certification baseline")
    check_replay(source["per_route_lifetime_error"], plan["epoch_error"], "same lifetime risk number for the certification example")
    grid = grid_checks(tuple(Fraction(*t) for t in plan["transition_grid"]),
                       tuple(Fraction(*r) for r in plan["reward_grid_in_log_three_units"]))
    best = best_feedback(SWITCH, REWARD)
    greedy = tuple(max(ACTIONS, key=lambda a: row[a]) for row in REWARD)
    args = (plan["finite_horizons"], plan["sample_epochs"], Fraction(*plan["epoch_error"]), Fraction(*plan["miss_probability"]))
    policies = {name: finite_example(policy, *args) for name, policy in (("rate_optimal", best), ("immediate_gain", greedy), ("fair", None))}
    check_replay([policies[name]["rate_in_log_three_units"] for name in ("rate_optimal", "immediate_gain", "fair")],
                 [(6, 7), (3, 4), (3, 8)], "strategic feedback beats both immediate gain and fair moves")
    return {"study": "renewal-information-rate", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "grid": grid, "controlled_example": policies}


def verify_renewal_information_rate(stored, relearning_path):
    expected = read_json(canonical_json(evidence(relearning_path)))
    check_replay(stored, expected, "controlled renewal information and exact likelihood evidence")
    return expected["grid"]["cases"]
