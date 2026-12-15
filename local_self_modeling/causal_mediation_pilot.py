"""Finite synthetic controls for distinguishing held-out behavior and causal use."""
import json
from itertools import product

I = (1, 2, 4)
BITS = range(8)


def apply(rows, value):
    return sum(((row & value).bit_count() % 2) << i for i, row in enumerate(rows))


def invertible():
    for rows in product(BITS, repeat=3):
        if len({apply(rows, a) for a in BITS}) == 8:
            yield rows


def local_training(body):
    # One zero-command readout per port, before any new goal or matrix.
    return sum((((0 ^ body) >> j) & 1) << j for j in range(3))


def study():
    score = dict(held_out=0, model=0, identity_only=0, entire_policy_swap=0,
                 compiled_policy=0, action_wire_spoof=0, one_coordinate=0,
                 predicted_error_pattern=0, sham_invariant=0)
    matrices = [m for m in invertible() if m != I]
    # Equal persistent state budget: an integer on either arm has 8 states.
    # Precompiled fixed policy policy[q] is deliberately a behavioral foil.
    policy = {(b, m, g): next(a for a in BITS if apply(m, a ^ b) == g)
              for m, b, g in product(matrices, BITS, BITS)}
    for m, actual_body, g in product(matrices, BITS, BITS):
        inv_goal = next(x for x in BITS if apply(m, x) == g)
        state = local_training(actual_body)
        proposed = inv_goal ^ state
        compiled = policy[state, m, g]
        score['held_out'] += 1
        score['model'] += apply(m, proposed ^ actual_body) == g
        score['identity_only'] += apply(m, (g ^ state) ^ actual_body) == g
        score['compiled_policy'] += apply(m, compiled ^ actual_body) == g
        for bit in I:
            donor = state ^ bit
            donor_behavior = policy[donor, m, g]
            counterfactual = inv_goal ^ donor
            score['one_coordinate'] += counterfactual == donor_behavior
            score['predicted_error_pattern'] += apply(m, counterfactual ^ actual_body) ^ g == apply(m, bit)
            score['sham_invariant'] += policy[state, m, g] == proposed
            score['entire_policy_swap'] += donor_behavior == counterfactual
            # This construction changes only the command after the controller.
            overwritten = donor_behavior
            score['action_wire_spoof'] += overwritten == counterfactual
    return {'held_out_matrices': len(matrices), 'intervention_cases': score['held_out'] * 3, **score}


def main():
    print(json.dumps(study(), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
