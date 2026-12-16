from pathlib import Path
import unittest

from local_self_modeling import native_transfer_cost as native
from local_self_modeling import transfer_cost, transfer_cost_reference as ref
from local_self_modeling import transfer_sequence as sequence
from local_self_modeling.evidence import EvidenceError
from local_self_modeling.validation import read_validation


def archive(study):
    return read_validation(Path(__file__).resolve().parents[1] / f"results/{study}.json.gz")


class TransferCostTests(unittest.TestCase):
    def test_complete_policy_and_adversary(self):
        data = archive("transfer-cost")
        self.assertEqual(ref.verify(data), 9)
        self.assertEqual(data, transfer_cost.evidence())
        self.assertEqual([case["cost"] for case in data["cases"]], [2, 2, 3, 3, 3, 7, 6, 5, 4])
        self.assertEqual(data["cases"][5]["perfect_rules"],
                         [[2, 10752], [4, 18816], [8, 9408], [16, 1344]])

    def test_reject_missing_or_forged_decisions(self):
        for mutate in (lambda nodes: nodes.pop(),
                       lambda nodes: nodes[0][3][0].__setitem__(1, 1),
                       lambda nodes: nodes.append(nodes[0])):
            data = archive("transfer-cost")
            mutate(data["cases"][0]["nodes"])
            with self.assertRaises(EvidenceError):
                ref.verify(data)

    def test_sequential_minimax_with_one_fixed_encoding(self):
        data = archive("transfer-sequence")
        self.assertEqual(sequence.verify(data), 297)
        self.assertEqual(data, sequence.evidence())
        costs = data["cases"][-1]["costs"]
        self.assertEqual(costs, [0, 7] + [5 * k + 3 for k in range(2, 33)])
        self.assertEqual(next(k for k, cost in enumerate(costs) if 24 + 4 * k < cost), 22)
        self.assertEqual(sum(len(seconds) for _, seconds in data["cases"][-1]["pairs"]), 2944)

    def test_invalid_extension_or_horizon(self):
        data = archive("transfer-sequence")
        data["cases"][-1]["pairs"][1][1].pop()
        with self.assertRaises(EvidenceError):
            sequence.verify(data)
        data = archive("transfer-sequence")
        data["cases"][-1]["costs"][22] -= 1
        with self.assertRaises(EvidenceError):
            sequence.verify(data)

    def test_closed_form_against_rank_recursion(self):
        for n in range(1, 25):
            prev = [0] * (n + 1)
            for k in range(1, 2 * n + 5):
                current = [(n + 1) * k] * (n + 1)
                for r in range(n):
                    groups, size = 2 ** r, 2 ** (n - r)
                    split = groups + 1 if size == 2 else groups * (size - 1)
                    current[r] = max(prev[r] + r + 1 + size // 2, prev[r + 1] + split)
                self.assertEqual(current, [sequence.worst_cost(n, r, k) for r in range(n + 1)])
                if n >= 2 and k >= 2:
                    total = sequence.advance_costs(n, k)
                    self.assertEqual(total[-1] - total[-3], 2 * n + 1)
                prev = current
        with self.assertRaises(ValueError):
            sequence.worst_cost(3, 4, 0)

    def test_cost_of_partial_advance_course(self):
        self.assertEqual(sequence.advance_costs(3, 0), [0, 7, 13, 17])
        self.assertEqual(sequence.advance_costs(3, 7), [38, 38, 42, 45])
        self.assertEqual(sequence.advance_costs(3, 8), [43, 42, 46, 49])
        self.assertEqual(sequence.advance_costs(3, 22), [113, 98, 102, 105])
        for n in range(1, 9):
            for k in range(10):
                for r, cost in enumerate(sequence.advance_costs(n, k)):
                    advance = sum(2 ** n - 2 ** j for j in range(r))
                    self.assertEqual(cost - advance, sequence.predicted(n, r, k))
        with self.assertRaises(ValueError):
            sequence.advance_costs(3, -1)


class NativeTransferCostTests(unittest.TestCase):
    def test_interventions_and_unseen_nonlinearity(self):
        data = archive("native-transfer-cost")
        native.audit(data)
        plain, swapped = data["cases"]
        for a, b in zip(plain["runs"], swapped["runs"]):
            self.assertEqual(a["training"], b["training"])
        for case in data["cases"]:
            self.assertEqual(case["runs"][0]["training"], case["runs"][16]["training"])
            for run in case["runs"]:
                rule = run["rule"]
                for address, x, branches in run["rows"]:
                    failures = {key: [goal != out for goal, (_, out) in enumerate(branch[1])]
                                for key, branch in branches.items()}
                    pair = address in (3, 7)
                    if rule == 16:
                        self.assertEqual(failures["reuse"], [pair] * 2)
                        continue
                    self.assertEqual(failures["reuse"], [False, False])
                    high = bool(rule & 4)
                    self.assertEqual(failures["bypass"], [case["swapped"] and pair and high] * 2)
                    self.assertEqual(failures["flip_coordinate"], [high] * 2)
                    self.assertEqual(failures["flip_weight"], [bool(x[2])] * 2)

    def test_reject_forged_receipt_or_prediction(self):
        data = archive("native-transfer-cost")
        data["cases"][0]["old"][0][0] ^= 1
        with self.assertRaises(EvidenceError):
            native.audit(data)
        data = archive("native-transfer-cost")
        data["cases"][1]["runs"][4]["rows"][0][2]["bypass"][0] ^= 1
        with self.assertRaises(EvidenceError):
            native.audit(data)


class OnlineLearnerTests(unittest.TestCase):
    @staticmethod
    def play(labels, table, independent=False):
        from local_self_modeling.transfer_learner import learn

        seen = set()

        def succeeds(address, command, goal):
            if address in seen or address not in range(len(labels)):
                raise AssertionError("duplicate or invalid probe")
            seen.add(address)
            return (command ^ (table >> address & 1)) == goal

        values, after = learn(labels, succeeds, independent=independent)
        if sum(bit << a for a, bit in enumerate(values)) != table:
            raise AssertionError("wrong learned action")
        return after, len(seen)

    def test_every_two_task_history(self):
        for row in archive("transfer-sequence")["cases"]:
            n, r = row["n"], row["r"]
            labels = tuple(a % (2 ** r) for a in range(2 ** n))
            worst = [0, 0, 0]
            for first, seconds in row["pairs"]:
                after, used = self.play(labels, first)
                worst[1] = max(worst[1], used)
                for second in seconds:
                    _, more = self.play(after, second)
                    worst[2] = max(worst[2], used + more)
            self.assertEqual(worst, row["costs"][:3])

    def test_advance_course_and_hidden_permutation(self):
        from random import Random

        for n in range(1, 9):
            body = list(range(2 ** n))
            Random(n).shuffle(body)
            labels = (0,) * len(body)
            for r in range(n):
                table = sum(((x >> r) & 1) << a for a, x in enumerate(body))
                labels, used = self.play(labels, table, independent=True)
                self.assertLessEqual(used, 2 ** n - 2 ** r)
            self.assertEqual(labels, tuple(body))
            table = sum((x.bit_count() % 2) << a for a, x in enumerate(body))
            self.assertEqual(self.play(labels, table), (labels, n + 1))

    def test_reject_inconsistent_interfaces(self):
        from local_self_modeling.transfer_learner import learn

        for labels in ((), (0, 0, 0), (0, 0, 0, 1), (0, 2), (False, 0)):
            with self.assertRaises(ValueError):
                learn(labels, lambda *_: 1)
        with self.assertRaises(ValueError):
            learn((0, 1), lambda *_: 1, independent=True)
        with self.assertRaises(ValueError):
            learn((0, 0), lambda *_: None)
