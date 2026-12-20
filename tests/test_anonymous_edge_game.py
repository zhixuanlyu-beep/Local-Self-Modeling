"""Cross-check the all-n midpoint lower bound and the limits of simpler choices."""
from copy import deepcopy
from itertools import product
import unittest

from local_self_modeling import anonymous_edge_checks as checks
from local_self_modeling import anonymous_edge_game as game
from scripts import audit_anonymous_edges as audit


class EdgeGameTests(unittest.TestCase):
    def test_one_state_tables(self):
        for row in product(range(4), repeat=4):
            for n, bit in product((2, 3, 4, 7, 8), (0, 1)):
                physical = game.challenge(row, n, bit=bit)
                self.assertEqual(physical, audit.instance(row, n, 0, bit))
                self.assertEqual(len(physical["word"]), (5*n-1)//2)
                self.assertLessEqual(len(physical["word"])+physical["skipped"], game.horizon(n))

    def test_held_outward_edge_and_eviction(self):
        a = game.Band()
        self.assertEqual(a.take(3, -1, 0), (-1, None))
        self.assertEqual(a.vertex, 0)
        for j in (0, 1):
            self.assertEqual(a.take(3, 1, 1), (j, None))
        self.assertEqual(a.take(3, 1, 0), (2, -1))
        self.assertEqual(a, game.Band(0, 3, 2, 1))
        self.assertEqual(a.inward(), -1)
        for _ in range(2):
            a.take(3, -1, 1)
        self.assertEqual(a.take(3, -1, 0), (-1, 2))
        self.assertEqual(a, game.Band(-1, 2, 0, -1))

    def test_age_inequality_on_strokes(self):
        # Check (4) on every candidate old edge, even when a later stop would
        # make the condition vacuous. The second bridge reaches equality.
        margins = []
        bridges = ([], [(1, 1, 0), (0, 1, 1)], [(1, -1, 1), (1, 1, 1)])
        for n in range(3, 53):
            for width, bridge in product(range(1, n), bridges):
                moves = [(0, 1, 1)]*width+bridge+[(1, 1, 1)]*(n+1)
                axes, last = [game.Band(), game.Band()], [{}, {}]
                for t, (fixed, sign, flip) in enumerate(moves, 1):
                    for r, axis in enumerate(axes):
                        direction = sign if fixed == r else axis.inward()
                        edge, lost = axis.take(n, direction, flip)
                        last[r][edge] = t
                        if lost is not None:
                            break
                    if lost is not None:
                        break
                if lost is None or r != 1:
                    continue
                x = axes[0].vertex
                slack = t-len(last[0])-n
                depth = (len(last[0])-1)//2
                if slack+depth >= (n-1)//2:
                    continue
                for j, b in last[0].items():
                    z = max(x-j-1, j-x)
                    if z > t-last[1][lost]-n:
                        margins.append(t-b-z-(n-2-slack-depth))
        self.assertGreater(len(margins), 10000)
        self.assertEqual(min(margins), 0)

    def test_replay_detects_changed_start_or_word(self):
        n = 8
        rule = game.expand(dict(slots=game.slots(n)))
        example = game.challenge(rule, n, start=6)
        self.assertEqual((example["skipped"], example["initial"]), (6, 289))
        audit.physical(rule, example)
        for key, value in [("initial", 6), ("word", example["word"][:-1]),
                           ("final", [0, example["local"]])]:
            with self.assertRaises(ValueError):
                audit.physical(rule, {**example, key: value})

    def test_full_suffix_graph_and_controls(self):
        for n in range(2, 6):
            self.assertEqual(checks.enumerate_game(n), audit.graph(n))
        for n, mode in [(3, "recent"), (3, "exit"), (7, "common")]:
            row = checks.counterexample(n, mode)
            audit.loop(row)
            changed = deepcopy(row)
            changed["moves"][row["repeat"]][2] *= -1
            with self.assertRaises(ValueError):
                audit.loop(changed)
            with self.assertRaises(ValueError):
                audit.loop({**row, "repeat": len(row["moves"])})

    def test_exit_is_away_from_latest_edge(self):
        a = checks.Axis(2, 1, (0, 1))
        self.assertEqual(a.sign(), -1)
        self.assertEqual(a.sign(ignore=True), 1)
        self.assertEqual(audit.choose(((1, 0), (1, 1))), -1)
        self.assertEqual(audit.choose(((0, 1), (1, 1))), 1)

    def test_predictable_goals(self):
        for h in range(1, 6):
            for word in product(range(2), repeat=h):
                audit.check_period(word, checks.period_row(word))
        for n, r, first in product(range(2, 19), (0, 1), (0, 1)):
            x, edges = 0, []
            for t in range(2*n+1):
                g = (first+t) % 2
                direction = 2*((1-g) ^ (r*g))-1
                edges.append(min(x, x+direction))
                x += direction*(1-g)
            self.assertEqual(max(edges)-min(edges), n)

    def test_invalid_inputs(self):
        for row, n, start, bit in [([], 4, 0, 0), ([0]*4, 1, 0, 0), ([0]*4, 4, 1, 0),
                                   ([0]*4, 4, 0, 2), ([4]*4, 4, 0, 0),
                                   ([True]*4, 4, 0, 0), ([1, 2, 3], 4, 0, 0)]:
            with self.assertRaises(ValueError):
                game.challenge(row, n, start, bit)


if __name__ == "__main__":
    unittest.main()
