from collections import Counter
from unittest import TestCase

from local_self_modeling.evidence import EvidenceError
from local_self_modeling.query_language import audit, language, root, source, tick, winners
from local_self_modeling.query_language_residual import tables


class LanguageTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = source("query-language")["runs"]
        cls.rows = {(len(r["cells"]),r["seed"]):r for r in winners()}

    def test_residual_and_full_coverage(self):
        old, = [r for r in self.runs if not r["closed"]]
        self.assertEqual((old["size"],old["seed"]),(8,138))
        data = source("query-language-residual")["result"]
        self.assertEqual((data["cuts"],data["depth"],data["states"]),(0,59,246141))
        self.assertEqual(old["first"],data["first"])
        self.assertEqual(tables(self.rows[8,138],False),tables(self.rows[8,138],True))
        self.assertEqual(Counter(r["size"] for r in self.runs if r["first"][6] is not None),
                         {5:14,8:44})

    def test_all_functions_and_distributed_parity(self):
        all_words, = [r for r in self.runs if None not in r["nonempty"]]
        self.assertEqual((all_words["size"],all_words["seed"]),(5,161))
        self.assertEqual(max(map(len,all_words["nonempty"])),9)
        row = self.rows[8,174]
        state = root(row)
        self.assertFalse({6,9}.intersection(state))
        for _ in range(3):
            state = tick(row["cells"],state,0)
        self.assertEqual([tick(row["cells"],state,0,g)[row["outputs"][3]] for g in (0,1)],[6,9])

    def test_bad_edges_and_shortest_words(self):
        row = self.rows[5,77]
        r = language(row)
        audit(row,r)
        with self.assertRaises(EvidenceError):
            audit(row,dict(r,first=[None]*16))
        r["graph"][0][-1] = None
        with self.assertRaises(EvidenceError):
            audit(row,r)
