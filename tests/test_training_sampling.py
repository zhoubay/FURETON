"""Small graph and deterministic sampling checks without protein models."""
from collections import Counter
import importlib.util
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fureton.train.sampling import PositivePairGraph, UniformPositiveBatchSampler, make_graph


@unittest.skipUnless(importlib.util.find_spec("numpy"), "optional NumPy dependency")
class TrainingSamplingTests(unittest.TestCase):
    def setUp(self):
        self.accessions = list("ABCDEFGHIJKL")
        self.pairs = [("A", "B"), ("A", "C"), ("B", "C"), ("D", "E"), ("F", "G"), ("H", "I"), ("J", "K")]
        self.graph = PositivePairGraph(reversed(self.accessions), self.pairs)

    def test_csr_is_bidirectional_compact_and_keeps_candidate_order(self):
        import numpy as np
        self.assertEqual(self.graph.accessions, tuple(self.accessions))
        self.assertEqual(self.graph.eligible_query_ids.tolist(), list(range(11)))
        self.assertEqual(self.graph.neighbors(0).tolist(), [1, 2])
        self.assertEqual(self.graph.neighbors(1).tolist(), [0, 2])
        self.assertEqual(self.graph.neighbors(11).tolist(), [])
        self.assertEqual((self.graph.pair_count, self.graph.source_pair_count), (7, 7))
        self.assertEqual(self.graph.offsets.dtype, np.dtype("int64"))
        self.assertEqual(self.graph.candidate_ids.dtype, np.dtype("int32"))
        self.assertEqual(self.graph.candidate_ids.size, 2 * len(self.pairs))
        with self.assertRaises(ValueError):
            self.graph.candidate_ids[0] = 3

    def test_replayable_generator_and_mapping_records_match_list_construction(self):
        calls = 0
        def records():
            nonlocal calls
            calls += 1
            yield from ({"query": q, "candidate": c, "shared": {"MF": ["GO:toy"]}} for q, c in self.pairs)
        graph = make_graph(self.accessions, records)
        self.assertEqual(calls, 2)
        self.assertEqual(graph.candidate_ids.tolist(), self.graph.candidate_ids.tolist())
        self.assertEqual(graph.relation_order_sha256, self.graph.relation_order_sha256)
        with self.assertRaisesRegex(ValueError, "replayable"):
            PositivePairGraph(self.accessions, iter(self.pairs))

    def test_exact_random_draw_order_matches_an_independent_reference(self):
        sampler = UniformPositiveBatchSampler(self.graph, samples_per_epoch=20, batch_size=4, seed=42)
        # Reference uses string adjacency and random.choice; it does not use CSR.
        adjacency = {acc: [] for acc in sorted(self.accessions)}
        for q, c in self.pairs:
            adjacency[q].append(c); adjacency[c].append(q)
        eligible = [acc for acc, neighbors in adjacency.items() if neighbors]
        for epoch in (0, 1, 7):
            sampler.set_epoch(epoch)
            rng = random.Random(42 + epoch)
            expected = []
            for size in [4] * 5:
                batch, used = [], set()
                while len(batch) < size:
                    q = rng.choice(eligible)
                    c = rng.choice(adjacency[q])
                    if q in used or c in used:
                        continue
                    batch.append((self.accessions.index(q), self.accessions.index(c)))
                    used.update((q, c))
                expected.append(batch)
            self.assertEqual(list(sampler), expected)

    def test_seed_epoch_replay_uniqueness_and_with_replacement(self):
        sampler = UniformPositiveBatchSampler(self.graph, samples_per_epoch=120, batch_size=4)
        global_state = random.getstate()
        first = list(sampler)
        self.assertEqual(list(sampler), first)
        self.assertEqual(random.getstate(), global_state)
        sampler.set_epoch(1)
        second = list(sampler)
        self.assertNotEqual(first, second)
        sampler.set_epoch(0)
        self.assertEqual(list(sampler), first)
        for batch in first + second:
            endpoints = [value for pair in batch for value in pair]
            self.assertEqual(len(endpoints), len(set(endpoints)))
            for q, c in batch:
                self.assertIn(c, self.graph.neighbors(q))
        drawn = [tuple(sorted(pair)) for batch in first for pair in batch]
        self.assertLess(len(set(drawn)), len(drawn))
        self.assertEqual(sum(map(len, first)), 120)

    def test_first_draw_is_uniform_over_proteins_then_their_partners(self):
        # Unequal degrees distinguish protein-uniform proposals from edge-uniform.
        pairs = [("A", "B"), ("A", "C"), ("A", "D"), ("A", "E"), ("F", "G"), ("H", "I")]
        graph = PositivePairGraph(list("ABCDEFGHI"), pairs)
        batches = UniformPositiveBatchSampler(graph, samples_per_epoch=20000, batch_size=2, seed=19)
        queries, partners = Counter(), Counter()
        for batch in batches:
            q, c = batch[0]
            queries[q] += 1
            if q == 0:
                partners[c] += 1
        for count in queries.values():
            self.assertLess(abs(count - 10000 / 9), 130)
        self.assertEqual(set(partners), {1, 2, 3, 4})
        for count in partners.values():
            self.assertLess(abs(count - queries[0] / 4), 65)

    def test_partial_batches_keep_at_least_two_pairs_and_exact_epoch_count(self):
        for samples, size, expected in ((10, 4, [4, 4, 2]), (9, 4, [4, 3, 2]),
                                        (5, 4, [3, 2]), (2, 4, [2]), (4, 4, [4]), (6, 3, [3, 3])):
            with self.subTest(samples=samples, size=size):
                sampler = UniformPositiveBatchSampler(self.graph, samples, size)
                self.assertEqual([len(batch) for batch in sampler], expected)
                self.assertEqual(len(sampler), len(expected))
                self.assertEqual(sum(expected), samples)
        with self.assertRaisesRegex(ValueError, "partition"):
            UniformPositiveBatchSampler(self.graph, 5, 2)

    def test_unknown_endpoint_is_not_filtered_and_stats_are_exact(self):
        self.assertEqual(self.graph.stats, {"accession_count": 12, "eligible_protein_count": 11,
            "positive_relation_count": 7, "directed_adjacency_count": 14,
            "relation_order_sha256": self.graph.relation_order_sha256})
        with self.assertRaisesRegex(ValueError, "unknown"):
            PositivePairGraph(["A", "B", "C"], [("A", "B"), ("B", "X")])

    def test_damaged_input_duplicate_self_unknown_and_changed_iterator_rejected(self):
        for pairs in ([("A", "A")], [("A", "Z")], [("A", "B"), ("A", "B")],
                      [("A", "B"), ("B", "A")], [("A",)], ["AB"],
                      [{"query": "A"}], [("A", 3)]):
            with self.subTest(pairs=pairs), self.assertRaises(ValueError):
                PositivePairGraph(self.accessions, pairs)
        for accessions in (["A", "A"], [""], ["A B"], [None], None, "AB"):
            with self.subTest(accessions=accessions), self.assertRaises(ValueError):
                PositivePairGraph(accessions, [])
        with self.assertRaises(ValueError):
            PositivePairGraph(self.accessions, None)
        calls = 0
        def changing():
            nonlocal calls
            calls += 1
            return iter(self.pairs if calls == 1 else list(reversed(self.pairs)))
        with self.assertRaisesRegex(ValueError, "changed"):
            PositivePairGraph(self.accessions, changing)

    def test_degenerate_graphs_fail_instead_of_hanging(self):
        for graph in (PositivePairGraph([], []), PositivePairGraph(["A", "B"], [("A", "B")])):
            with self.assertRaisesRegex(ValueError, "Not enough"):
                UniformPositiveBatchSampler(graph, samples_per_epoch=2, batch_size=2)
        # Four eligible vertices pass the count guard, but a star has no
        # matching of two pairs. The bounded proposal loop must still fail.
        star = PositivePairGraph(list("ABCD"), [("A", "B"), ("A", "C"), ("A", "D")])
        with self.assertRaisesRegex(ValueError, "Could not form"):
            list(UniformPositiveBatchSampler(star, samples_per_epoch=2, batch_size=2))

    def test_invalid_sampler_sizes_seeds_and_epochs_are_rejected(self):
        for kwargs in ({"samples_per_epoch": 1}, {"samples_per_epoch": True}, {"batch_size": 1},
                       {"batch_size": 2.5}, {"seed": -1}, {"seed": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                UniformPositiveBatchSampler(self.graph, **kwargs)
        sampler = UniformPositiveBatchSampler(self.graph, 4, 2)
        for epoch in (-1, .5, True):
            with self.assertRaises(ValueError):
                sampler.set_epoch(epoch)


if __name__ == "__main__":
    unittest.main()
