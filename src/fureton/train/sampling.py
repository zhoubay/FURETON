"""Uniform protein→partner sampling with distinct endpoints within each batch."""
from collections.abc import Mapping
import hashlib
import random


def _accession(value):
    if not isinstance(value, str) or not value or "\0" in value or any(c.isspace() for c in value):
        raise ValueError("Protein accessions must be nonempty strings without whitespace")
    return value


def _integer(value, name, minimum):
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


class PositivePairGraph:
    """Compact bidirectional CSR for stored unordered positive relations.

    Accessions are sorted and include isolated proteins. Relation order is
    retained within each adjacency row, making seeded draws reproducible.
    ``pairs`` must be a repeatable iterable or a callable returning a new
    iterator on each call. Each row is a ``(query, candidate)`` pair or a
    mapping with ``query`` and ``candidate`` fields.

    Unknown endpoints, self-pairs and repeated unordered relations are
    rejected; the graph never silently drops missing feature inputs.
    """

    def __init__(self, accessions, pairs):
        import numpy as np

        if isinstance(accessions, (str, bytes)):
            raise ValueError("Accessions must be an iterable of protein identifiers")
        try:
            ids = tuple(_accession(value) for value in accessions)
        except TypeError as exc:
            raise ValueError("Accessions must be an iterable of protein identifiers") from exc
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate protein accession")
        if len(ids) > np.iinfo(np.int32).max:
            raise ValueError("Too many accessions for the compact adjacency index")
        self.accessions = tuple(sorted(ids))
        self.accession_to_id = {acc: index for index, acc in enumerate(self.accessions)}
        if callable(pairs):
            factory = pairs
        else:
            try:
                iterator = iter(pairs)
            except TypeError as exc:
                raise ValueError("Pairs must be a repeatable iterable or an iterator factory") from exc
            if iterator is pairs:
                raise ValueError("Pairs must be replayable; pass a callable returning a fresh iterator")
            factory = lambda: iter(pairs)

        def edges():
            for row in factory():
                if isinstance(row, Mapping):
                    if "query" not in row or "candidate" not in row:
                        raise ValueError("Positive relation requires query and candidate")
                    q, c = row["query"], row["candidate"]
                else:
                    if isinstance(row, (str, bytes)):
                        raise ValueError("Positive relation must contain two accession strings")
                    try:
                        q, c = row
                    except (TypeError, ValueError) as exc:
                        raise ValueError("Positive relation must contain two accession strings") from exc
                _accession(q); _accession(c)
                if q == c:
                    raise ValueError("Self-pairs cannot be positive training relations")
                q_id, c_id = self.accession_to_id.get(q), self.accession_to_id.get(c)
                if q_id is None or c_id is None:
                    raise ValueError("Positive relation references an unknown accession")
                yield q, c, q_id, c_id

        counts = np.zeros(len(ids), dtype=np.int64)
        first_digest = hashlib.sha256()
        self.source_pair_count = self.pair_count = 0
        for q, c, q_id, c_id in edges():
            first_digest.update((q + "\0" + c + "\0").encode("utf-8"))
            self.source_pair_count += 1
            counts[q_id] += 1; counts[c_id] += 1
            self.pair_count += 1
        self.offsets = np.empty(len(ids) + 1, dtype=np.int64)
        self.offsets[0] = 0
        np.cumsum(counts, out=self.offsets[1:])
        self.candidate_ids = np.empty(int(self.offsets[-1]), dtype=np.int32)
        positions = self.offsets[:-1].copy()
        second_digest = hashlib.sha256()
        for q, c, q_id, c_id in edges():
            second_digest.update((q + "\0" + c + "\0").encode("utf-8"))
            if positions[q_id] >= self.offsets[q_id + 1] or positions[c_id] >= self.offsets[c_id + 1]:
                raise ValueError("Positive relation source changed between CSR passes")
            self.candidate_ids[positions[q_id]] = c_id; positions[q_id] += 1
            self.candidate_ids[positions[c_id]] = q_id; positions[c_id] += 1
        if first_digest.digest() != second_digest.digest() or not np.array_equal(positions, self.offsets[1:]):
            raise ValueError("Positive relation source changed between CSR passes")
        self.eligible_query_ids = np.flatnonzero(counts).astype(np.int32)
        for q_id in self.eligible_query_ids:
            row = self.candidate_ids[self.offsets[q_id]:self.offsets[q_id + 1]]
            if np.unique(row).size != row.size:
                raise ValueError("Duplicate unordered positive relation")
        self.relation_order_sha256 = first_digest.hexdigest()
        for array in (self.offsets, self.candidate_ids, self.eligible_query_ids):
            array.flags.writeable = False

    def __len__(self):
        return len(self.eligible_query_ids)

    @property
    def stats(self):
        return {"accession_count": len(self.accessions), "eligible_protein_count": len(self),
                "positive_relation_count": self.pair_count,
                "directed_adjacency_count": len(self.candidate_ids),
                "relation_order_sha256": self.relation_order_sha256}

    def neighbors(self, query_id):
        """Return the ordered, read-only partner-ID view for one protein ID."""
        _integer(query_id, "query_id", 0)
        if query_id >= len(self.accessions):
            raise ValueError("query_id is outside the accession index")
        return self.candidate_ids[self.offsets[query_id]:self.offsets[query_id + 1]]


def make_graph(accessions, pairs):
    return PositivePairGraph(accessions, pairs)


class UniformPositiveBatchSampler:
    """Fresh uniform protein→partner proposals, rejecting used endpoints.

    Proposals use replacement across batches and epochs. For zero-based epoch
    ``e``, Python's local random generator is seeded with ``seed + e``. Both
    random draws occur before rejecting a proposal with a repeated endpoint.
    Impossible or highly concentrated graphs fail after a bounded number of
    attempts rather than waiting indefinitely.
    """

    def __init__(self, graph, samples_per_epoch=3_500_000, batch_size=256, seed=42):
        if not isinstance(graph, PositivePairGraph):
            raise ValueError("graph must be a PositivePairGraph")
        _integer(samples_per_epoch, "samples_per_epoch", 2)
        _integer(batch_size, "batch_size", 2)
        _integer(seed, "seed", 0)
        self.graph = graph
        self.samples_per_epoch, self.batch_size, self.seed = samples_per_epoch, batch_size, seed
        self.epoch = 0
        self.batch_sizes = [batch_size] * (samples_per_epoch // batch_size)
        remainder = samples_per_epoch % batch_size
        if remainder == 1 and self.batch_sizes and batch_size >= 3:
            self.batch_sizes[-1] -= 1
            self.batch_sizes.append(2)
        elif remainder >= 2:
            self.batch_sizes.append(remainder)
        elif remainder == 1:
            raise ValueError("Cannot partition samples into batches with at least two pairs")
        if not self.batch_sizes:
            raise ValueError("No trainable batch can be formed")
        if len(graph.eligible_query_ids) < 2 * max(self.batch_sizes):
            raise ValueError("Not enough distinct eligible proteins for the requested batch size")

    def set_epoch(self, epoch):
        _integer(epoch, "epoch", 0)
        self.epoch = epoch

    def __len__(self):
        return len(self.batch_sizes)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        query_ids = self.graph.eligible_query_ids
        offsets, candidate_ids = self.graph.offsets, self.graph.candidate_ids
        for batch_size in self.batch_sizes:
            batch, used = [], set()
            attempts, max_attempts = 0, 1000 + 50 * batch_size
            while len(batch) < batch_size:
                attempts += 1
                if attempts > max_attempts:
                    raise ValueError("Could not form a batch with distinct protein endpoints; reduce batch size or inspect positive relations")
                q_id = int(query_ids[rng.randrange(len(query_ids))])
                start, end = int(offsets[q_id]), int(offsets[q_id + 1])
                c_id = int(candidate_ids[rng.randrange(start, end)])
                if q_id in used or c_id in used:
                    continue
                batch.append((q_id, c_id))
                used.add(q_id); used.add(c_id)
            yield batch
