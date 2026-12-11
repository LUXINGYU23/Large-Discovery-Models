"""Covariances on variable-length sequences and optional aligned scaffolds."""

from collections import Counter
from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist

KERNELS = ("kmer", "embedding_rbf", "kmer_tk", "embedding_tk", "subsequence")


class SequenceKernel:
    def __init__(self, name, features, *, kmer_sizes=(2, 3), lengthscale=1.0, local_weight=0.5):
        self.name = name
        self.features = features
        self.kmer_sizes = kmer_sizes
        self.lengthscale = lengthscale
        self.local_weight = local_weight

    @lru_cache(maxsize=8192)
    def kmer_vector(self, sequence):
        if self.name == "subsequence":
            counts = Counter()
            for i, residue in enumerate(sequence):
                tail = sequence[i + 1:i + 6]
                for k in self.kmer_sizes:
                    for indexes in combinations(range(len(tail)), k - 1):
                        word = residue + "".join(tail[j] for j in indexes)
                        counts[word] += 0.5 ** (indexes[-1] + 2 - k) if indexes else 1.0
        else:
            counts = Counter(sequence[i:i + k] for k in self.kmer_sizes for i in range(len(sequence) - k + 1))
        norm = sum(value ** 2 for value in counts.values()) ** 0.5
        return {word: value / norm for word, value in counts.items()}

    def embeddings(self, sequences):
        vectors = []
        for sequence in sequences:
            feature = self.features.get(sequence)
            if feature is None or feature.embedding is None:
                raise ValueError(f"kernel {self.name} requires a frozen embedding for {sequence}")
            vectors.append(feature.embedding)
        return np.array(vectors, dtype=float)

    def matrix(self, left, right):
        if self.name.startswith("embedding"):
            distance = cdist(self.embeddings(left), self.embeddings(right), metric="sqeuclidean")
            result = np.exp(-distance / (2 * self.lengthscale ** 2))
        else:
            columns, indices, values, row_ends = {}, [], [], [0]
            for sequence in (*left, *right):
                vector = self.kmer_vector(sequence)
                indices.extend(columns.setdefault(word, len(columns)) for word in vector)
                values.extend(vector.values())
                row_ends.append(len(indices))
            matrix = csr_matrix((values, indices, row_ends), shape=(len(left) + len(right), len(columns)))
            result = (matrix[:len(left)] @ matrix[len(left):].T).toarray()
        if self.name.endswith("_tk"):
            # A product of categorical kernels within each scaffold, plus the global kernel.
            groups = []
            for sequences in (left, right):
                by_scaffold = {}
                for index, sequence in enumerate(sequences):
                    feature = self.features.get(sequence)
                    if feature is not None and feature.scaffold_id is not None:
                        by_scaffold.setdefault(feature.scaffold_id, []).append((index, feature.alignment))
                groups.append(by_scaffold)
            for scaffold in groups[0].keys() & groups[1].keys():
                i, xs = zip(*groups[0][scaffold])
                j, ys = zip(*groups[1][scaffold])
                x = np.array([list(sequence) for sequence in xs])
                y = np.array([list(sequence) for sequence in ys])
                change = (x[:, None, :] != y[None, :, :]).mean(axis=2)
                result[np.ix_(i, j)] += self.local_weight * np.exp(-change / self.lengthscale)
        return result

    def diagonal(self, sequences):
        result = np.ones(len(sequences))
        if self.name.endswith("_tk"):
            result += self.local_weight * np.array([
                x in self.features and self.features[x].scaffold_id is not None for x in sequences
            ])
        return result
