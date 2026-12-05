"""Covariances on variable-length sequences and optional aligned scaffolds."""

from collections import Counter
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist

KERNELS = ("kmer", "embedding_rbf", "kmer_tk", "embedding_tk")


class SequenceKernel:
    def __init__(self, name, features, *, kmer_sizes=(2, 3), lengthscale=1.0, local_weight=0.5):
        self.name = name
        self.features = features
        self.kmer_sizes = kmer_sizes
        self.lengthscale = lengthscale
        self.local_weight = local_weight

    @lru_cache(maxsize=8192)
    def kmer_vector(self, sequence):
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
            for i, x in enumerate(left):
                fx = self.features.get(x)
                if fx is None or fx.scaffold_id is None:
                    continue
                for j, y in enumerate(right):
                    fy = self.features.get(y)
                    if fy is not None and fx.scaffold_id == fy.scaffold_id:
                        change = sum(a != b for a, b in zip(fx.alignment, fy.alignment)) / len(fx.alignment)
                        result[i, j] += self.local_weight * np.exp(-change / self.lengthscale)
        return result

    def diagonal(self, sequences):
        result = np.ones(len(sequences))
        if self.name.endswith("_tk"):
            result += self.local_weight * np.array([
                x in self.features and self.features[x].scaffold_id is not None for x in sequences
            ])
        return result
