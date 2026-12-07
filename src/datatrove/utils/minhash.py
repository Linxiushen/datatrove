import numpy as np

from datatrove.utils.hashing import HashConfig


# https://en.wikipedia.org/wiki/Mersenne_prime
MERSENNE_PRIME = np.uint64((1 << 61) - 1)


class MinhashSignature:
    """Compute DataTrove MinHash bands from prehashed shingles."""

    def __init__(self, num_buckets: int, hashes_per_bucket: int, seed: int, hash_config: HashConfig) -> None:
        self.num_buckets = num_buckets
        self.num_hashes = num_buckets * hashes_per_bucket
        self.seed = seed
        self.hash_config = hash_config
        self._parameters = None

    @property
    def parameters(self) -> tuple[np.ndarray, np.ndarray]:
        if self._parameters is None:
            rng = np.random.RandomState(self.seed)
            shape = (1, self.num_hashes)
            self._parameters = (
                rng.randint(1, MERSENNE_PRIME, dtype=np.uint64, size=shape),
                rng.randint(0, MERSENNE_PRIME, dtype=np.uint64, size=shape),
            )
        return self._parameters

    def get_signature(
        self, shingles: np.ndarray, parameters: tuple[np.ndarray, np.ndarray] | None = None
    ) -> list[list[int]]:
        """Return bands for a nonempty uint64 array of shape (N, 1)."""
        a, b = self.parameters if parameters is None else parameters
        phv = (shingles * a + b) % MERSENNE_PRIME
        if self.hash_config.precision == 32:
            phv = np.bitwise_and(phv, self.hash_config.max)
        minima = np.min(phv, axis=0).astype(self.hash_config.np_dtype)
        return [band.tolist() for band in np.split(minima, self.num_buckets)]
