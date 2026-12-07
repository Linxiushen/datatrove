import numpy as np

from datatrove.utils.hashing import HashConfig


# https://en.wikipedia.org/wiki/Mersenne_prime
MERSENNE_PRIME = np.uint64((1 << 61) - 1)


def minhash_parameters(seed: int, num_hashes: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    shape = (1, num_hashes)
    return (
        rng.randint(1, MERSENNE_PRIME, dtype=np.uint64, size=shape),
        rng.randint(0, MERSENNE_PRIME, dtype=np.uint64, size=shape),
    )


def minhash_bands(
    shingles: np.ndarray,
    parameters: tuple[np.ndarray, np.ndarray],
    num_buckets: int,
    hash_config: HashConfig,
) -> list[list[int]]:
    """Return bands for a nonempty uint64 array of shape (N, 1)."""
    a, b = parameters
    phv = (shingles * a + b) % MERSENNE_PRIME
    if hash_config.precision == 32:
        phv = np.bitwise_and(phv, hash_config.max)
    minima = np.min(phv, axis=0).astype(hash_config.np_dtype)
    return [band.tolist() for band in np.split(minima, num_buckets)]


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
            self._parameters = minhash_parameters(self.seed, self.num_hashes)
        return self._parameters

    def get_signature(self, shingles: np.ndarray) -> list[list[int]]:
        return minhash_bands(shingles, self.parameters, self.num_buckets, self.hash_config)
