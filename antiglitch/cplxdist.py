import jax.numpy as jnp
from jax import lax, random
from numpyro.distributions import Distribution, constraints
from numpyro.distributions.util import is_prng_key, promote_shapes, validate_sample


class CplxNormal(Distribution):
    """Circular complex Gaussian with standard deviation scale per quadrature."""

    arg_constraints = {"loc": constraints.complex, "scale": constraints.positive}
    support = constraints.complex
    reparametrized_params = ["loc", "scale"]

    def __init__(self, loc=0.0, scale=1.0, *, validate_args=None):
        self.loc, self.scale = promote_shapes(loc, scale)
        batch_shape = lax.broadcast_shapes(jnp.shape(loc), jnp.shape(scale))
        super(CplxNormal, self).__init__(batch_shape=batch_shape, validate_args=validate_args)

    def sample(self, key, sample_shape=()):
        assert is_prng_key(key)
        key_r, key_i = random.split(key)
        shape = sample_shape + self.batch_shape + self.event_shape
        return self.loc + self.scale * (random.normal(key_r, shape) + 1j * random.normal(key_i, shape))

    @validate_sample
    def log_prob(self, value):
        normalize_term = 2 * jnp.log(jnp.sqrt(2 * jnp.pi) * self.scale)
        value_scaled = (value - self.loc) / self.scale
        return -0.5 * jnp.real(value_scaled.conjugate() * value_scaled) - normalize_term

    @property
    def mean(self):
        return jnp.broadcast_to(self.loc, self.batch_shape)

    @property
    def variance(self):
        return jnp.broadcast_to(2 * self.scale**2, self.batch_shape)
