import sys
from pathlib import Path
import pickle

import numpy as np

import jax
import numpyro
from numpyro import infer
import arviz as az

numpyro.set_host_device_count(4)

from antiglitch import freqs, to_fd, extract_glitch, glitch_model2


def main(datadir, ifo, key):
    files = sorted(Path(datadir).glob(f"{ifo}-{key}-*.npz"))
    if not files:
        raise FileNotFoundError(f"No snippets for {ifo}-{key} in {datadir}")
    sampler = infer.MCMC(
        infer.NUTS(glitch_model2, init_strategy=infer.init_to_median, dense_mass=True),
        num_warmup=2000,
        num_samples=1000,
        num_chains=4,
        progress_bar=False,
        jit_model_args=True,
    )
    results = {}
    for path in files:
        number = int(path.stem.rsplit("-", 1)[-1])
        with np.load(path, allow_pickle=False) as npz:
            invasd, whts, _ = extract_glitch(npz)
        sampler.run(jax.random.PRNGKey(number), freqs[1:-1], invasd[1:-1], data=to_fd(whts)[1:-1])
        trace = az.from_numpyro(sampler)
        results[ifo, key, number] = az.summary(trace, kind="all", round_to=8)

    with open(f"Aug2023v2-{ifo}-{key}-physical-results.pkl", "wb") as handle:
        pickle.dump(results, handle, protocol=pickle.HIGHEST_PROTOCOL)


if __name__ == "__main__":
    main(*sys.argv[1:])
