"""askim-atlas: a Statistical Mechanics microscope for Bluesky / ATProto networks.

Quenched & Kinetic Mean-Field Theory (MFT) over directed social graphs:
  * Row-Receiver / Column-Driver convention: ``M[i, j]`` is causal pull from ``j``
    (driver) into ``i`` (receiver).
  * ``couplings``  -- beta_c = 1 quenched calibration, bath fields, circadian-detrended J_dyn.
  * ``mft``        -- exact Gaussian MFT, Stein-lemma susceptibility resolvent, vMF annealing.
  * ``geometry``   -- weighted Helmholtz-Hodge, U(1) magnetic Laplacian, mutual-PCA baseline.
  * ``ingest``     -- ATProto labeler / ego-handle + Microcosm Constellation ingestion.
  * ``export``     -- static ``web/bundle.json`` bundle builder.
  * ``cli``        -- ``askim-atlas`` command line entrypoint.
"""

__version__ = "0.2.0"

__all__ = ["__version__"]
