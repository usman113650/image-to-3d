"""i23d: images of an object -> production-ready 3D asset.

Layout: `stage` (the contract every stage follows), `cache` (content-keyed results), `pipeline` (runs
stages in order, reusing cached results), `worker` (runs jobs in a separate process), `cli`.
"""
__version__ = "0.1.0"
