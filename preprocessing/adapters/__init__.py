"""
Dataset adapters for the XKT preprocessing pipeline.

Each adapter module must expose an `iter_interactions(path)` function that
accepts the path to the raw dataset file and yields `RawInteraction` objects.
"""
