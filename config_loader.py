"""
config_loader.py
================
Two-pass argument parsing: JSON defaults → CLI overrides.

Usage in any training / preprocessing script::

    from config_loader import load_config

    def _parse_args():
        p = argparse.ArgumentParser(...)
        p.add_argument("--config", type=Path, default=None,
                       help="Optional JSON config file.  CLI flags override any JSON value.")
        # ... all other args ...
        return load_config(p)

The JSON file (if supplied via ``--config``) must contain a flat ``dict``
whose keys match the argparse **dest** names (underscored, e.g.
``"min_seq_len"``, ``"batch_size"``).  CLI flags always override JSON values.

Example JSON (configs/exkt.json)::

    {
        "epochs": 100,
        "batch_size": 64,
        "min_seq_len": 5,
        "use_engagement": true
    }

    $ python e-xkt/train.py --config configs/exkt.json --epochs 10
    # → epochs=10 (CLI wins), all others from JSON
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_config(parser: argparse.ArgumentParser) -> argparse.Namespace:
    """
    Merge a JSON config file (if ``--config`` is supplied) into *parser*'s
    defaults, then perform the full argument parse.

    Parameters
    ----------
    parser:
        ArgumentParser that already contains ``--config`` as an optional
        ``Path`` argument.

    Returns
    -------
    argparse.Namespace
        Resolved namespace: JSON defaults < argparse defaults < CLI flags.
    """
    # Pass 1 — extract --config only, ignore everything else so we don't
    # error on unknown flags before the real parser runs.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=None)
    pre_args, _ = pre.parse_known_args()

    if pre_args.config is not None:
        config_path = pre_args.config
        if not config_path.exists():
            parser.error(f"--config file not found: {config_path}")
        with config_path.open() as fh:
            try:
                data = json.load(fh)
            except json.JSONDecodeError as exc:
                parser.error(f"--config file is not valid JSON: {exc}")
        if not isinstance(data, dict):
            parser.error(
                f"--config file must contain a JSON object (dict), "
                f"got {type(data).__name__}"
            )
        # Inject JSON values as defaults; CLI will override them in Pass 2.
        parser.set_defaults(**data)

    # Pass 2 — full parse with merged defaults.
    return parser.parse_args()
