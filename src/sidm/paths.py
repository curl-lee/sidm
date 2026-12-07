"""Run products are external to the installed package. No directory is created on import."""
import os
from pathlib import Path

def run_root(stage: str) -> Path:
    """Return the stage directory underneath SIDM_OUTPUT_DIR (default ./runs)."""
    return Path(os.environ.get("SIDM_OUTPUT_DIR", "runs")).resolve() / stage

def physical_config() -> Path:
    """Locate the explicitly configured or checkout-relative physical scenarios."""
    return Path(os.environ.get("SIDM_CONFIG_DIR", "configs")).resolve() / "physical.json"
