"""OpenNeuro fMRI cataloguing and training orchestration for stroke brain models."""

from .openneuro.catalog import catalog_datasets, write_catalog
from .openneuro.client import OpenNeuroClient

__all__ = ["OpenNeuroClient", "catalog_datasets", "write_catalog"]
__version__ = "0.1.0"
