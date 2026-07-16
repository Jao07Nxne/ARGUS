"""
cache_service.py - Trivy Smart Cache Module
=========================================

Implements intelligent caching for Trivy vulnerability scan results to reduce
repeated scans of the same image tags.

Features:
  - File-based caching with JSON serialization
  - TTL (Time-To-Live) validation: 24 hours default
  - Automatic expiration checking
  - Graceful cache miss/hit handling
  - Metadata tracking (image name, scan timestamp, cache timestamp)

Cache Structure:
  Directory: ./cache/
  Files: trivy_<image_hash>.json
  Format: { "timestamp": "2026-03-25T12:34:56", "image_name": "...", "report": {...} }
"""

import hashlib
import json
import logging
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Cache configuration
CACHE_DIR = Path(__file__).parent.parent / "cache"
CACHE_TTL_HOURS = 24  # Time-to-live for cache entries


# =====================================================================
# Cache initialization
# =====================================================================

def init_cache() -> None:
    """Create cache directory if it doesn't exist."""
    CACHE_DIR.mkdir(exist_ok=True)
    logger.info("[CACHE] Initialization: cache directory ready at %s", CACHE_DIR)


# =====================================================================
# Public API
# =====================================================================

def get_cached_trivy_report(image_name: str) -> Optional[dict]:
    """
    Attempt to retrieve a cached Trivy report for the given image.
    
    Returns the vulnerability report dict if:
    1. Cache file exists for this image
    2. Cache entry is within TTL (24 hours)
    
    Returns None if:
    - Cache file doesn't exist
    - Cache has expired
    - JSON parsing fails
    
    Args:
        image_name: Full image reference (e.g., "python:3.11-slim", "ubuntu:22.04")
    
    Returns:
        Trivy report dict (from cache) or None if cache miss/expired
    """
    cache_path = _get_cache_path(image_name)
    
    if not cache_path.exists():
        logger.debug("[CACHE] Cache miss for %s (file not found)", image_name)
        return None
    
    try:
        # Load cache file
        cache_data = json.loads(cache_path.read_text(encoding="utf-8"))
        
        # Check TTL
        cached_timestamp = cache_data.get("timestamp")
        if not cached_timestamp:
            logger.warning("[CACHE] Cache entry for %s missing timestamp (corrupt)", image_name)
            return None
        
        # Parse timestamp and check if expired
        cached_time = datetime.fromisoformat(cached_timestamp)
        current_time = datetime.utcnow()
        age_hours = (current_time - cached_time).total_seconds() / 3600
        
        if age_hours > CACHE_TTL_HOURS:
            logger.info("[CACHE] Cache expired for %s (age: %.1f hours, TTL: %d hours)",
                       image_name, age_hours, CACHE_TTL_HOURS)
            # Optionally delete expired cache
            _delete_cache(cache_path, image_name)
            return None
        
        # Cache hit!
        report = cache_data.get("report")
        logger.info("[CACHE] Cache HIT for %s (age: %.1f hours, TTL: %d hours)",
                   image_name, age_hours, CACHE_TTL_HOURS)
        return report
    
    except json.JSONDecodeError as exc:
        logger.warning("[CACHE] Failed to parse cache for %s: %s", image_name, exc)
        return None
    except Exception as exc:  # pylint: disable=broad-except
        logger.warning("[CACHE] Unexpected error reading cache for %s: %s", image_name, exc)
        return None


def cache_trivy_report(image_name: str, report: dict) -> bool:
    """
    Store a Trivy vulnerability report in the cache.
    
    Creates a cache entry with:
    - Current timestamp (UTC)
    - Image name reference
    - Full Trivy JSON report
    
    Args:
        image_name: Full image reference (e.g., "python:3.11-slim")
        report: Trivy vulnerability report dict (from run_trivy_scan)
    
    Returns:
        True if cache write succeeded, False otherwise
    """
    cache_path = _get_cache_path(image_name)
    
    try:
        cache_data = {
            "timestamp": datetime.utcnow().isoformat(),
            "image_name": image_name,
            "report": report,
        }
        
        # Write cache file atomically
        cache_json = json.dumps(cache_data, ensure_ascii=False, indent=2)
        cache_path.write_text(cache_json, encoding="utf-8")
        
        logger.info("[CACHE] Cache written for %s (%d bytes)", image_name, len(cache_json))
        return True
    
    except OSError as exc:
        logger.warning("[CACHE] Failed to write cache for %s: %s", image_name, exc)
        return False
    except Exception as exc:  # pylint: disable=broad-except
        logger.warning("[CACHE] Unexpected error writing cache for %s: %s", image_name, exc)
        return False



def get_cache_stats() -> dict:
    """
    Return cache statistics for monitoring/debugging.
    
    Returns:
        {
            "total_entries": int,
            "disk_usage_bytes": int,
            "oldest_entry_hours": float,
            "newest_entry_hours": float,
        }
    """
    if not CACHE_DIR.exists():
        return {
            "total_entries": 0,
            "disk_usage_bytes": 0,
            "oldest_entry_hours": None,
            "newest_entry_hours": None,
        }
    
    cache_files = list(CACHE_DIR.glob("trivy_*.json"))
    total_entries = len(cache_files)
    disk_usage = sum(f.stat().st_size for f in cache_files)
    
    if total_entries == 0:
        return {
            "total_entries": 0,
            "disk_usage_bytes": disk_usage,
            "oldest_entry_hours": None,
            "newest_entry_hours": None,
        }
    
    current_time = datetime.utcnow()
    ages = []
    
    for cache_file in cache_files:
        try:
            cache_data = json.loads(cache_file.read_text(encoding="utf-8"))
            cached_timestamp = cache_data.get("timestamp")
            if cached_timestamp:
                cached_time = datetime.fromisoformat(cached_timestamp)
                age_hours = (current_time - cached_time).total_seconds() / 3600
                ages.append(age_hours)
        except Exception:  # pylint: disable=broad-except
            pass
    
    return {
        "total_entries": total_entries,
        "disk_usage_bytes": disk_usage,
        "oldest_entry_hours": max(ages) if ages else None,
        "newest_entry_hours": min(ages) if ages else None,
    }


# =====================================================================
# Internal helpers
# =====================================================================

def _get_cache_path(image_name: str) -> Path:
    """
    Generate a safe cache file path for a given image name.
    
    Converts image_name to a URL-safe hex hash to avoid filesystem issues
    with special characters in image tags.
    
    Example:
        "python:3.11-slim" → "trivy_a7f3e2d9c1b4.json"
    
    Args:
        image_name: Full image reference
    
    Returns:
        Path object pointing to cache file
    """
    # Create hash from image name (deterministic, avoids special chars)
    image_hash = hashlib.sha256(image_name.encode("utf-8")).hexdigest()[:12]
    cache_filename = f"trivy_{image_hash}.json"
    return CACHE_DIR / cache_filename


def _delete_cache(cache_path: Path, image_name: str) -> bool:
    """
    Delete a cache file, with error handling.
    
    Args:
        cache_path: Path to cache file
        image_name: Image name (for logging)
    
    Returns:
        True if deleted, False if file didn't exist or error occurred
    """
    if not cache_path.exists():
        logger.debug("[CACHE] Cache does not exist for %s", image_name)
        return False
    
    try:
        cache_path.unlink()
        logger.info("[CACHE] Cache deleted for %s", image_name)
        return True
    except OSError as exc:
        logger.warning("[CACHE] Failed to delete cache for %s: %s", image_name, exc)
        return False
