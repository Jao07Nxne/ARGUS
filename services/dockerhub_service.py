import json
import re
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from typing import List, Optional, Dict
import logging

logger = logging.getLogger(__name__)

class DockerHubService:
    BASE_URL = "https://hub.docker.com/v2"
    DEFAULT_PAGE_SIZE = 100
    DEFAULT_TIMEOUT = 15

    def __init__(self):
        self.metadata = self._load_metadata()
        self.scoring_weights = self.metadata.get("scoring_weights", {
            "is_version": 100,
            "is_stable_os": 50,
            "is_minimal": 30,
            "is_bad_keyword": -100
        })

    def _extract_version_numbers(self, tag: str) -> Optional[tuple]:
        """Extract semantic version numbers (major, minor, patch) from a tag."""
        clean_tag = tag.lstrip('v')
        version_match = re.match(r'^(\d+)\.(\d+)(?:\.(\d+))?(?:[-_]|$)', clean_tag)
        if version_match:
            major = (version_match.group(1))
            minor = (version_match.group(2))
            patch = (version_match.group(3)) if version_match.group(3) else "0"
            return (major, minor, patch)
        single_match = re.match(r'^(\d+)(?:[-_]|$)', clean_tag)
        if single_match:
            return ((single_match.group(1)), "0", "0")
        return None

    def _is_version_tag(self, tag: str) -> bool:
        return self._extract_version_numbers(tag) is not None

    def _load_metadata(self) -> Dict:
        paths = ["config/metadata.json"]
        for path in paths:
            try:
                with open(path, "r") as f:
                    data = json.load(f)
                    if data: return data
            except Exception: continue
        return {}

    def fetch_tags(self, repository: str, search_term: Optional[str] = None) -> List[str]:
        """Fetch tags for a repository, optionally filtering by search_term via API."""
        if "/" not in repository:
            repository = f"library/{repository}"
        tags = []
        url = f"{self.BASE_URL}/repositories/{repository}/tags/?page_size={self.DEFAULT_PAGE_SIZE}"
        if search_term:
            url += f"&name={search_term}"
        try:
            session = requests.Session()
            retry_strategy = Retry(total=2, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
            session.mount("https://", HTTPAdapter(max_retries=retry_strategy))
            max_pages = 20
            for _ in range(max_pages):
                if not url: break
                response = session.get(url, timeout=self.DEFAULT_TIMEOUT)
                response.raise_for_status()
                data = response.json()
                results = data.get("results", [])
                if not results: break
                tags.extend([t["name"] for t in results])
                url = data.get("next")
            logger.info(f"[DOCKERHUB] Fetched {len(tags)} tags for {repository} (search: {search_term})")
        except Exception as e:
            logger.error(f"Error fetching tags for {repository}: {e}")
        return tags if tags else ["latest"]

    def score_tag(self, tag: str, language: str) -> int:
        score = 0
        # Fallback scoring: If the repository has no recognized language or is unknown, assign a base score of 50.
        if not language or language == "unknown":
            if self._is_version_tag(tag): score += 100
            # Acknowledge and filter OS distribution tags
            if any(bad in tag.lower() for bad in ["alpha", "beta", "rc", "unstable", "experimental","tip","latest"]):
                score -= 100
            return score

        lang_meta = self.metadata.get("languages", {}).get(language, {})
        if not lang_meta: return 0
        if self._is_version_tag(tag): score += 100
        else: score -= 20
        for bad in lang_meta.get("bad_keywords", []):
            if bad in tag: score -= 100
        for stable in lang_meta.get("stable_keywords", []):
            if stable in tag: 
                score += 50
                break
        for minimal in lang_meta.get("minimal_keywords", []):
            if minimal in tag:
                score += 30
                break
        return score

    def _filter_tags_by_version_prefix(self, tags: List[str], version_prefix: str) -> List[str]:
        if not version_prefix: return tags
        filtered = []
        for tag in tags:
            if tag == version_prefix or tag.startswith(version_prefix + '-') or tag.startswith(version_prefix + '.'):
                filtered.append(tag)
                continue
            v = self._extract_version_numbers(tag)
            if v:
                if f"{v[0]}.{v[1]}" == version_prefix or str(v[0]) == version_prefix:
                    filtered.append(tag)
        return filtered

    def get_compatible_tags(self, repository: str, language: str, version_prefix: str) -> List[str]:
        """COMPATIBILITY mode: Strictly find -slim or -alpine variants of the SAME version."""
        tags = self.fetch_tags(repository, search_term=version_prefix)
        if not tags or tags == ["latest"]:
            tags = self.fetch_tags(repository)
        
        # Filter to ensure we only have tags that match the version prefix exactly
        compatible = self._filter_tags_by_version_prefix(tags, version_prefix)
        if not compatible: return []

        is_app = repository in ("python", "node", "nodejs", "golang", "ruby", "php", "java")
        
        # For COMPATIBILITY mode, we ONLY want slim or alpine variants.
        # We explicitly exclude the "fat" or default image if a slim/alpine exists.
        # Retrieve language configuration from metadata.json loaded in the system.
        lang_meta = self.metadata.get("languages", {}).get(language, {})
        
        # Combine keywords for secure and minimal images (e.g., -slim, -alpine, -minimal, -ubi).
        # These are fetched from minimal_keywords and stable_keywords fields.
        prefs = lang_meta.get("minimal_keywords", []) + lang_meta.get("stable_keywords", [])
        
        # Fallback to standard variants if language is not defined in metadata to prevent errors.
        if not prefs:
            prefs = ["-slim", "-alpine"]
        
        def sort_key(tag):
            # Sort matching tags based on their priority in the preference list (lower index means higher priority).
            for i, p in enumerate(prefs):
                if p in tag.lower(): # Use case-insensitive matching
                    return i
            if tag == version_prefix:
                return len(prefs) + 10
            return len(prefs) + 20

        # Filter for tags matching the dynamic secure preference guidelines
        variants_only = [t for t in compatible if any(p in t.lower() for p in prefs)]

        if variants_only:
            variants_only.sort(key=sort_key)
            logger.info(f"[COMPATIBILITY] Found {len(variants_only)} secure variants for {repository}:{version_prefix}")
            return variants_only
        
        # Fallback: if no slim/alpine exists for this specific version, 
        # we return the original compatible tags but logged as sub-optimal.
        compatible.sort(key=sort_key)
        return compatible

    def _apply_strict_unstable_filter(self, tag: str) -> bool:
        """Strictly filter out tags containing unstable OS names from os_families metadata."""
        os_families = self.metadata.get("os_families", {})
        
        # Collect all unstable names from all OS families
        unstable_names = set()
        for os_family, os_data in os_families.items():
            unstable_names.update(os_data.get("unstable", []))
        
        # Check if tag contains any unstable OS names
        for unstable in unstable_names:
            if unstable in tag:
                return False  # Reject this tag
        
        return True  # Tag is stable

    def _calculate_variant_density(self, tag: str, language: str, all_tags: List[str]) -> float:
        """Calculate variant density score: penalize if version lacks multiple variants."""
        lang_meta = self.metadata.get("languages", {}).get(language, {})
        os_map = lang_meta.get("os_map", {})
        
        # Extract major.minor version from tag (e.g., "1.25" from "1.25.3-alpine")
        version_match = re.match(r'^(\d+\.\d+)', tag)
        if not version_match:
            return 1.0  # No version found, neutral density
        
        version_base = version_match.group(1)
        
        # Collect all expected variant keywords from os_map
        expected_variants = set()
        for os_family, variants in os_map.items():
            expected_variants.update(variants)
        
        # For this specific version, count how many tags have different variants
        version_tags = [t for t in all_tags if t.startswith(version_base)]
        
        # Find which expected variants appear in tags for this version
        found_variants = set()
        for ver_tag in version_tags:
            for variant in expected_variants:
                if variant in ver_tag:
                    found_variants.add(variant)
        
        # Calculate density score
        # A version is considered "hallucinated" if it has very few variants
        if len(found_variants) == 0:
            # No known variants found - likely experimental/hallucinated
            return 0.4
        elif len(found_variants) == 1:
            # Only one variant - suspicious, penalize moderately
            return 0.7
        else:
            # Multiple variants exist - this is a real, well-distributed version
            return 1.0

    def get_best_tag(self, repository: str, language: str, version_prefix: Optional[str] = None, prefer_flavor: Optional[str] = None) -> str:
        """Alias for get_strict_secure_tag or version-specific tag for backward compatibility."""
        if version_prefix:
            # If a version prefix is provided, try to find the best tag within that version
            compatible = self.get_compatible_tags(repository, language, version_prefix)
            if compatible:
                return compatible[0]
        return self.get_strict_secure_tag(repository, language)

    def get_strict_secure_tag(self, repository: str, language: str) -> str:
        """STRICT mode: Density Check + Unstable Filter to prevent hallucinated/experimental versions."""
        tags = self.fetch_tags(repository)
        if not tags or tags == ["latest"]:
            return "latest"
        
        # Apply strict unstable filter first
        filtered_tags = [tag for tag in tags if self._apply_strict_unstable_filter(tag)]
        
        if not filtered_tags:
            logger.warning(f"[STRICT] No stable tags found after unstable filter for {repository}. Falling back to 'latest'.")
            return "latest"
        
        # Score remaining tags with variant density check
        scored = []
        for tag in filtered_tags:
            score = self.score_tag(tag, language)
            
            # Apply variant density penalty
            density_multiplier = self._calculate_variant_density(tag, language, filtered_tags)
            score = int(score * density_multiplier)
            
            # Bonus for known stable variants
            if "-slim" in tag or "-alpine" in tag or "-bookworm" in tag or "-bullseye" in tag:
                score += 50
            
            if tag == "latest" or "unstable" in tag or "sid" in tag:
                score -= 1000

            scored.append((tag, score))
        
        # Sort by score descending
        scored.sort(key=lambda x: x[1], reverse=True)
        
        if scored:
            selected_tag = scored[0][0]
            logger.info(f"[STRICT] Selected tag '{selected_tag}' for {repository} with score {scored[0][1]}")
            return selected_tag
        
        logger.warning(f"[STRICT] No valid tags found for {repository}. Falling back to 'latest'.")
        return "latest"
