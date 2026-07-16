"""\
scan_service.py
Parses raw Trivy JSON output into a structured vulnerability summary
that is compact enough to include in an LLM prompt.

S5-T2 Enhancement: Rich Metadata Extraction
- Extracts "fixable_packages" with version info for actionable remediation
- Extracts "config_issues" with resolution steps for Dockerfile misconfigurations
- Provides Rich logging for auditing
"""

import logging
from typing import Any
from rich.logging import RichHandler

# Configure logging with Rich formatter
logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = RichHandler(rich_tracebacks=True, show_time=True, show_level=True)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

# Severity ordering for sorting
SEVERITY_ORDER = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3, "UNKNOWN": 4}


class ScanService:
    """Converts a raw Trivy JSON report into a clean summary dict."""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse_config_report(self, raw_config_report: dict) -> dict:
        """
        Parse a Trivy config (Dockerfile) scan report.
        
        S5-T2 Enhancement: Extracts rich metadata for LLM
        Returns a dict with misconfigurations structured for the LLM:
        {
            "target": str,
            "total_misconfigs": int,
            "by_severity": { "CRITICAL": n, "HIGH": n, … },
            "misconfigs": [ { id, severity, title, message, resolution }, … ],
            "config_issues": [ { id, title, message, resolution, severity }, … ],  # NEW: Top 10-15 issues
        }
        """
        if not raw_config_report:
            return self._empty_config_summary()
        
        summary: dict[str, Any] = {
            "target": raw_config_report.get("ArtifactName", "unknown"),
            "total_misconfigs": 0,
            "by_severity": {s: 0 for s in SEVERITY_ORDER},
            "misconfigs": [],
            "config_issues": [],  # NEW: Rich metadata for LLM
        }
        
        all_misconfigs: list[dict] = []
        
        for result in raw_config_report.get("Results", []):
            for misconfig in result.get("Misconfigurations") or []:
                severity = misconfig.get("Severity", "UNKNOWN").upper()
                summary["by_severity"][severity] = (
                    summary["by_severity"].get(severity, 0) + 1
                )
                summary["total_misconfigs"] += 1
                
                all_misconfigs.append({
                    "id": misconfig.get("ID", ""),
                    "severity": severity,
                    "title": misconfig.get("Title", ""),
                    "message": misconfig.get("Message", ""),
                    "resolution": misconfig.get("Resolution", ""),
                    "status": misconfig.get("Status", ""),
                })
        
        # Sort by severity (CRITICAL > HIGH > MEDIUM > LOW > UNKNOWN)
        all_misconfigs.sort(
            key=lambda m: SEVERITY_ORDER.get(m["severity"], 99)
        )
        
        # Keep top 20 misconfigurations for the LLM prompt
        summary["misconfigs"] = all_misconfigs[:20]
        
        # NEW: Extract top 10-15 config issues with full resolution details for LLM
        # These are the same as misconfigs but limited to 15 for context windows
        config_issues_for_llm = []
        for misconfig in all_misconfigs[:15]:
            config_issues_for_llm.append({
                "id": misconfig["id"],
                "severity": misconfig["severity"],
                "title": misconfig["title"],
                "message": misconfig["message"],
                "resolution": misconfig["resolution"],
            })
        summary["config_issues"] = config_issues_for_llm
        
        # Clean severity counts – remove zero entries
        summary["by_severity"] = {
            k: v for k, v in summary["by_severity"].items() if v > 0
        }
        
        logger.info(
            "[CONFIG] Parsed config report: target=%s total=%d critical=%d high=%d | config_issues=%d",
            summary["target"],
            summary["total_misconfigs"],
            summary["by_severity"].get("CRITICAL", 0),
            summary["by_severity"].get("HIGH", 0),
            len(summary["config_issues"]),
        )
        
        return summary

    def parse_report(self, raw_report: dict) -> dict:
        """
        Transform a full Trivy JSON report into a compact summary.
        
        S5-T2 Enhancement: Extracts actionable "fixable_packages" metadata
        Returns a dict with the following shape:
        {
            "image":            str,
            "total":            int,
            "by_severity":      { "CRITICAL": n, "HIGH": n, … },
            "top_vulns":        [ { id, severity, pkg, version, fix_version, title }, … ],
            "fixable_packages": [ { pkg, version, fix_version, id, severity }, … ],  # NEW: Top 10-15 packages with fixes
            "os_info":          { "family": str, "name": str } | None,
            "has_fixes":        bool,
        }
        """
        if not raw_report:
            return self._empty_summary()

        summary: dict[str, Any] = {
            "image": raw_report.get("ArtifactName", "unknown"),
            "total": 0,
            "by_severity": {s: 0 for s in SEVERITY_ORDER},
            "top_vulns": [],
            "fixable_packages": [],  # NEW: Rich metadata for LLM
            "os_info": None,
            "has_fixes": False,
        }

        # OS / distro metadata
        metadata = raw_report.get("Metadata", {})
        os_data   = metadata.get("OS") or {}
        if os_data:
            summary["os_info"] = {
                "family": os_data.get("Family", ""),
                "name":   os_data.get("Name", ""),
            }

        all_vulns: list[dict] = []
        fixable_vulns: list[dict] = []  # NEW: Track only fixable vulnerabilities

        for result in raw_report.get("Results", []):
            for vuln in result.get("Vulnerabilities") or []:
                severity = vuln.get("Severity", "UNKNOWN").upper()
                summary["by_severity"][severity] = (
                    summary["by_severity"].get(severity, 0) + 1
                )
                summary["total"] += 1

                fix_version = vuln.get("FixedVersion", "")
                if fix_version:
                    summary["has_fixes"] = True

                all_vulns.append(
                    {
                        "id":           vuln.get("VulnerabilityID", ""),
                        "severity":     severity,
                        "pkg":          vuln.get("PkgName", ""),
                        "version":      vuln.get("InstalledVersion", ""),
                        "fix_version":  fix_version,
                        "title":        vuln.get("Title", vuln.get("Description", ""))[:120],
                        "cvss_score":   _extract_cvss(vuln),
                    }
                )
                
                # NEW: Track fixable vulnerabilities separately for actionable metadata
                if fix_version:
                    fixable_vulns.append(
                        {
                            "pkg":          vuln.get("PkgName", ""),
                            "version":      vuln.get("InstalledVersion", ""),
                            "fix_version":  fix_version,
                            "id":           vuln.get("VulnerabilityID", ""),
                            "severity":     severity,
                            "cvss_score":   _extract_cvss(vuln),
                        }
                    )

        # Sort: severity first, then CVSS score descending
        all_vulns.sort(
            key=lambda v: (
                SEVERITY_ORDER.get(v["severity"], 99),
                -(v["cvss_score"] or 0),
            )
        )
        
        # NEW: Sort fixable packages by severity and CVSS score
        fixable_vulns.sort(
            key=lambda v: (
                SEVERITY_ORDER.get(v["severity"], 99),
                -(v["cvss_score"] or 0),
            )
        )

        # Keep top 30 for the LLM prompt (avoid token explosion)
        summary["top_vulns"] = all_vulns[:30]
        
        # NEW: Keep top 10-15 fixable packages for LLM's actionable remediation
        # These are the most critical packages that have available fixes
        fixable_packages_for_llm = []
        seen_packages = set()  # Avoid duplicates
        for vuln in fixable_vulns[:20]:  # Scan top 20 fixable to get 10-15 unique packages
            pkg_key = (vuln["pkg"], vuln["version"])
            if pkg_key not in seen_packages:
                fixable_packages_for_llm.append({
                    "pkg": vuln["pkg"],
                    "version": vuln["version"],
                    "fix_version": vuln["fix_version"],
                    "id": vuln["id"],
                    "severity": vuln["severity"],
                })
                seen_packages.add(pkg_key)
                if len(fixable_packages_for_llm) >= 15:
                    break
        summary["fixable_packages"] = fixable_packages_for_llm

        # Clean severity counts – remove zero entries for clarity
        summary["by_severity"] = {
            k: v for k, v in summary["by_severity"].items() if v > 0
        }

        logger.info(
            "Parsed Trivy report: image=%s total=%d critical=%d high=%d | fixable_packages=%d",
            summary["image"],
            summary["total"],
            summary["by_severity"].get("CRITICAL", 0),
            summary["by_severity"].get("HIGH", 0),
            len(summary["fixable_packages"]),
        )

        return summary




    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    @staticmethod
    def _empty_config_summary() -> dict:
        return {
            "target":           "unknown",
            "total_misconfigs": 0,
            "by_severity":      {},
            "misconfigs":       [],
            "config_issues":    [],  # NEW: Rich metadata for LLM
        }

    @staticmethod
    def _empty_summary() -> dict:
        return {
            "image":            "unknown",
            "total":            0,
            "by_severity":      {},
            "top_vulns":        [],
            "fixable_packages": [],  # NEW: Rich metadata for LLM
            "os_info":          None,
            "has_fixes":        False,
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_cvss(vuln: dict) -> float | None:
    """
    Try to pull a CVSS v3 score out of the nested CVSS dict that
    Trivy embeds inside each vulnerability entry.
    """
    cvss = vuln.get("CVSS") or {}
    for source_data in cvss.values():
        v3 = source_data.get("V3Score")
        if v3 is not None:
            try:
                return float(v3)
            except (TypeError, ValueError):
                pass
    return None
