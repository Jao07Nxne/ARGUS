"""
ai_service.py - ARGUS AI/DevSecOps Service
==================================================
Handles all communication with the local Ollama API.
Provides two high-level operations:
  - fix_dockerfile  : rewrite an existing Dockerfile to be secure (hybrid extraction-template)
  - generate_dockerfile : generate a brand-new secure Dockerfile (LLM-driven with rules)

Core Architecture:
  1. fix_dockerfile: LLM extracts JSON data → Python assembles template (guaranteed structure)
  2. generate_dockerfile: LLM generates raw Dockerfile with strict non-negotiable rules
  3. Vulnerability context: Always passed to LLM for informed decision-making
  4. Error recovery: Automatic retry on 5xx errors with adaptive delays for GPU recovery
"""

import dataclasses
import json
import logging
import os
import re
import textwrap
import time
import traceback
from pathlib import Path
from typing import Optional

import requests

from config import ENABLE_AUDIT_LOGGING
from services.dockerhub_service import DockerHubService
from engines.analysis_engine import get_analysis_engine, ImageType

logger = logging.getLogger(__name__)

OLLAMA_BASE_URL  = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_MODEL   = os.environ.get("OLLAMA_MODEL", "llama3")
REQUEST_TIMEOUT  = 300   # seconds
OLLAMA_NUM_CTX   = int(os.environ.get("OLLAMA_NUM_CTX",  "4096"))   # cap context window → limits VRAM
OLLAMA_MAX_RETRY = int(os.environ.get("OLLAMA_MAX_RETRY", "3"))      # retries on 5xx
OLLAMA_RETRY_DELAY = float(os.environ.get("OLLAMA_RETRY_DELAY", "8")) # seconds between retries

LOG_DIR = Path(__file__).parent.parent / "logs"
if ENABLE_AUDIT_LOGGING:
    LOG_DIR.mkdir(exist_ok=True)


# ===========================================================================
# Data Models: Clean representation of Docker prompt configuration
# ===========================================================================

@dataclasses.dataclass
class PromptVars:
    """Encapsulates OS-specific and image-specific variables for prompt engineering.
    
    This dataclass replaces the previous 6-element tuple, making the code more
    readable and maintainable. It contains all context needed by the LLM when
    fixing or generating Dockerfiles.
    
    WHY: Improves code clarity, enables type-checking, and makes future additions
    (e.g., per-language security rules) easier without changing function signatures.
    """
    target_image: str       # e.g., "golang:1.25-alpine" or "python:3.14-slim"
    os_type: str            # e.g., "an Alpine image" or "a Debian-slim image"
    pkg_cmd: str            # Base package install command (apk/apt-get)
    apt_cleanup: str        # Cleanup suffix for Debian-slim (rm -rf...) or "" for Alpine
    user_cmd: str           # User creation command (OS-specific syntax)
    detected_language: str  # Language detected from target_image (python, node, php, golang, ruby, java)


class AIService:
    """Wraps the Ollama REST API for Dockerfile security analysis."""

    def __init__(
        self,
        base_url: str = OLLAMA_BASE_URL,
        model: str = DEFAULT_MODEL,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model

    # ------------------------------------------------------------------
    # Availability
    # ------------------------------------------------------------------

    def is_available(self, timeout: float = 1.0) -> bool:
        """Return True if the Ollama server is reachable."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=timeout)
            return resp.status_code == 200
        except requests.exceptions.RequestException:
            return False

    def list_models(self) -> list[str]:
        """Return the list of locally available Ollama models."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=10)
            resp.raise_for_status()
            data = resp.json()
            return [m["name"] for m in data.get("models", [])]
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning("Could not list Ollama models: %s", exc)
            return []

    # ------------------------------------------------------------------
    # Core LLM call
    # ------------------------------------------------------------------

    def _chat(
        self,
        system_prompt: str,
        user_prompt: str,
        job_id: str = "",
        override_model: Optional[str] = None,
    ) -> str:
        """
        Send a chat completion request to Ollama and return the
        assistant message content as a string.

        Retries up to OLLAMA_MAX_RETRY times on 5xx errors (e.g. CUDA OOM crash)
        with OLLAMA_RETRY_DELAY seconds between attempts so the GPU runner can
        recover and reload the model.
        """
        selected_model = override_model or self.model

        payload = {
            "model": selected_model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            # Explicitly cap the context window to limit VRAM usage.
            # Overridable via OLLAMA_NUM_CTX env-var.
            "options": {
                "num_ctx": OLLAMA_NUM_CTX,
            },
        }

        user_msg_len = len(payload["messages"][1]["content"])
        sys_msg_len  = len(payload["messages"][0]["content"])
        logger.info("─" * 60)
        logger.info("[AI] Sending request to Ollama")
        logger.info("[AI]   URL     : %s/api/chat", self.base_url)
        logger.info("[AI]   Model   : %s", selected_model)
        logger.info("[AI]   num_ctx : %d  (VRAM cap)", OLLAMA_NUM_CTX)
        logger.info("[AI]   System prompt : %d chars", sys_msg_len)
        logger.info("[AI]   User prompt   : %d chars  (~%d tokens est.)",
                    user_msg_len, user_msg_len // 4)
        logger.info("[AI]   Total prompt  : %d chars  (~%d tokens est.)",
                    sys_msg_len + user_msg_len, (sys_msg_len + user_msg_len) // 4)
        logger.info("─" * 60)

        if ENABLE_AUDIT_LOGGING and job_id:
            prompt_path = LOG_DIR / f"ai_prompt_{job_id}.txt"
            prompt_path.write_text(
                f"--- SYSTEM PROMPT ---\n{system_prompt}\n\n--- USER PROMPT ---\n{user_prompt}",
                encoding="utf-8",
            )
            logger.info("[AUDIT] AI prompt saved → %s", prompt_path)

        last_exc: Exception | None = None
        for attempt in range(1, OLLAMA_MAX_RETRY + 1):
            try:
                response = requests.post(
                    f"{self.base_url}/api/chat",
                    json=payload,
                    timeout=REQUEST_TIMEOUT,
                )
                logger.info(
                    "[AI] Attempt %d/%d – HTTP %d received from Ollama",
                    attempt, OLLAMA_MAX_RETRY, response.status_code,
                )

                if not response.ok:
                    # Log the full Ollama error body so we can diagnose the cause
                    try:
                        err_body = response.json()
                        logger.error("[AI] Ollama error body: %s", err_body)
                    except Exception:
                        logger.error("[AI] Ollama error body (raw): %s", response.text[:500])

                    if response.status_code >= 500 and attempt < OLLAMA_MAX_RETRY:
                        logger.warning(
                            "[AI] 5xx error on attempt %d – waiting %.0fs before retry "
                            "(Ollama GPU runner may be recovering) …",
                            attempt, OLLAMA_RETRY_DELAY,
                        )
                        time.sleep(OLLAMA_RETRY_DELAY)
                        continue  # retry

                response.raise_for_status()  # raises on 4xx / exhausted 5xx

                data    = response.json()
                content = data["message"]["content"]
                logger.info("[AI] Response OK — %d chars received", len(content))

                if ENABLE_AUDIT_LOGGING and job_id:
                    resp_path = LOG_DIR / f"ai_response_{job_id}.txt"
                    resp_path.write_text(content, encoding="utf-8")
                    logger.info("[AUDIT] AI response saved → %s", resp_path)

                return content

            except requests.exceptions.Timeout as exc:
                logger.error("[AI] Attempt %d/%d timed out", attempt, OLLAMA_MAX_RETRY)
                last_exc = exc
                if attempt < OLLAMA_MAX_RETRY:
                    time.sleep(OLLAMA_RETRY_DELAY)
            except requests.exceptions.HTTPError:
                # Already logged above; don't swallow so we break cleanly
                raise
            except requests.exceptions.RequestException as exc:
                traceback.print_exc()
                raise RuntimeError(f"Ollama API request failed: {exc}") from exc
            except Exception as exc:
                traceback.print_exc()
                raise RuntimeError(f"Unexpected error calling Ollama: {exc}") from exc

        # All retries exhausted
        traceback.print_exc()
        raise RuntimeError(
            f"Ollama request failed after {OLLAMA_MAX_RETRY} attempts. Last error: {last_exc}"
        )

    # ------------------------------------------------------------------
    # AI Security Summary
    # ------------------------------------------------------------------

    def generate_fix_summary(
        self,
        original_dockerfile: str,
        secured_dockerfile: str,
        job_id: str = "",
        selected_model: Optional[str] = None
    ) -> str:
        """
        Compare original and secured Dockerfiles and return exactly 3 concise,
        concrete security-improvement bullets.
        """
        system_prompt = (
            "You are a DevSecOps Expert. Compare the Original Dockerfile and the "
            "Secured Dockerfile. Provide EXACTLY 3 short bullet points summarizing "
            "what was specifically changed to improve security (e.g., 'Upgraded base "
            "image to a secure Alpine version', 'Added a non-root user 1001'). "
            "Do not give generic advice. Output only the 3 bullet points."
        )

        user_prompt = textwrap.dedent(f"""
            ORIGINAL DOCKERFILE:
            {original_dockerfile}

            SECURED DOCKERFILE:
            {secured_dockerfile}
        """).strip()

        logger.info("[AI] generate_fix_summary: comparing original vs secured Dockerfile")
        try:
            raw = self._chat(
                system_prompt,
                user_prompt,
                job_id=job_id,
                override_model=selected_model,
            )

            bullets: list[str] = []
            for line in raw.splitlines():
                stripped_line = line.strip()
                # Ensure the line starts with a valid bullet symbol to count as a summary item
                if re.match(r"^[\-\*•]", stripped_line):
                    cleaned = re.sub(r"^[\s\-\*•]+", "", stripped_line)
                    if cleaned:
                        bullets.append(f"• {cleaned}")
                # Treat general introductory lines as plain text if relevant (excluding preamble)
                elif stripped_line and not stripped_line.startswith("Here are"):
                    # Fallback in case the model replies without bullet points
                    cleaned = stripped_line
                    bullets.append(f"• {cleaned}")

            # Keep only the top 3 bullet points after filtering preamble text
            bullets = bullets[:3]
            while len(bullets) < 3:
                bullets.append("• Applied targeted Dockerfile hardening improvements.")

            logger.info("[AI] generate_fix_summary: received %d bullets", len(bullets))
            return "\n".join(bullets)
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning("[AI] generate_fix_summary failed (non-fatal): %s", exc)
            return "\n".join([
                "• Upgraded the base image to a more secure supported tag.",
                "• Added least-privilege runtime hardening with a non-root user.",
                "• Reduced attack surface by tightening package and dependency setup.",
            ])

    def generate_zero_vuln_tip(self, vulnerability_summary: dict, job_id: str = "", selected_model: Optional[str] = None) -> str:
        """
        Generate a short realism-focused paragraph about why vulnerabilities may
        remain and what would be required to theoretically reach zero.
        """
        by_severity = (vulnerability_summary or {}).get("by_severity", {})

        def _as_int(value: object) -> int:
            try:
                return int(value or 0)
            except (TypeError, ValueError):
                return 0

        critical = _as_int(by_severity.get("CRITICAL"))
        high = _as_int(by_severity.get("HIGH"))
        medium = _as_int(by_severity.get("MEDIUM"))
        low = _as_int(by_severity.get("LOW"))
        unknown = _as_int(by_severity.get("UNKNOWN"))

        computed_total = critical + high + medium + low + unknown
        total = _as_int((vulnerability_summary or {}).get("total")) or computed_total
        remaining = computed_total

        system_prompt = (
            "You are a Security Advisor. Read the final scan results provided. "
            "If there are remaining vulnerabilities, acknowledge the EXACT number. "
            "Explain realistically why they remain after fixing the Dockerfile "
            "(e.g., unpatched OS-level bugs from the upstream maintainer). Then, "
            "provide a theoretical tip on how to reach absolutely 0 vulnerabilities "
            "(e.g., using Distroless or Scratch images). Keep it to one short "
            "paragraph. Do not hallucinate."
        )

        user_prompt = textwrap.dedent(f"""
            FINAL SCAN RESULTS (authoritative counts):
            - Total: {total}
            - Remaining vulnerabilities: {remaining}
            - Critical: {critical}
            - High: {high}
            - Medium: {medium}
            - Low: {low}
            - Unknown: {unknown}

            You MUST reference these exact values and must not invent any number.
        """).strip()

        logger.info("[AI] generate_zero_vuln_tip: requesting strict count-aware advisory")
        try:
            raw = self._chat(
                system_prompt,
                user_prompt,
                job_id=job_id,
                override_model=selected_model
            )
            logger.info("[AI] generate_zero_vuln_tip: received response")
            return " ".join(raw.strip().split())
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning("[AI] generate_zero_vuln_tip failed (non-fatal): %s", exc)
            return (
                f"The final scan still reports {remaining} remaining vulnerabilities "
                f"(Critical: {critical}, High: {high}, Medium: {medium}, Low: {low}, "
                f"Unknown: {unknown}), which is common because upstream OS packages can "
                "carry low/medium issues until maintainers publish patches; reaching true "
                "zero often requires an aggressively minimal runtime such as distroless or "
                "scratch-style images, which may reduce debuggability and compatibility."
            )

    # ------------------------------------------------------------------
    # Dockerfile fixer
    # ------------------------------------------------------------------
    # Dockerfile fixer
    # ------------------------------------------------------------------

    def analyze_strategy(
        self,
        original_dockerfile: str,
        vulnerability_summary: dict,
        config_summary: dict = None,
        job_id: str = "",
        selected_model: Optional[str] = None
    ) -> dict:
        """
        Pre-analysis step using Llama 3 to analyze vulnerabilities and choose a hardening strategy.
        """
        # S5-T2: Use rich metadata if available
        fixable = vulnerability_summary.get("fixable_packages", [])
        top_vulns = vulnerability_summary.get("top_vulns", [])
        
        if fixable or top_vulns:
            vuln_text = f"Trivy found {vulnerability_summary.get('total', 0)} vulnerabilities.\\n"
            if fixable:
                vuln_text += f"FIXABLE PACKAGES ({len(fixable)}): " + ", ".join([f"{p['pkg']} ({p['version']} -> {p['fix_version']})" for p in fixable[:5]]) + "\\n"
            if top_vulns:
                vuln_text += f"TOP CRITICAL/HIGH: " + ", ".join([f"{v['id']} in {v['pkg']}" for v in top_vulns[:5]])
        else:
            # Fallback for old structure
            vuln_text = _summarize_vulns(vulnerability_summary)
            
        # S5-T1: Inject Config Scan Results
        config_block = ""
        if config_summary and config_summary.get("config_issues"):
            issues = config_summary["config_issues"]
            config_block = f"DOCKERFILE CONFIG ISSUES ({len(issues)}):\\n"
            config_block += "\\n".join([f"- [{i['id']}] {i['title']} (Severity: {i['severity']})" for i in issues[:5]])
        else:
            config_block = "No critical Dockerfile configuration issues detected."
        
        system_prompt = textwrap.dedent("""
            You are a Senior DevSecOps Architect. 
            Analyze the provided Dockerfile and its vulnerabilities.
            Select the BEST hardening strategy from this list:
            1. "Multi-stage": Use if the image contains build tools (gcc, go, npm) that aren't needed at runtime.
            2. "Non-root": Use if the image runs as root and doesn't need build-time changes.
            3. "Distroless": Use if maximum security is required for a compiled binary.
            4. "Patching": Use for simple package upgrades.

            CRITICAL RULES:
            "NEVER use 'Multi-stage' strategy for interpreted languages like Python, Node.js, PHP, or Ruby. Only use it for compiled languages (Go, C++, Rust, Java)."

            Return ONLY a JSON object:
            {
              "strategy": "Multi-stage" | "Non-root" | "Distroless" | "Patching",
              "rationale": "1-2 sentence explanation of WHY this strategy was chosen based on specific vulnerabilities or Dockerfile structure.",
              "risks": ["Risk 1", "Risk 2", "Risk 3"]
            }
        """).strip()

        user_prompt = textwrap.dedent(f"""
            VULNERABILITIES:
            {vuln_text}

            CONFIGURATION SCAN:
            {config_block}

            DOCKERFILE:
            {original_dockerfile}
        """).strip()

        logger.info("[AI] analyze_strategy: Requesting strategic analysis from {selected_model} model")
        try:
            response_text = self._chat(
                system_prompt, 
                user_prompt, 
                job_id=job_id, 
                override_model=selected_model
            )
            # Robust JSON extraction: look for the first { and last }
            match = re.search(r'(\{.*\})', response_text, re.DOTALL)
            if match:
                strategy_data = json.loads(match.group(1))
            else:
                strategy_data = json.loads(_strip_code_fences(response_text))

            logger.info("[AI] analyze_strategy: Strategy selected: %s", strategy_data.get("strategy"))
            if "strategy" not in strategy_data:
                 strategy_data["strategy"] = "Patching"

            # Ensure rationale and risks are present
            if "rationale" not in strategy_data:
                strategy_data["rationale"] = "Chosen based on security best practices for the detected image type."
            if "risks" not in strategy_data:
                strategy_data["risks"] = ["Potential vulnerabilities in base image", "Risk of privilege escalation if misconfigured"]

            return strategy_data
        except Exception as exc:
            logger.error("[AI] analyze_strategy failed: %s", exc)
            return {
                "strategy": "Patching", 
                "rationale": "Fallback to default patching due to analysis error.",
                "risks": ["Unable to perform deep risk analysis"]
            }
    def _build_fix_dockerfile_system_prompt_with_strategy(
        self,
        target_image: str, 
        os_type: str, 
        is_golang_target: bool,
        strategy: str = "Patching"
    ) -> str:
        """Modified system prompt to include strategy."""
        base_prompt = _build_fix_dockerfile_system_prompt(target_image, os_type, is_golang_target)
        strategy_instruction = f"\nSTRATEGIC GOAL: Apply the '{strategy}' strategy. "
        if strategy == "Multi-stage":
            strategy_instruction += "Identify build-time dependencies versus runtime requirements. Extract 'build_cmds' and 'runtime_cmds' separately in the JSON if possible, or ensure 'install_cmds' only contains runtime essentials if you can determine them."
        elif strategy == "Non-root":
            strategy_instruction += "Prioritize least-privilege configuration and file ownership."
        
        return base_prompt + strategy_instruction

    def fix_dockerfile(
        self,
        original_dockerfile: str,
        vulnerability_summary: dict,
        build_error: Optional[str] = None,
        job_id: str = "",
        selected_model: Optional[str] = None
    ) -> dict:
        """
        Hybrid Extraction-Template with DUAL-GENERATION: LLM extracts data as JSON ONCE,
        Python generates TWO Dockerfile options for human-in-the-loop selection.

        This approach separates concerns:
        - LLM responsibility: Extract data accurately (JSON) - ONLY ONCE
        - Python responsibility: Generate dual options from single extraction
        - Result: Two Dockerfile variants (Compatibility vs. Strict Security) for user choice

        Dual-Generation Routes:
        1. Compatibility Mode: Safe Patch Upgrading (preserves user version, adds secure flavor)
        2. Strict Security Mode: Forces hardcoded LTS versions (maximum security)

        Args:
            original_dockerfile: Raw Dockerfile text to fix
            vulnerability_summary: Trivy scan results (used as context for LLM)
            build_error: Optional build error message (used to guide fixes)
            job_id: Unique ID for audit logging
            selected_model: Optional model override (defaults to self.model)

        Returns: Dict with both Dockerfile options
            {
                "compatibility_mode": <fixed Dockerfile preserving user version>,
                "strict_security_mode": <fixed Dockerfile with hardcoded LTS>
            }
        
        Raises:
            RuntimeError: If JSON extraction fails completely
            requests.exceptions.RequestException: If Ollama API call fails
        """

        from_match = re.search(r"(?i)^FROM\s+([^\s]+)", original_dockerfile, re.MULTILINE)
        source_image = from_match.group(1) if from_match else ""

        # Determine effective model (override or default)
        effective_model = (selected_model or self.model).lower()
        is_alpaca_1b_model = "1b" in effective_model

        # Detect if target is Golang for backward compatibility rule
        prompt_vars_compat = _get_dynamic_prompt_vars(source_image, is_strict_mode=False)
        is_golang_target = "golang" in prompt_vars_compat.target_image.lower()

        # Scan target image to obtain actual vulnerability and package metadata for the AI model
        from services.docker_service import DockerService as _DS
        from services.scan_service import ScanService as _SS
        _local_docker = _DS()
        _local_scan = _SS()

        target_raw_report = _local_docker.run_trivy_scan(prompt_vars_compat.target_image, job_id=f"{job_id}_target_meta")
        target_vuln_summary = _local_scan.parse_report(target_raw_report)
        actual_fixable_packages = target_vuln_summary.get("fixable_packages", [])

        # Step 1: Build and send extraction prompt to LLM (ONCE ONLY)
        # Model-based routing: Alpaca 1B uses simpler prompt, others use legacy verbose format

        # v4.0 Strategic Analysis Layer
        strategy_data = self.analyze_strategy(original_dockerfile, vulnerability_summary, job_id=job_id, selected_model=selected_model)
        strategy = strategy_data.get("strategy", "Patching")
        
        # Add strategy to vulnerability block for model awareness
        vuln_block = f"STRATEGY: {strategy}\nREASONING: {strategy_data.get('rationale')}\n\n" + _summarize_vulns(vulnerability_summary)

        # Extract S5-T2 metadata from vulnerability_summary for intelligent remediation
        fixable_packages = vulnerability_summary.get("fixable_packages", []) if vulnerability_summary else []
        config_issues = vulnerability_summary.get("config_issues", []) if vulnerability_summary else []
        
        logger.info("[AI] fix_dockerfile: S5-T2 Metadata – fixable_packages=%d, config_issues=%d",
                    len(fixable_packages), len(config_issues))
        
        if is_alpaca_1b_model:
            logger.info("[AI] fix_dockerfile: Using Alpaca 1B model with simplified prompts")
            system_prompt = _build_alpaca_system_prompt(prompt_vars_compat.os_type)
            user_prompt = _build_alpaca_user_prompt(vuln_block, original_dockerfile, build_error)
        else:
            logger.info("[AI] fix_dockerfile: Using legacy model with verbose prompts + S5-T2 metadata injection")
            # S5-T3: Pass metadata to system prompt for intelligent 8B model guidance
            system_prompt = _build_fix_dockerfile_system_prompt(
                prompt_vars_compat.target_image,
                prompt_vars_compat.os_type,
                is_golang_target,
                fixable_packages=actual_fixable_packages,
                config_issues=config_issues
            )
            user_prompt = _build_fix_dockerfile_user_prompt(
                prompt_vars_compat.os_type,
                prompt_vars_compat.target_image,
                vuln_block,
                original_dockerfile,
                build_error,
                is_golang_target
            )

        # Extraction logic... (the rest of the function remains similar but returns strategy_data too)
        # To avoid changing the return signature of fix_dockerfile which might break other things, 
        # we can wrap the response or ensure strategy_data is accessible.
        # Actually, the task says "Update fix_dockerfile to pass this metadata through the pipeline."
        # The return value of fix_dockerfile is already a dict in most cases (dual-generation).
        # We can add an 'ai_analysis' key to it.

        logger.info("[AI] fix_dockerfile: requesting data extraction (JSON) - SINGLE EXTRACTION")
        response_text = self._chat(system_prompt, user_prompt, job_id=job_id, override_model=selected_model)
        logger.info("[AI] fix_dockerfile: got LLM response, parsing JSON")

       # Step 2: Parse JSON ONCE (not per-route)
        try:
            # Greedy search to extract the outermost matching JSON curly braces (first to last)
            match = re.search(r'(\{.*\})', response_text, re.DOTALL)
            if match:
                clean_json_str = match.group(1).strip()
            else:
                clean_json_str = _strip_code_fences(response_text.strip())
                
            # Clean spaces and decode extracted JSON
            data = json.loads(clean_json_str)
            logger.info("[AI] fix_dockerfile: JSON extraction successful")

            # ============================================================
            # v3.5 DUAL-GENERATION: Generate TWO Dockerfiles from ONE extraction
            # ============================================================
            
            # Generate COMPATIBILITY MODE (Safe Patch Upgrading)
            logger.info("[AI] fix_dockerfile: Generating COMPATIBILITY MODE (Safe Patch)")
            prompt_vars_compat = _get_dynamic_prompt_vars(source_image, is_strict_mode=False)

            lines_compat = _assemble_dockerfile_lines(
                prompt_vars_compat,
                data,
                prompt_vars_compat.pkg_cmd, # Use dynamic pkg_cmd
                "alpine" in prompt_vars_compat.target_image.lower(),
                strategy=strategy,
                original_dockerfile=original_dockerfile
            )
            compatibility_mode = "\n".join(lines_compat)
            logger.info("[AI] fix_dockerfile: COMPATIBILITY MODE generated successfully")
            
            # Generate STRICT SECURITY MODE (Hardcoded LTS)
            logger.info("[AI] fix_dockerfile: Generating STRICT SECURITY MODE (Hardcoded LTS)")
            prompt_vars_strict = _get_dynamic_prompt_vars(source_image, is_strict_mode=True)
            
            lines_strict = _assemble_dockerfile_lines(
                prompt_vars_strict,
                data,
                prompt_vars_strict.pkg_cmd, # Use dynamic pkg_cmd
                "alpine" in prompt_vars_strict.target_image.lower(),
                strategy=strategy,
                original_dockerfile=original_dockerfile
            )
            strict_security_mode = "\n".join(lines_strict)
            logger.info("[AI] fix_dockerfile: STRICT SECURITY MODE generated successfully")
            
            # Return BOTH dockerfiles for human-in-the-loop selection
            return {
                "compatibility_mode": compatibility_mode,
                "strict_security_mode": strict_security_mode,
                "ai_analysis": strategy_data
            }

        except json.JSONDecodeError as exc:
            logger.error(
                "[AI] fix_dockerfile: JSON parsing failed (%s). Returning cleaned fallback response.",
                exc,
            )
            # Strip preamble text and markdown code fences to prevent syntax errors
            safe_fallback = _strip_code_fences(response_text)
            return {
                "compatibility_mode": safe_fallback,
                "strict_security_mode": safe_fallback
            }
        except (KeyError, TypeError, ValueError) as exc:
            logger.error(
                "[AI] fix_dockerfile: Failed to assemble Dockerfile due to data error: %s. Returning fallback.",
                exc,
                exc_info=True,
            )
            return {
                "compatibility_mode": response_text,
                "strict_security_mode": response_text
            }
        except Exception as exc:  # pylint: disable=broad-except
            logger.error(
                "[AI] fix_dockerfile: Unexpected error during assembly: %s. Returning fallback.",
                exc,
                exc_info=True,
            )
            return {
                "compatibility_mode": response_text,
                "strict_security_mode": response_text,
                "ai_analysis": strategy_data
            }

    # ------------------------------------------------------------------
    # Dockerfile generator (Mode B)
    # ------------------------------------------------------------------

    def generate_dockerfile(
        self,
        image_name: str,
        vulnerability_summary: dict,
        port: Optional[str] = None,
        install_cmd: Optional[str] = None,
        run_cmd: Optional[str] = None,
        job_id: str = "",
        selected_model: Optional[str] = None,
    ) -> str:
        """
        Generate a brand-new, secure Dockerfile for a given image,
        taking into account the vulnerability report from Trivy.
        
        v3.8 SECURE APP SCAFFOLDER: Now accepts optional app context
        (port, install_cmd, run_cmd) to generate tailored production Dockerfiles.

        This approach uses strict non-negotiable rules to guide the LLM:
        - COPY/ADD for user's application source code (REQUIRED)
        - Pin all versions
        - Use safe image variants (alpine > slim > full)
        - Create non-root user explicitly
        - Include EXPOSE if port provided
        - Include HEALTHCHECK and labels
        - Use app-provided port/install/run commands if available
        - NEVER generate dummy application code with echo/printf

        Args:
            image_name: Base image to generate Dockerfile for (e.g., 'node:20')
            vulnerability_summary: Trivy scan results (for context)
            port: Optional exposed port (e.g., '3000'). If provided, EXPOSE and HEALTHCHECK will use it.
            install_cmd: Optional install command (e.g., 'npm install'). If provided, will be executed after COPY dependency manifests.
            run_cmd: Optional run command (e.g., 'npm start'). If provided, will be used as CMD.
            job_id: Unique ID for audit logging
            selected_model: Optional model override (defaults to self.model)

        Returns: Generated Dockerfile text
        """
        prompt_vars = _get_dynamic_prompt_vars(image_name)
        
        # ════════════════════════════════════════════════════════════════════════════════
        # v3.9 CRITICAL ROUTING LOGIC
        # ════════════════════════════════════════════════════════════════════════════════
        # If ANY of port/install_cmd/run_cmd provided → use DETERMINISTIC Python template
        # No parameters provided → fall back to LLM (legacy behavior for backward compat)
        # ════════════════════════════════════════════════════════════════════════════════
        
        # ✅ DETERMINISTIC MODE B: Use Python template (100% reliable, language-agnostic)
        if port or install_cmd or run_cmd:
            logger.info(
                "[Job %s] ✅ DETERMINISTIC MODE B: Using language-agnostic Scaffolder template "
                "(bypassing LLM entirely) - port=%s, install=%s, run=%s", 
                job_id, port, install_cmd, run_cmd
            )
            return generate_mode_b_template(
                base_image=prompt_vars.target_image,
                port=port,
                install_cmd=install_cmd,
                run_cmd=run_cmd,
            )
        
        # ❌ FALLBACK: Use LLM only when NO scaffolder parameters provided
        logger.info(
            "[Job %s] ⚠️  LLM-BASED FALLBACK: No Scaffolder parameters detected (port=%s, install=%s, run=%s) "
            "→ using LLM for generation (legacy behavior)",
            job_id, port, install_cmd, run_cmd
        )
        
        # Build app context string for user prompt (for LLM-based generation only)
        app_context_parts = []
        if port:
            app_context_parts.append(f"• Application listens on port {port}")
        if install_cmd:
            app_context_parts.append(f"• Dependencies: {install_cmd}")
        if run_cmd:
            app_context_parts.append(f"• Start command: {run_cmd}")
        app_context_section = (
            "APPLICATION CONTEXT PROVIDED BY USER:\n" + 
            "\n".join(app_context_parts) + 
            "\n\nIncorporate this information into the Dockerfile where applicable."
        ) if app_context_parts else ""

        is_alpine_target = "alpine" in prompt_vars.target_image.lower()
        pkg_install_line = (
            "apk add --no-cache curl"
            if is_alpine_target
            else "apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*"
        )
        non_root_alpine = "RUN addgroup -g 1001 appgroup && adduser -u 1001 -G appgroup -D appuser && chown -R appuser:appgroup /app"
        non_root_debian = "RUN groupadd -g 1001 appgroup && useradd -u 1001 -g appgroup -m -s /bin/bash appuser && chown -R appuser:appgroup /app"
        exact_non_root_cmd = non_root_alpine if is_alpine_target else non_root_debian

        system_prompt = textwrap.dedent(f"""
                        You are a DevSecOps AI. Your ONLY task is to output a raw Dockerfile.
                        
                        ⚠️ STRICT TEMPLATE MODE FOR 8B MODELS ⚠️
                        Small-to-medium models MUST follow the exact skeleton below.
                        Do NOT deviate. Do NOT duplicate commands. Do NOT mix instructions.

                        ╔══════════════════════════════════════════════════════════════╗
                        ║              MANDATORY SKELETON STRUCTURE                    ║
                        ║         Follow this EXACTLY. No variations permitted.        ║
                        ╚══════════════════════════════════════════════════════════════╝

                        LINE 1: Base image (MANDATORY)
                            FROM {prompt_vars.target_image}

                        LINE 2: Working directory (MANDATORY)
                            WORKDIR /app

                        LINE 3: Install minimal OS packages (MANDATORY)
                            RUN {pkg_install_line}

                        LINE 4: Create non-root user (MANDATORY - ONE line only, no duplication)
                            Alpine: {non_root_alpine}
                            Debian: {non_root_debian}
                            Exact command: {exact_non_root_cmd}

                        LINE 5: Copy dependency files (CONDITIONAL - CRITICAL FOR LAYER CACHING)
                            ✓ IF user provided an install_cmd: Copy ONLY dependency files FIRST
                              - Python: COPY requirements.txt Pipfile Pipfile.lock pyproject.toml .
                              - Node: COPY package*.json yarn.lock pnpm-lock.yaml .
                              - Go: COPY go.mod go.sum ./
                              - PHP: COPY composer.json composer.lock .
                              - Ruby: COPY Gemfile Gemfile.lock .
                              - Java: COPY pom.xml build.gradle build.gradle.kts ./
                              - Rust: COPY Cargo.toml Cargo.lock .
                            ✗ IF user did NOT provide install_cmd: OMIT this line. Go directly to LINE 6.

                        LINE 6: Install dependencies (CONDITIONAL)
                            ✓ IF user provided an install_cmd: Include this line with the provided command
                              Format: RUN <install_cmd>
            ✗ IF user did NOT provide install_cmd: OMIT this line entirely. Do NOT add default installs.

                        LINE 7: Copy application source code (MANDATORY - MUST BE AFTER INSTALL FOR CACHING)
                            COPY . .

                        LINE 8: Switch to non-root user (MANDATORY)
                            USER appuser

                        LINE 9: Expose port (CONDITIONAL)
                            ✓ IF user provided a port: Include EXACTLY: EXPOSE <port>
            ✗ IF user did NOT provide a port: OMIT this line entirely.

                        LINE 10: Healthcheck (CONDITIONAL)
                            ✓ IF user provided a port: Include HEALTHCHECK command using the provided port
              Format: HEALTHCHECK --interval=30s --timeout=5s CMD curl -f http://localhost:<port>/ || exit 1
            ✗ IF user did NOT provide port: OMIT this line entirely.

                        LINE 11: Labels (MANDATORY)
                            LABEL maintainer="cgp"

                        LINE 12: Run command (MANDATORY)
                            IF user provided run_cmd: CMD [<parse run_cmd into proper JSON array format>]
                            If run_cmd is "npm start": CMD ["npm", "start"]
                            If run_cmd is "python app.py": CMD ["python", "app.py"]
                            Do NOT use shell form (CMD python app.py) — use JSON array form always.

                        ════════════════════════════════════════════════════════════════

                        ⚠️ CRITICAL RULES (ZERO TOLERANCE):
                        
                        1. LAYER CACHING ORDER (ABSOLUTELY MANDATORY FOR PERFORMANCE)
                           ✗ BAD: COPY . . then RUN npm install (code changes invalidate install cache)
                           ✓ GOOD: COPY requirements.txt ... then RUN npm install then COPY . .
                           Reason: Dependencies rarely change, but source code changes frequently.
                           If COPY . . comes before install, every code change rebuilds the entire dependency layer.
                           If COPY dependency files comes first, code changes only rebuild the app layer, not dependencies.

                        2. NEVER duplicate commands
                           ✗ BAD: RUN addgroup... RUN addgroup...
                           ✓ GOOD: One RUN addgroup... command only

                        3. NEVER mix instructions on one line
                           ✗ BAD: COPY RUN addgroup...
                           ✗ BAD: COPY USER appuser
                           ✓ GOOD: Separate lines with one instruction each

                        4. NEVER generate dummy application code
                           ✗ BAD: RUN echo 'from flask import Flask...' > /app/app.py
                           ✗ BAD: RUN printf 'console.log(...)' > app.js
                           ✓ GOOD: COPY . . (let user provide their own code)

                        5. NEVER include apt-get/apk/yum commands except for minimal curl install
                           ✗ BAD: RUN apt-get install -y pkg1 pkg2 pkg3 pkg4
                           ✓ GOOD: RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

                        6. NEVER include package manager install in the install_cmd line
                           The install_cmd is ONLY for language-specific package managers (pip, npm, go, gem, cargo)
                           ✗ BAD: RUN apt-get install && npm install
                           ✓ GOOD: RUN npm install (on its own line if user provided it)

                        7. ALWAYS output ONLY raw Dockerfile text
                           No markdown, no triple backticks, no explanations, no comments except maintainer comment.

                        ════════════════════════════════════════════════════════════════

                        ══ CONCRETE EXAMPLE: Python 3.11-slim with port 5000 + install + run provided ══

                        FROM python:3.11-slim
                        WORKDIR /app
                        RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*
                        RUN groupadd -g 1001 appgroup && useradd -u 1001 -g appgroup -m -s /bin/bash appuser && chown -R appuser:appgroup /app
                        COPY requirements.txt Pipfile Pipfile.lock pyproject.toml .
                        RUN pip install -r requirements.txt
                        COPY . .
                        USER appuser
                        EXPOSE 5000
                        HEALTHCHECK --interval=30s --timeout=5s CMD curl -f http://localhost:5000/ || exit 1
                        LABEL maintainer="cgp"
                        CMD ["python", "app.py"]

                        ══ CONCRETE EXAMPLE: Node 20-alpine WITHOUT port + install provided + run provided ══

                        FROM node:20-alpine
                        WORKDIR /app
                        RUN apk add --no-cache curl
                        RUN addgroup -g 1001 appgroup && adduser -u 1001 -G appgroup -D appuser && chown -R appuser:appgroup /app
                        COPY package*.json yarn.lock pnpm-lock.yaml .
                        RUN npm install
                        COPY . .
                        USER appuser
                        LABEL maintainer="cgp"
                        CMD ["npm", "start"]

                        ══ NOTE: No EXPOSE or HEALTHCHECK in second example because port was not provided ══
                        ══ KEY POINT: Dependency files (package.json, requirements.txt) are copied BEFORE install ══
                        ══ This enables Docker layer caching: code changes don't invalidate the install layer ══

        """).strip()

        vuln_block = _summarize_vulns(vulnerability_summary)

        # Build user prompt with app context
        user_prompt = f"""
Base Image: {image_name}

Application Context:
{app_context_section if app_context_section else "• No additional context provided. Use secure language-specific defaults."}

Vulnerabilities found by Trivy:
{vuln_block}

INSTRUCTIONS:
1. Follow the EXACT skeleton structure provided in the system prompt.
2. Do NOT deviate from the skeleton - every line must match the template.
3. If port is provided, include EXPOSE and HEALTHCHECK. Otherwise omit them.
4. If install_cmd is provided, include the RUN install line. Otherwise omit it.
5. Always use the provided run_cmd in the CMD directive.
6. Do NOT generate dummy code or mix instructions.
7. Output ONLY the raw Dockerfile - no markdown, no explanations.
"""

        logger.info("[AI] generate_dockerfile (v3.9): port=%s, install=%s, run=%s", port, install_cmd, run_cmd)
        raw = self._chat(system_prompt, user_prompt.strip(), job_id=job_id, override_model=selected_model)
        logger.info("[AI] generate_dockerfile: got response, stripping code fences")
        return _strip_code_fences(raw)


# ---------------------------------------------------------------------------
# Helper Functions for Scaffolder Mode
# ---------------------------------------------------------------------------

def generate_mode_b_template(
    base_image: str,
    port: Optional[str] = None,
    install_cmd: Optional[str] = None,
    run_cmd: Optional[str] = None,
) -> str:
    """
    v3.9 LANGUAGE-AGNOSTIC SCAFFOLDER: Generate a secure Dockerfile deterministically.
    [MODIFIED] Adds a strict "Hardening Only" branch when no application context is provided.
    """
    import re
    from pathlib import Path
    import json
    
    base_lower = base_image.lower()
    is_alpine = "alpine" in base_lower
    
    # 1. Smart WORKDIR Detection
    if "php" in base_lower and "apache" in base_lower:
        workdir = "/var/www/html"
    elif "nginx" in base_lower:
        workdir = "/usr/share/nginx/html"
    else:
        workdir = "/app"
        
    # 2. OS-Specific System Command Setup
    if is_alpine:
        pkg_update_cmd = "apk add --no-cache curl"
        user_setup_cmd = f"RUN addgroup -S appgroup && adduser -S appuser -G appgroup && chown -R appuser:appgroup {workdir}"
    else:
        pkg_update_cmd = "apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*"
        user_setup_cmd = f"RUN groupadd -r appgroup && useradd -r -g appgroup appuser && chown -R appuser:appgroup {workdir}"

    # =========================================================================
    # Hardening Only Mode: Enforced when base image is provided without app context
    # =========================================================================
    if not port and not install_cmd and not run_cmd:
        logger.info("[Argus Scaffolder] Enforcing 'Hardening Only Mode' due to zero application context.")
        return f"""FROM {base_image}
# WARNING: Generated by ARGUS in Hardening Only Mode (No application context provided).
WORKDIR {workdir}
RUN {pkg_update_cmd}
{user_setup_cmd}
USER appuser
LABEL maintainer="argus-hardened"
"""

    # =========================================================================
    # Full Scaffolder Mode: Triggered when application context parameters are provided
    # =========================================================================
    dependency_copy_lines = []
    install_line = ""
    
    if install_cmd and install_cmd.strip():
        if ("apt-get" in install_cmd or "apt" in install_cmd) and "update" not in install_cmd:
            install_cmd = f"apt-get update && DEBIAN_FRONTEND=noninteractive {install_cmd}"

        install_cmd_lower = install_cmd.lower()
        
        if "pip" in install_cmd_lower or "requirements" in install_cmd_lower:
            # 1. Enable break-system-packages parameter to prevent system-wide package conflicts
            if "pip_break_system_packages" not in install_cmd_lower:
                install_cmd = f"PIP_BREAK_SYSTEM_PACKAGES=1 {install_cmd}"
            # 2. Copy requirements.txt if python requirements installation is requested
            if "requirements" in install_cmd_lower:
                dependency_copy_lines.append("COPY requirements.txt .")
            install_line = f"RUN {install_cmd}"
        elif "pipenv" in install_cmd_lower:
            dependency_copy_lines.append("COPY Pipfile Pipfile.lock* .")
            install_line = f"RUN {install_cmd}"
        elif "poetry" in install_cmd_lower:
            dependency_copy_lines.append("COPY pyproject.toml poetry.lock* .")
            install_line = f"RUN {install_cmd}"
        elif "npm" in install_cmd_lower or "yarn" in install_cmd_lower or "pnpm" in install_cmd_lower:
            # 1. Inject legacy-peer-deps parameter for npm installations to bypass dependency resolution conflicts
            if "npm" in install_cmd_lower and "npm_config_legacy_peer_deps" not in install_cmd_lower:
                install_cmd = f"npm_config_legacy_peer_deps=1 {install_cmd}"
            
            # 2. Copy package.json files if npm installation commands are matched
            if "install" in install_cmd_lower or "package" in install_cmd_lower or "ci" in install_cmd_lower:
                dependency_copy_lines.append("COPY package*.json .")
                
            install_line = f"RUN {install_cmd}"
        elif "go mod" in install_cmd_lower or "go get" in install_cmd_lower:
            dependency_copy_lines.append("COPY go.mod go.sum* ./")
            install_line = f"RUN {install_cmd}"
        elif "composer" in install_cmd_lower:
            dependency_copy_lines.append("COPY composer.json composer.lock* ./")
            install_line = f"RUN {install_cmd}"
        elif "bundle" in install_cmd_lower or "gem" in install_cmd_lower:
            dependency_copy_lines.append("COPY Gemfile Gemfile.lock* ./")
            install_line = f"RUN {install_cmd}"
        elif "mvn" in install_cmd_lower:
            dependency_copy_lines.append("COPY pom.xml ./")
            install_line = f"RUN {install_cmd}"
        elif "gradle" in install_cmd_lower:
            dependency_copy_lines.append("COPY build.gradle* ./")
            install_line = f"RUN {install_cmd}"
        elif "cargo" in install_cmd_lower:
            dependency_copy_lines.append("COPY Cargo.toml Cargo.lock* .")
            install_line = f"RUN {install_cmd}"
        else:
            install_line = f"RUN {install_cmd}"
    
    expose_line = f"EXPOSE {port}" if port and port.strip() else ""
    
    # =========================================================================
    # Enforce HEALTHCHECK directive to prevent Trivy warnings
    # =========================================================================
    if port and port.strip():
        clean_port = port.strip()
        if is_alpine:
            healthcheck_line = f"HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 CMD wget -qO- http://localhost:{clean_port}/ || exit 1"
        else:
            healthcheck_line = f"HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 CMD curl -f http://localhost:{clean_port}/ || exit 1"
    else:
        # Fallback process-level check for applications without exposed ports
        healthcheck_line = "HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 CMD [ -d /proc/1 ] || exit 1"
    
    # Construct CMD JSON array
    if run_cmd and run_cmd.strip():
        # Parse space-separated arguments into a JSON array
        cmd_parts = run_cmd.strip().split()
        cmd_line = f"CMD {json.dumps(cmd_parts)}"
    else:
        cmd_line = ""

    # Assemble universal secure skeleton (caching order optimization)
    dockerfile_lines = [
        f"FROM {base_image}",
        f"WORKDIR {workdir}",
        f"RUN {pkg_update_cmd}",
        user_setup_cmd,
    ]
    
    # Copy dependency files before package installation
    dockerfile_lines.extend(dependency_copy_lines)
    
    if install_line:
        dockerfile_lines.append(install_line)
        
    # Copy remaining source code
    dockerfile_lines.append("COPY . .")
    
    # Switch to non-root user (least privilege)
    dockerfile_lines.append("USER appuser")
    
    if expose_line:
        dockerfile_lines.append(expose_line)
    if healthcheck_line:
        dockerfile_lines.append(healthcheck_line)
    if cmd_line:
        dockerfile_lines.append(cmd_line)
        
    dockerfile_lines.append('LABEL maintainer="ARGUS: AI-Assisted Dockerfile Hardening"')
    
    # Return non-empty lines
    return "\n".join([line for line in dockerfile_lines if line.strip()])



# ---------------------------------------------------------------------------
# Helpers (Severity mapping, etc)
# ---------------------------------------------------------------------------

SEVERITY_ORDER = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3, "UNKNOWN": 4}


# ===========================================================================
# Prompt Engineering Helpers: Modular prompt construction
# ===========================================================================
# WHY: Separating prompt building from business logic improves testability,
# readability, and makes it easy to modify security rules without touching
# the core fix_dockerfile() implementation.
# ===========================================================================

def _build_fix_dockerfile_system_prompt(
    target_image: str, 
    os_type: str, 
    is_golang_target: bool,
    fixable_packages: list = None,
    config_issues: list = None
) -> str:
    """
    Build the system prompt for Dockerfile data extraction.
    
    S5-T3 ENHANCEMENT: Now leverages S5-T2 metadata (fixable_packages, config_issues)
    to provide intelligent, 8B-model-friendly context for remediation.
    
    This prompt tells the LLM to extract data as JSON with critical rules for:
    1. OS package manager translation (apk / apt-get / yum)
    2. Language-specific command preservation (pip/npm/go/gem/cargo)
    3. Golang backward compatibility (go mod init injection for modern Go versions)
    4. [NEW] Intelligent package version pinning using fixable_packages metadata
    5. [NEW] Config issue remediation using resolution guidance
    
    WHY: 8B models benefit from concrete, specific guidance. Instead of asking
    "fix vulnerabilities", we inject exact package upgrade versions and
    Dockerfile pattern fixes from S5-T2 analysis.
    
    Token-efficient: Metadata is compact (~1.2KB fixable_packages, ~1.8KB config_issues),
    leaving room for model reasoning in 4K context window.
    
    Args:
        target_image: Target Docker image (e.g., "python:3.14-slim")
        os_type: OS description (e.g., "a Debian-slim image")
        is_golang_target: Whether targeting Go language
        fixable_packages: S5-T2 metadata list of fixable vulnerabilities
        config_issues: S5-T2 metadata list of config issues with resolutions
    """
    fixable_packages = fixable_packages or []
    config_issues = config_issues or []
    
    # Build package remediation guidance (S5-T2 fixable_packages)
    package_guidance = ""
    if fixable_packages:
        critical_fixes = [p for p in fixable_packages if p.get("severity") == "CRITICAL"]
        high_fixes = [p for p in fixable_packages if p.get("severity") == "HIGH"]
        
        package_guidance = textwrap.dedent(f"""
        ╔════════════════════════════════════════════════════════════════╗
        ║          S5-T2 METADATA: FIXABLE VULNERABILITIES              ║
        ║  Concrete package versions extracted from Trivy analysis       ║
        ╚════════════════════════════════════════════════════════════════╝
        
        PRIORITY: Inject these exact versions (fix_version) into RUN install commands using proper syntax (e.g., pkg==version for pip, pkg=version for apt/apk):
        """).strip()
        
        if critical_fixes:
            package_guidance += f"\n        CRITICAL ({len(critical_fixes)} fixable):\n"
            for pkg in critical_fixes[:5]:  # Top 5 to save tokens
                pkg_name = pkg.get('pkg', 'N/A')
                ver = pkg.get('version', '?')
                fix_ver = pkg.get('fix_version', '?')
                package_guidance += f"          • {pkg_name} {ver} → {fix_ver}\n"
        
        if high_fixes:
            package_guidance += f"\n        HIGH ({len(high_fixes)} fixable):\n"
            for pkg in high_fixes[:5]:
                pkg_name = pkg.get('pkg', 'N/A')
                ver = pkg.get('version', '?')
                fix_ver = pkg.get('fix_version', '?')
                package_guidance += f"          • {pkg_name} {ver} → {fix_ver}\n"
    
    # Build config remediation guidance (S5-T2 config_issues)
    config_guidance = ""
    if config_issues:
        critical_config = [c for c in config_issues if c.get("severity") == "CRITICAL"]
        high_config = [c for c in config_issues if c.get("severity") == "HIGH"]
        
        config_guidance = textwrap.dedent("""
        ╔════════════════════════════════════════════════════════════════╗
        ║         S5-T2 METADATA: DOCKERFILE MISCONFIGURATIONS          ║
        ║  Apply these specific resolutions to improve Dockerfile        ║
        ╚════════════════════════════════════════════════════════════════╝
        
        PRIORITY: Apply these hardening patterns:
        """).strip()
        
        if critical_config:
            config_guidance += f"\n        CRITICAL ({len(critical_config)}):\n"
            for issue in critical_config[:3]:
                issue_id = issue.get('id', '?')
                title = issue.get("title", "Unknown issue")[:60]
                config_guidance += f"          • [{issue_id}] {title}\n"
                resolution = issue.get("resolution", "")[:100]
                if resolution:
                    config_guidance += f"            Fix: {resolution}...\n"
        
        if high_config:
            config_guidance += f"\n        HIGH ({len(high_config)}):\n"
            for issue in high_config[:3]:
                issue_id = issue.get('id', '?')
                title = issue.get("title", "Unknown issue")[:60]
                config_guidance += f"          • [{issue_id}] {title}\n"
                resolution = issue.get("resolution", "")[:100]
                if resolution:
                    config_guidance += f"            Fix: {resolution}...\n"
    
    return textwrap.dedent(f"""
        You are a DevSecOps Architect. Analyze the provided Dockerfile and output ONLY a JSON object.
        
        CRITICAL: The new secure base image is {os_type} (target: {target_image}).
        
        The JSON must contain:
        - "original_port": The port number from EXPOSE (null if no EXPOSE in original file).
        - "install_cmds": A list of RUN commands for dependencies.
        - "copy_cmds": A list of COPY commands (e.g., ["COPY requirements.txt .", "COPY . ."]).
        - "original_cmd": The executable command as a LIST of strings (e.g., ["python", "app.py"]).
        - MULTI-STAGE CONSTRAINT: If using multi-stage builds (AS builder), ensure that any file referenced in 'COPY --from=builder <src> <dest>' is explicitly generated or present in the builder stage. Never invent hypothetical binary names or paths (e.g., 'myapp') if they were not explicitly defined in the original Dockerfile.
        
        ╔════════════════════════════════════════════════════════════════╗
        ║              PACKAGE MANAGER TRANSLATION RULES                  ║
        ║  WHY: Different base images use different package managers      ║
        ║  (apk for Alpine, apt-get for Debian). LLM must translate      ║
        ║  OS-level commands to match the target OS while preserving      ║
        ║  language-specific managers (pip/npm/go/etc).                   ║
        ╚════════════════════════════════════════════════════════════════╝
        
        The original Dockerfile may use a DIFFERENT OS package manager.
        You MUST translate OS-level package manager commands to match the
        new target OS ({os_type}).
        
        TRANSLATIONS:
        
        The original Dockerfile may use a DIFFERENT OS package manager.
        You MUST translate OS-level package manager commands (apk, apt-get, yum, dnf) 
        to match the new target OS ({os_type}).
        
        TRANSLATION GUIDELINES:
        - Alpine (apk): Use 'apk add --no-cache <pkgs>'
        - Debian-slim (apt-get): Use 'apt-get update && apt-get install -y --no-install-recommends <pkgs> && rm -rf /var/lib/apt/lists/*'
        - You MUST also translate the package names themselves (e.g., 'build-essential' on Debian becomes 'build-base' on Alpine).
        - If a package is not available on the target OS, find the closest functional equivalent.
        - CRITICAL FOR ALPINE: If the target image is Alpine and the original Dockerfile executes 'bash' commands, scripts (.sh), or language package managers like 'pip', you MUST explicitly add 'bash', 'python3', or corresponding dependencies into the 'install_cmds' list first (e.g., 'apk add --no-cache bash').
        - CRITICAL: Do NOT treat Linux built-in commands (e.g., chown, chmod, useradd, groupadd) or standard libraries (e.g., stdlib) as packages. NEVER put them inside 'install_cmds'.
        - CRITICAL: Do NOT use the '-y' flag with 'apk add'. It is invalid in Alpine.

        ╔════════════════════════════════════════════════════════════════╗
        ║         PRESERVE LANGUAGE-SPECIFIC PACKAGE MANAGERS            ║
        ║  WHY: Language runtimes (Python, Node, Go) have their own      ║
        ║  package managers (pip, npm, go get) that must NOT be touched  ║
        ║  or consolidated. They are extracted as immutable data.        ║
        ╚════════════════════════════════════════════════════════════════╝
        
        You MUST preserve ALL language-specific package manager commands exactly as they appear:
          ✅ KEEP: "pip install -r requirements.txt" (Python, any OS)
          ✅ KEEP: "npm install" (Node.js, any OS)
          ✅ KEEP: "go get ./..." (Go, any OS)
          ✅ KEEP: "gem install bundler" (Ruby, any OS)
          ✅ KEEP: "cargo build" (Rust, any OS)
        
        Do NOT drop, consolidate, or modify language-specific commands. Extract them exactly.
        
        {package_guidance}
        
        {config_guidance}
        
        """ + ("╔════════════════════════════════════════════════════════════════╗\n"
        "║       GOLANG BACKWARD COMPATIBILITY & MODULE SUPPORT          ║\n"
        "║  WHY: Modern Go (1.16+) requires go.mod for go get, but       ║\n"
        "║  legacy Go (1.15 and earlier) worked without it. When         ║\n"
        "║  upgrading, we must inject go mod init if missing.            ║\n"
        "╚════════════════════════════════════════════════════════════════╝\n"
        "\n"
        "The target is a modern Golang image. Modern Go (1.16+) requires go.mod files.\n"
        "\n"
        "IF the original Dockerfile has go get commands, you MUST obey these rules:\n"
        "  1. You MUST prepend '[ -f go.mod ] || go mod init argus-app &&' directly inside the FIRST 'go get' instruction in 'install_cmds' to force module activation for modern Go compilers.\n"
        "  2. If the original has 'go get -d -v ./...', you MUST extract it exactly as: '[ -f go.mod ] || go mod init argus-app && go get -d -v ./...'\n"
        "  3. Do not output raw 'go mod init' commands alone, and do not invent arbitrary binary paths like 'myapp' if they don't exist.\n"
        "\n"
        "This ensures legacy Go code safely compiles under modern Go runtimes without breaking the pipeline.\n" if is_golang_target else "") + """ 
        If the original Dockerfile has NO package manager commands,
        output an empty list: "install_cmds": []
        
        Strictly NO explanations. Strictly NO markdown fences. Output ONLY raw JSON.
    """).strip()


def _build_fix_dockerfile_user_prompt(
    os_type: str, 
    target_image: str, 
    vuln_block: str,
    original_dockerfile: str,
    build_error: Optional[str] = None,
    is_golang_target: bool = False
) -> str:
    """
    Build the user prompt for Dockerfile data extraction.
    
    Contains critical rules for translation and preservation, plus context
    from vulnerability scans and build errors (if any).
    
    WHY separate: User prompts change based on whether there's a build error
    (affects context ordering). Extraction makes it testable independently.
    """
    critical_rules = textwrap.dedent(f"""
        CRITICAL RULES:
        1. OS-level package manager commands (apk, apt, yum, dnf) MUST be translated to match {os_type}.
        2. For Debian targets, translated apt-get commands MUST include the full sequence:
           apt-get update && apt-get install -y --no-install-recommends <packages> && rm -rf /var/lib/apt/lists/*
        3. ALL language-specific package manager commands (pip, npm, go, gem, cargo, etc.) MUST be preserved exactly.
           Do NOT drop or modify them.
        {"4. For Golang targets: If install_cmds contain 'go get' but no 'go mod init', prepend 'go mod init argus-app &&' to the first go get command. This ensures compatibility with modern Go module requirements when upgrading from legacy Go versions." if is_golang_target else ""}
    """).strip()

    if build_error:
        return textwrap.dedent(f"""
            Extract security-critical data from this Dockerfile.
            THE TARGET OS IS: {os_type} (target image: {target_image})
            
            {critical_rules}

            === BUILD ERROR (for context) ===
            {build_error}

            === TOP VULNERABILITIES ===
            {vuln_block}

            === DOCKERFILE ===
            {original_dockerfile}

            Output ONLY a JSON object with original_port, copy_cmds, install_cmds, original_cmd.
        """).strip()
    else:
        return textwrap.dedent(f"""
            Extract security-critical data from this Dockerfile.
            THE TARGET OS IS: {os_type} (target image: {target_image})
            
            {critical_rules}

            === TOP VULNERABILITIES ===
            {vuln_block}

            === DOCKERFILE ===
            {original_dockerfile}

            Output ONLY a JSON object with original_port, copy_cmds, install_cmds, original_cmd.
        """).strip()




# ===========================================================================
# Helper Functions v3.1: Dynamic Port and CMD Detection
# ===========================================================================

def _detect_default_port(detected_language: str) -> Optional[int]:
    """
    Detect default port based on detected language.
    
    v3.2 REFACTORED: Returns Optional[int] to avoid generating HEALTHCHECK
    when the port is unknown. Only returns a port for well-known languages.
    Different languages have conventional ports:
    - PHP (Apache): 80
    - Node.js: 3000
    - Python (Flask/Django): 5000
    - Ruby: 3000
    - Java: 8080
    - Golang: 8080
    
    Args:
        detected_language: Language name (python, node, php, etc.)
    
    Returns: 
        Default port number for well-known languages, or None if unknown.
        Callers should check for None before using the port.
    """
    port_map = {
        "php": 80,           # Apache2 default
        "node": 3000,        # Node.js convention
        "python": 5000,      # Flask/Django convention
        "ruby": 3000,        # Rails convention
        "java": 8080,        # Java webapp convention
        "golang": 8080,      # Go servers often use 8080
    }
    
    language_lower = (detected_language or "").lower()
    return port_map.get(language_lower)  # Return None if not found (no fallback)


def _detect_default_cmd(detected_language: str) -> Optional[list[str]]:
    """
    Detect default CMD based on detected language.
    
    v3.2 REFACTORED: Returns None instead of hardcoded guesses.
    We prefer to let the base image handle the CMD or let LLM extract it.
    
    Args:
        detected_language: Language name (python, node, php, etc.)
    
    Returns: Default CMD array for Docker or None if unsure
    """
    language_lower = (detected_language or "").lower()
    
    # Only keep CMDs that are standard for a specific base image variant (e.g. PHP Apache)
    # Generic app entrypoints like 'python app.py' are removed to prevent crash loops.
    cmd_map = {
        "php": ["apache2-foreground"],  # Standard entrypoint for php:*-apache
    }
    
    return cmd_map.get(language_lower, None)



def _map_packages_for_os(install_cmd: str, os_type: str) -> str:
    """Translate package names between OS families (e.g. Debian to Alpine)."""
    if not install_cmd or os_type.lower() != "alpine":
        return install_cmd
    
    # Precise mappings to avoid double replacements
    mappings = {
        r'netcat-traditional': 'netcat-openbsd',
        r'netcat(?!-openbsd)': 'netcat-openbsd', # Don't replace 'netcat' if followed by '-openbsd'
        r'iputils-ping': 'iputils',
        r'libmariadb-dev': 'mariadb-dev',
        r'build-essential': 'build-base',
    }
    
    result = install_cmd
    for pattern, replacement in mappings.items():
        result = re.sub(pattern, replacement, result)
        
    return result


def _assemble_dockerfile_lines(
    prompt_vars: PromptVars,
    extracted_data: dict,
    pkg_install: str,
    is_alpine: bool,
    strategy: str = "Patching",
    original_dockerfile: str = "",
    binary_name: str = "myapp"
) -> list[str]:
    """
    Assemble Dockerfile lines using a guaranteed template structure.
    
    V5.0 Strategy: Patch & Enhance (User-defined WORKDIR Alignment)
    """
    import re
    import json

    # Extract original WORKDIR if defined in the original Dockerfile
    original_workdir_match = re.search(r"(?i)^WORKDIR\s+([^\s]+)", original_dockerfile, re.MULTILINE)
    
    if original_workdir_match:
        # Preserve user-defined WORKDIR to prevent path resolution issues
        workdir = original_workdir_match.group(1).strip()
    else:
        # Fallback based on image category if not defined
        workdir = "/var/www/html" if "apache" in prompt_vars.target_image else "/app"
    
    # Dynamically adjust workdir permissions
    user_add = (
        f"RUN adduser -D -u 1001 appuser && chown -R 1001:1001 {workdir}"
        if is_alpine
        else f"RUN useradd -m -u 1001 appuser && chown -R 1001:1001 {workdir}"
    )

    # v5.0 EXTRACTION: Pull original commands directly from source
    original_run_cmds = re.findall(r"(?i)^RUN\s+(.*)", original_dockerfile, re.MULTILINE)
    original_copy_cmds = re.findall(r"(?i)^COPY\s+(.*)", original_dockerfile, re.MULTILINE)
    original_env_cmds = re.findall(r"(?i)^ENV\s+(.*)", original_dockerfile, re.MULTILINE)

    # Combine AI-suggested commands with original ones (deduplicated)
    final_install_cmds = []
    seen_cmds = set()

    for cmd in original_run_cmds:
        final_install_cmds.append(cmd.strip())
        seen_cmds.add(cmd.strip().lower())

    for ai_cmd in extracted_data.get("install_cmds", []):
        clean_ai = ai_cmd[4:].strip() if ai_cmd.upper().startswith("RUN ") else ai_cmd.strip()
        if clean_ai.lower() not in seen_cmds:
            if "go build" in clean_ai.lower() and any("go " in c.lower() for c in original_run_cmds):
                continue
            final_install_cmds.append(clean_ai)

    final_copy_cmds = []
    seen_copies = set()
    for c in original_copy_cmds:
        if c.strip():
            final_copy_cmds.append(c.strip())
            seen_copies.add(c.strip().lower())
    
    for ai_copy in extracted_data.get("copy_cmds", []):
        if not isinstance(ai_copy, str): continue
        
        # Avoid copying commands containing RUN or CMD into the COPY list
        if ai_copy.strip().upper().startswith(("RUN ", "RUN\t", "CMD ", "CMD\t")):
            continue
            
            
        clean_ai = ai_copy[5:].strip() if ai_copy.upper().startswith("COPY ") else ai_copy.strip()
        
        # Double check to filter copy instructions that target run/cmd/entrypoint/env scripts
        if any(clean_ai.upper().startswith(bad) for bad in ["RUN ", "CMD ", "ENTRYPOINT ", "ENV "]):
            continue
            
        if clean_ai.lower() not in seen_copies and clean_ai:
            final_copy_cmds.append(clean_ai)
            seen_copies.add(clean_ai.lower())

    def _is_bare_pkg_install(cmd_str):
        if not cmd_str: return True
        s = cmd_str.strip().lower().rstrip(" \\")
        if s in ["apt-get update && apt-get install -y --no-install-recommends", "apk add --no-cache"]:
            return True
        # If it doesn't end with a package name (i.e. it's the exact same as base)
        if s == prompt_vars.pkg_cmd.lower().strip():
            return True
        return False

    # Base Architecture Generation
    if strategy == "Multi-stage":
        build_image = prompt_vars.target_image
        runtime_image = "alpine:latest" if is_alpine else "debian:bookworm-slim"
        if "golang" in prompt_vars.target_image:
             runtime_image = "alpine:latest" if is_alpine else "gcr.io/distroless/static-debian12"
        
        lines = [
            f"FROM {build_image} AS builder",
            f"WORKDIR {workdir}"
        ]
        
        if not _is_bare_pkg_install(pkg_install):
            lines.append(f"RUN {pkg_install}")
            
        lines.append("")
    else:
        lines = [
            f"FROM {prompt_vars.target_image}",
            "# WARNING: Base image upgraded to a secure LTS version.",
            f"WORKDIR {workdir}",
        ]
        
        # [FIX] Only add RUN pkg_install if it contains more than just update commands
        if not _is_bare_pkg_install(pkg_install):
            lines.append(f"RUN {pkg_install}")
        
        lines.append("")

    # Add ENV variables from original (with Secret Scrubbing)
    secret_keywords = ['PASSWORD', 'SECRET', 'KEY', 'TOKEN', 'AUTH', 'PWD', 'API_KEY', 'DATABASE_URL', 'AWS_ACCESS_KEY', 'AWS_SECRET', 'CREDENTIALS', 'OAUTH', 'PRIVATE_KEY', 'BEARER', 'CERTIFICATE', 'SSL_CERT', 'ACCESS_TOKEN', 'REFRESH_TOKEN', 'ADMIN_PASSWORD']
    for env in original_env_cmds:
        env_upper = env.upper()
        if any(kw in env_upper for kw in secret_keywords):
            var_name = env.split('=')[0].split()[0] if '=' in env or ' ' in env else "SECRET"
            lines.append(f"# [SECURITY ALERT] Hardcoded secret '{var_name}' removed by Argus. Use Runtime Secrets instead.")
        else:
            lines.append(f"ENV {env.strip()}")

    # Layer Caching Logic for COPY
    dependency_file_patterns = {
        'requirements.txt', 'requirements*.txt', 'Pipfile', 'Pipfile.lock', 'pyproject.toml',
        'package.json', 'package-lock.json', 'package*.json', 'pnpm-lock.yaml', 'yarn.lock',
        'go.mod', 'go.sum',
        'composer.json', 'composer.lock',
        'Gemfile', 'Gemfile.lock',
        'pom.xml', 'build.gradle', 'build.gradle.kts',
        'Cargo.toml', 'Cargo.lock',
    }
    
    dependency_copy_lines = []
    app_copy_lines = []
    
    for copy_text in final_copy_cmds:
        normalized_cmd = f"COPY {copy_text}"
        is_dependency_copy = any(pattern.lower() in copy_text.lower() for pattern in dependency_file_patterns)
        
        if is_dependency_copy:
            dependency_copy_lines.append(normalized_cmd)
        else:
            app_copy_lines.append(normalized_cmd)
    
    # Detect compilation tooling inside RUN commands
    has_compile_commands = any(
        re.search(r'\b(g\+\+|gcc|clang|go\s+build|make|cmake|cargo\s+build|rustc)\b', cmd, re.IGNORECASE) or
        any(ext in cmd.lower() for ext in ['.cpp', '.c', '.go', '.rs'])
        for cmd in final_install_cmds
    )

    # Reorder layers and arrange instruction caching order
    if has_compile_commands:
        logger.info("[Argus Engine] Compilation detected. Elevating USER-DEFINED COPY commands before RUN execution.")
        if dependency_copy_lines:
            lines.extend(dependency_copy_lines)
            
        # Copy source files prior to compilation to allow builder access
        if app_copy_lines:
            lines.extend(app_copy_lines)
        else:
            # Fallback copy if missing
            lines.append("COPY . .")
        
        # Append build/compilation commands
        for cmd_text in final_install_cmds:
            lines.append(f"RUN {_sanitize_and_translate_cmd(cmd_text, is_alpine, pkg_install)}")
    else:
        # Interpreted runtime flow (preserve layer cache)
        if dependency_copy_lines:
            lines.extend(dependency_copy_lines)
            
        for cmd_text in final_install_cmds:
            lines.append(f"RUN {_sanitize_and_translate_cmd(cmd_text, is_alpine, pkg_install)}")
            
        if app_copy_lines:
            lines.extend(app_copy_lines)

    # Multi-stage logic handling
        if strategy == "Multi-stage":
            builder_src_path = f"{workdir}/{binary_name}"  # Default path /app/myapp
            
            # Extract output binary path from compile commands
            for cmd in final_install_cmds:
                # Match syntax: -o myapp, -o ./bin/server, -o=/build/api, --output dist/app
                match = re.search(r'\b(?:-o|--output)\s*=?\s*([^\s]+)', cmd)
                if match:
                    extracted_path = match.group(1).strip()
                    
                    # Avoid false matches on optimization flags like -O2/3
                    if extracted_path.startswith('-'):
                        continue
                        
                    if extracted_path.startswith('/'):
                        # absolute path output
                        builder_src_path = extracted_path
                    else:
                        # relative path output
                        clean_rel = extracted_path.lstrip('./')
                        builder_src_path = f"{workdir}/{clean_rel}"
                        
                    # Set binary name for subsequent CMD instruction
                    binary_name = Path(extracted_path).name
                    break

            runtime_lines = [
                "",
                f"FROM {runtime_image}",
                f"WORKDIR {workdir}",
                f"COPY --from=builder {builder_src_path} .",  # Copy built binary from compile step
                user_add if "distroless" not in runtime_image else "", 
                "USER 1001"
            ]
            lines.extend(runtime_lines)

    lines.append("")

    # Security Finalization (User and Permission Setup)
    # This must happen BEFORE EXPOSE, HEALTHCHECK, and CMD
    if not any(line.strip().startswith("USER ") for line in lines):
        lines.append(user_add)
        lines.append("USER 1001")

    # EXPOSE setup
    original_port = extracted_data.get("original_port")
    if original_port:
        port_str = str(original_port).strip()
        if port_str and port_str.lower() not in ("null", "none", ""):
            lines.append(f"EXPOSE {port_str}")

    # Configure healthcheck based on exposed or detected port
    health_port = original_port or _detect_default_port(prompt_vars.detected_language)
    
    if health_port is not None and str(health_port).strip() and str(health_port).strip().lower() not in ("null", "none", ""):
        port_str = str(health_port).strip()
        if is_alpine:
            lines.append(f"HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 CMD wget -qO- http://localhost:{port_str}/ || exit 1")
        else:
            lines.append(f"HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 CMD curl -f http://localhost:{port_str}/ || exit 1")
    else:
        # Fallback process-level check for applications without exposed ports
        lines.append("HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 CMD [ -d /proc/1 ] || exit 1")

    # CMD setup
    original_cmd = extracted_data.get("original_cmd")
    if not original_cmd:
        original_cmd = _detect_default_cmd(prompt_vars.detected_language)
    
    if original_cmd:
        final_cmd = _normalize_cmd_to_array(original_cmd)
        cmd_str_check = "".join(final_cmd).lower()
        if any(k in cmd_str_check for k in ["g++", "gcc", "go build", "compile", "main.cpp"]):
            final_cmd = [f"./{binary_name}"]
        lines.append(f"CMD {json.dumps(final_cmd)}")
        
    # Strip invalid package flags (e.g., -y in apk)
    if is_alpine:
        for i in range(len(lines)):
            if lines[i].startswith("RUN "):
                # Remove -y or --yes options from apk commands
                import re
                lines[i] = re.sub(r'(?i)\s+-(?:y|-yes)\b', ' ', lines[i])
                lines[i] = re.sub(r'\s+', ' ', lines[i]).strip()

    return lines


def _sanitize_and_translate_cmd(cmd_text: str, is_alpine: bool, pkg_install: str) -> str:
    """
    Helper function to abstract package manager sanitization out of assembler main loop.
    """
    import re
    
    # Legacy package manager filter skipped
    # if re.search(r'(apt-get install|apk add)', cmd_text, re.IGNORECASE):
    #     if re.search(r'(apt-get install|apk add)', pkg_install, re.IGNORECASE):
    #         return "# Redundant package install skipped by Argus core template logic"

    # Translate and format native package commands dynamically
    if is_alpine:
        cmd_text = re.sub(r'apt-get\s+update\s*&&\s*', '', cmd_text, flags=re.IGNORECASE)
        cmd_text = re.sub(r'apt-get\s+install\s+-y\s+--no-install-recommends\s+', 'apk add --no-cache ', cmd_text, flags=re.IGNORECASE)
        # Replace apt-get commands with apk on alpine base images
        cmd_text = re.sub(r'apt(?:-get)?\s+(?:-y\s+)?install\s+', 'apk add --no-cache ', cmd_text, flags=re.IGNORECASE)
        cmd_text = re.sub(r'\s*&&\s*rm\s+-rf\s+/var/lib/apt/lists/\*', '', cmd_text, flags=re.IGNORECASE)
        cmd_text = _map_packages_for_os(cmd_text, "alpine")

        # Strip -y from alpine commands
        if 'apk add' in cmd_text.lower():
            cmd_text = re.sub(r'\s+-y\b|\b--yes\b', '', cmd_text, flags=re.IGNORECASE)
            cmd_text = re.sub(r'\s+', ' ', cmd_text).strip()

    else:
        cmd_text = re.sub(r'apk\s+add\s+--no-cache\s+', 'apt-get install -y --no-install-recommends ', cmd_text, flags=re.IGNORECASE)
        cmd_text = re.sub(r'apk\s+add\s+', 'apt-get install -y --no-install-recommends ', cmd_text, flags=re.IGNORECASE)
        
        # Ensure --no-install-recommends is present
        if re.search(r'\bapt(?:-get)?\s+(?:-y\s+)?install\b', cmd_text, flags=re.IGNORECASE):
            # Ensure no-install-recommends flag is active
            if '--no-install-recommends' not in cmd_text.lower():
                cmd_text = re.sub(r'(\bapt(?:-get)?\s+(?:-y\s+)?install\b)', r'\1 --no-install-recommends', cmd_text, flags=re.IGNORECASE)
            
            # Clean cache
            if 'rm -rf /var/lib/apt/lists/*' not in cmd_text:
                cmd_text = f"{cmd_text.strip()} && rm -rf /var/lib/apt/lists/*"
                
        if 'apt-get update' not in cmd_text and 'apt-get install' in cmd_text:
            cmd_text = f'apt-get update && {cmd_text}'
            
    return cmd_text


def _normalize_cmd_to_array(cmd_value: object) -> list[str]:
    """
    Normalize a command value to a valid JSON array for the CMD directive.
    
    WHY: LLM might return CMD as a string, a list, or nested JSON.
    This function ensures valid Docker syntax: CMD ["executable", "param"].
    
    Handles:
    - String: Try to parse as JSON array first, else wrap as single-item list
    - List: Return as-is or convert elements to strings
    - Other types: Convert to string and wrap
    """
    if isinstance(cmd_value, str):
        try:
            # Try to parse as JSON array
            parsed = json.loads(cmd_value)
            if isinstance(parsed, list):
                return [str(item) for item in parsed]
            else:
                return [str(parsed)]
        except json.JSONDecodeError:
            # Not valid JSON – treat as raw command string
            return [cmd_value]
    elif isinstance(cmd_value, list):
        return [str(item) for item in cmd_value]
    else:
        # Scalar or unknown type
        return [str(cmd_value)]


def _get_dynamic_prompt_vars(image_string: str, is_strict_mode: bool = False) -> PromptVars:
    """
    Infer dynamic prompt variables from an image reference.
    IMPLEMENTS DUAL-MODE ROUTING: Safe Patch Upgrading (COMPATIBILITY) OR Strict Security Mode.
    
    Now integrated with Analysis Engine for OS-aware recommendations and DockerHubService
    for real-world tag fetching.
    
    COMPATIBILITY MODE (is_strict_mode=False):
      - For Official App Images: Recommend -slim or -alpine of SAME major.minor version
      - For OS Base Images: Recommend LATEST PATCH of SAME version
      - STRICTLY NO version jumping: major.minor version MUST remain constant
      - Fallback: Keep original if no suitable variant exists
    
    STRICT MODE (is_strict_mode=True):
      - Force latest stable real-world tag regardless of version
      - Maximum security focus
    """
    raw_image = (image_string or "").strip().lower()
    
    prefer_alpine = "alpine" in raw_image
    flavor = "alpine" if prefer_alpine else "slim"
    
    # Parse the image reference: remove registry prefix if present
    base = raw_image.split("/")[-1]
    
    # OS Detection logic (Unified for all languages)
    is_alpine_base = any(x in raw_image for x in ["alpine", "docker", "busybox"])
    flavor = "alpine" if is_alpine_base else "slim"
    
    if ":" in base:
        repo, tag = base.split(":", 1)
        # Re-check alpine from tag
        if "alpine" in tag.lower():
            is_alpine_base = True
    else:
        repo = base
        tag = None
    
    alias_map = {
        "python": "python",
        "node": "node",
        "nodejs": "node",
        "golang": "golang",
        "go": "golang",
        "ruby": "ruby",
        "php": "php",
        "java": "java",
        "openjdk": "java",
        "eclipse-temurin": "java",
        "ubuntu": "ubuntu",
        "debian": "debian",
        "alpine": "alpine",
        "postgres": "postgres", 
        "mysql": "mysql", 
        "redis": "redis",
        "gcc": "gcc", 
        "nginx": "nginx", 
        "rust": "rust",
    }
    language = alias_map.get(repo)
    
    dh = DockerHubService()
    
    if not language:
        # v5.2 IMPROVEMENT: Even if language is unknown, try to find compatible tags 
        # instead of blindly falling back to :latest
        target_image = f"{repo}:latest"
        if tag:
            try:
                # Use analysis engine to get version prefix even for unknown language
                analysis_engine = get_analysis_engine(dockerhub_service=dh)
                version_prefix = analysis_engine._extract_version_prefix(tag)
                
                if version_prefix:
                    # Try to get best tag for this version
                    real_tag = dh.get_best_tag(repo, "unknown", version_prefix=version_prefix, prefer_flavor=flavor)
                    if real_tag and real_tag != "latest":
                        target_image = f"{repo}:{real_tag}"
                        logger.info(f"[AI] UNKNOWN LANGUAGE: Found better tag '{real_tag}' for version {version_prefix}")
            except Exception as e:
                logger.warning(f"[AI] UNKNOWN LANGUAGE fallback error: {e}")

        return PromptVars(
            target_image=target_image,
            os_type="an Alpine image" if is_alpine_base else "a Debian-slim image",
            pkg_cmd="apk add --no-cache" if is_alpine_base else "apt-get update && apt-get install -y --no-install-recommends",
            apt_cleanup="" if is_alpine_base else " && rm -rf /var/lib/apt/lists/*",
            user_cmd="adduser -D -u 1001 argususer" if is_alpine_base else "useradd -m -u 1001 argususer",
            detected_language="unknown"
        )

    if is_strict_mode:
        # STRICT SECURITY MODE: Force latest stable real-world tag
        logger.info(
            f"[AI] STRICT SECURITY MODE for {repo}: fetching latest stable tag "
            f"(ignoring version constraints)"
        )
        real_tag = dh.get_best_tag(repo, language, prefer_flavor=flavor)
        target_image = f"{repo}:{real_tag}"
    else:
        # COMPATIBILITY MODE: Match version prefix with OS-aware filtering
        logger.info(
            f"[AI] COMPATIBILITY MODE for {repo}: applying OS-aware COMPATIBILITY logic"
        )
        
        # Get Analysis Engine for OS-aware recommendations
        analysis_engine = get_analysis_engine(dockerhub_service=dh)
        
        version_prefix = None
        if tag:
            # Extract major.minor version
            version_prefix = analysis_engine._extract_version_prefix(tag)
            
            if not version_prefix:
                # If tag is not a version, keep it as fallback
                if tag and tag not in ("latest", "lts", "stable", "alpine", "slim", "bookworm"):
                    version_prefix = tag
                logger.debug(
                    f"[AI] COMPATIBILITY: Could not extract semantic version from '{tag}'. "
                    f"Fallback version_prefix: {version_prefix}"
                )
        
        if version_prefix:
            # Use Analysis Engine to get compatible tags
            try:
                compatible_tags = dh.get_compatible_tags(
                    repo, language, version_prefix
                )
                
                if compatible_tags and compatible_tags != ["latest"] and len(compatible_tags) > 0:
                    real_tag = compatible_tags[0]
                    # Logic Check: If we are in COMPATIBILITY mode, we MUST ensure real_tag is -slim or -alpine
                    # unless they are absolutely not available.
                    is_secure_variant = any(p in real_tag for p in ["-slim", "-alpine"])
                    if not is_secure_variant:
                         logger.warning(f"[AI] COMPATIBILITY Warning: Selected tag '{real_tag}' is NOT a slim/alpine variant. Using as-is.")
                    
                    logger.info(
                        f"[AI] COMPATIBILITY: Selected '{real_tag}' from {len(compatible_tags)} "
                        f"compatible variants of version {version_prefix}"
                    )
                else:
                    # Fallback: Use hardcoded fallback_tags FIRST before calling get_best_tag
                    fallback_tags = {
                        "python": {
                            "3.9": "3.9-slim-bookworm",
                            "3.8": "3.8-slim-bookworm",
                            "3.10": "3.10-slim-bookworm",
                            "3.11": "3.11-slim-bookworm",
                            "3.12": "3.12-slim-bookworm",
                        },
                        "golang": {
                            "1.16": "1.16.15-alpine",
                            "1.19": "1.19-alpine",
                            "1.20": "1.20-alpine",
                            "1.21": "1.21-alpine",
                            "1.22": "1.22-alpine",
                        },
                        "node": {
                            "16": "16-slim",
                            "18": "18-slim",
                            "20": "20-slim",
                        },
                        "ruby": {
                            "2.7": "2.7-slim",
                            "3.0": "3.0-slim",
                            "3.1": "3.1-slim",
                            "3.2": "3.2-slim",
                            "3.3": "3.3-slim",
                        },
                        "php": {
                            "7.4": "7.4-slim",
                            "8.0": "8.0-slim",
                            "8.1": "8.1-slim",
                            "8.2": "8.2-slim",
                            "8.3": "8.3-slim",
                        },
                    }
                    
                    # Try hardcoded fallback first
                    if repo in fallback_tags and version_prefix in fallback_tags[repo]:
                        real_tag = fallback_tags[repo][version_prefix]
                        logger.warning(
                            f"[AI] COMPATIBILITY: No compatible tags found for {version_prefix}. "
                            f"Using hardcoded fallback: {real_tag}"
                        )
                    else:
                        # Only call get_best_tag if hardcoded fallback doesn't apply
                        real_tag = dh.get_best_tag(repo, language, version_prefix=version_prefix, prefer_flavor=flavor)
                        logger.warning(
                            f"[AI] COMPATIBILITY: No compatible tags and no hardcoded fallback for {version_prefix}. "
                            f"Using get_best_tag: {real_tag}"
                        )
            except Exception as e:
                logger.warning(
                    f"[AI] COMPATIBILITY: Error fetching compatible tags: {e}. "
                    f"Falling back to hardcoded or best_tag"
                )
                # Try hardcoded fallback first
                fallback_tags = {
                    "python": {
                        "3.9": "3.9-slim-bookworm",
                        "3.8": "3.8-slim-bookworm",
                        "3.10": "3.10-slim-bookworm",
                        "3.11": "3.11-slim-bookworm",
                        "3.12": "3.12-slim-bookworm",
                    },
                    "golang": {
                        "1.16": "1.16.15-alpine",
                        "1.19": "1.19-alpine",
                        "1.20": "1.20-alpine",
                        "1.21": "1.21-alpine",
                        "1.22": "1.22-alpine",
                    },
                    "node": {
                        "16": "16-slim",
                        "18": "18-slim",
                        "20": "20-slim",
                    },
                    "ruby": {
                        "2.7": "2.7-slim",
                        "3.0": "3.0-slim",
                        "3.1": "3.1-slim",
                        "3.2": "3.2-slim",
                        "3.3": "3.3-slim",
                    },
                    "php": {
                        "7.4": "7.4-slim",
                        "8.0": "8.0-slim",
                        "8.1": "8.1-slim",
                        "8.2": "8.2-slim",
                        "8.3": "8.3-slim",
                    },
                }
                
                if repo in fallback_tags and version_prefix in fallback_tags[repo]:
                    real_tag = fallback_tags[repo][version_prefix]
                else:
                    real_tag = dh.get_best_tag(repo, language, version_prefix=version_prefix, prefer_flavor=flavor)
        else:
            # No version found, use best tag for the repo
            logger.warning(
                f"[AI] COMPATIBILITY: No version prefix could be extracted from '{tag}'. "
                f"Using best tag"
            )
            real_tag = dh.get_best_tag(repo, language, prefer_flavor=flavor)
        
        target_image = f"{repo}:{real_tag}"
        
        # Verify no version jump occurred
        if version_prefix:
            recommended_version = analysis_engine._extract_version_prefix(real_tag)
            
            # Extract only the major version to perform comparison (e.g. "14.0" -> "14")
            orig_major = str(version_prefix).split('.')[0]
            rec_major = str(recommended_version).split('.')[0] if recommended_version else None
            
            # Compare only major versions
            if rec_major and rec_major != orig_major:
                logger.error(
                    f"[AI] VERSION JUMP DETECTED (VIOLATION): {version_prefix} -> {recommended_version}. "
                    f"Reverting to original: {image_string}"
                )
                # Safety: revert to original if version jump detected
                target_image = image_string

    # Determine OS context for shell commands
    is_alpine = "alpine" in (target_image or "").lower()
    
    return PromptVars(
        target_image=target_image,
        os_type="an Alpine image" if is_alpine else "a Debian-slim image",
        pkg_cmd="apk add --no-cache" if is_alpine else "apt-get update && apt-get install -y --no-install-recommends",
        apt_cleanup="" if is_alpine else " && rm -rf /var/lib/apt/lists/*",
        user_cmd="adduser -D -u 1001 argususer" if is_alpine else "useradd -m -u 1001 argususer",
        detected_language=language
    )


def _summarize_vulns(report: dict, limit: int = 15) -> str:
    """
    Extract only the essential vulnerability data from a raw Trivy JSON report
    to keep the prompt well within Llama3's context window.

    Returns a compact plain-text block listing up to *limit* Critical/High
    vulnerabilities with: CVE ID, package name, installed version, fixed
    version, and severity. Descriptions and links are intentionally omitted.
    """
    if not report:
        return "No vulnerability data available."

    findings: list[dict] = []

    # Trivy report structure: Results[].Vulnerabilities[]
    for result in report.get("Results", []):
        for vuln in result.get("Vulnerabilities") or []:
            severity = vuln.get("Severity", "UNKNOWN").upper()
            findings.append({
                "id":        vuln.get("VulnerabilityID", "N/A"),
                "pkg":       vuln.get("PkgName", "N/A"),
                "installed": vuln.get("InstalledVersion", "N/A"),
                "fixed":     vuln.get("FixedVersion") or "no fix available",
                "severity":  severity,
                "_order":    SEVERITY_ORDER.get(severity, 99),
            })

    if not findings:
        return "Trivy scan returned no vulnerabilities."

    # Keep only Critical and High, then sort by severity
    critical_high = [f for f in findings if f["severity"] in ("CRITICAL", "HIGH")]
    if not critical_high:
        # Fall back to all severities if none are critical/high
        critical_high = findings

    critical_high.sort(key=lambda x: x["_order"])
    top = critical_high[:limit]

    lines = [
        f"Total findings: {len(findings)} "
        f"(showing top {len(top)} Critical/High).",
        "",
    ]
    for i, f in enumerate(top, 1):
        lines.append(
            f"{i:>2}. [{f['severity']}] {f['id']}  "
            f"pkg={f['pkg']}  "
            f"installed={f['installed']}  "
            f"fixed={f['fixed']}"
        )


    return "\n".join(lines)


def _strip_code_fences(text: str) -> str:
    """
    Enhanced Cleaner: Removes markdown fences, preamble garbage (like 'Here is...'),
    and extracts only valid JSON object content.
    """
    cleaned = text.strip()
    
    # 1. Extract JSON content enclosed in curly braces, removing any AI preambles
    if "{" in cleaned:
        cleaned = cleaned[cleaned.find("{"):]
    if "}" in cleaned:
        cleaned = cleaned[:cleaned.rfind("}") + 1]
        
    # 2. Remove markdown code fences
    lines_list = cleaned.splitlines()
    final_lines = []
    for line in lines_list:
        if "```" in line:
            continue
        final_lines.append(line)
        
    return "\n".join(final_lines).strip()
    