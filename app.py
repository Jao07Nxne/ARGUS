"""
Container Guardian Platform
Main Flask controller + Waitress production server entry point.
"""

import os
import re
import time
import datetime
import uuid
import json
import logging
from pathlib import Path
from flask import (
    Flask,
    render_template,
    request,
    jsonify,
)
from werkzeug.utils import secure_filename
from rich.logging import RichHandler

from services.docker_service import DockerService
from services.ai_service import AIService
from services.scan_service import ScanService
from services.monitor_service import init_monitoring
from monitor_routes import create_monitor_blueprint
from db import init_db, save_job, get_job, list_jobs, delete_job, count_jobs, clear_all_jobs, delete_jobs_bulk

# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------

UPLOAD_FOLDER = Path(__file__).parent / "uploads"
UPLOAD_FOLDER.mkdir(exist_ok=True)
ALLOWED_EXTENSIONS = {"dockerfile", ""}  # also handle files named "Dockerfile"

# ---------------------------------------------------------------------------
# Persistent SQLite job store  (survives server restarts; no 4 KB cookie limit)
# ---------------------------------------------------------------------------

init_db()

# Configure Rich logging: no stream parameter when handlers are specified
logging.basicConfig(
    level=logging.DEBUG,
    format="%(message)s",
    handlers=[RichHandler(rich_tracebacks=True, show_time=True, show_level=True, markup=True)],
)
# Silence noisy third-party loggers so our messages stay readable
logging.getLogger("werkzeug").setLevel(logging.WARNING)
logging.getLogger("waitress").setLevel(logging.INFO)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("docker").setLevel(logging.WARNING)

logger = logging.getLogger("container_guardian")


def create_app() -> Flask:
    app = Flask(__name__)
    app.secret_key = os.environ.get("SECRET_KEY", os.urandom(32))
    app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
    app.config["MAX_CONTENT_LENGTH"] = 1 * 1024 * 1024  # 1 MB upload limit
    
    # Disable Jinja2 template caching
    app.config["TEMPLATES_AUTO_RELOAD"] = True
    app.jinja_env.cache = None

    docker_svc = DockerService()
    ai_svc = AIService()
    scan_svc = ScanService()

    # Initialize monitoring system and attach logging handlers
    init_monitoring(ai_svc, docker_svc, scan_svc)

    # Register monitor dashboard blueprint
    monitor_bp = create_monitor_blueprint(docker_svc, ai_svc, scan_svc)
    app.register_blueprint(monitor_bp)
    monitor_routes_found = [str(r.rule) for r in app.url_map.iter_rules() if 'monitor' in str(r.endpoint)]
    logger.info("[INIT] Monitor routes registered: %s", monitor_routes_found)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _allowed_file(filename: str) -> bool:
        name = filename.lower()
        return name == "dockerfile" or name.endswith(".dockerfile")

    def _save_upload(file) -> Path:
        original_name = secure_filename(file.filename) or "Dockerfile"
        unique_name = f"{uuid.uuid4().hex}_{original_name}"
        dest = UPLOAD_FOLDER / unique_name
        file.save(str(dest))
        return dest

    # ------------------------------------------------------------------
    # Pages
    # ------------------------------------------------------------------

    def _render_react_app():
        return render_template("react_index.html")

    @app.route("/assets/<path:filename>")
    def serve_assets(filename):
        from flask import send_from_directory
        return send_from_directory(os.path.join(app.root_path, "static", "assets"), filename)

    @app.route("/")
    def index():
        return _render_react_app()

    @app.route("/dashboard")
    def dashboard():
        return _render_react_app()

    @app.route("/report")
    def report():
        return _render_react_app()

    @app.route("/monitor")
    def monitor():
        return _render_react_app()

    @app.route("/history")
    def history():
        return _render_react_app()

    @app.route("/api/history-raw")
    def history_raw():
        page = request.args.get("page", 1, type=int)
        per_page = 50
        offset = (page - 1) * per_page
        
        jobs = list_jobs(limit=per_page, offset=offset)
        total_jobs = count_jobs()
        total_pages = (total_jobs + per_page - 1) // per_page
        
        return render_template(
            "history.html", 
            jobs=jobs, 
            current_page=page, 
            total_pages=total_pages,
            total_jobs=total_jobs
        )

    # ------------------------------------------------------------------
    # API - Mode A: Auto-Fixer
    # ------------------------------------------------------------------

    @app.route("/api/fix", methods=["POST"])
    def api_fix():
        """
        Accepts a multipart/form-data POST with a 'dockerfile' file field.
        Returns a streaming-friendly JSON job object.
        """
        start_time = time.time()

        if "dockerfile" not in request.files:
            return jsonify({"error": "No file part in request"}), 400

        uploaded_file = request.files["dockerfile"]
        if uploaded_file.filename == "":
            return jsonify({"error": "No file selected"}), 400

        saved_path = _save_upload(uploaded_file)
        dockerfile_content = saved_path.read_text(encoding="utf-8", errors="replace")

        # Extract selected model (defaults to None, which will use the service's default)
        selected_model = (request.form.get("selected_model") or "").strip() or None

        job_id = uuid.uuid4().hex
        logger.info("[Job %s] Mode A - Auto-Fixer started (model: %s)", job_id, selected_model or "default")

        try:
            # 1. Extract base image
            base_image = docker_svc.extract_base_image(dockerfile_content)
            if not base_image:
                return jsonify({"error": "Could not detect FROM instruction"}), 422

            # 2. Hybrid Trivy scan (Image + Dockerfile Config)
            # Image Scan
            raw_report = docker_svc.run_trivy_scan(base_image, job_id=job_id)
            vulnerability_summary = scan_svc.parse_report(raw_report)
            
            # S5-T1: Config Scan for the original Dockerfile
            raw_config = docker_svc.run_trivy_config_scan(saved_path, job_id=job_id)
            config_summary = scan_svc.parse_config_report(raw_config)

            # 3. AI rewrite loop (max attempts)
            # NOTE: Mode A has NO build context (only Dockerfile uploaded), so COPY/ADD will always fail.
            # Disable retry loop in Mode A to prevent LLM hallucination from error feedback.
            # Mode A will only do 1 attempt; failures are expected and acceptable.
            max_attempts = 1  # Mode A: only 1 attempt (no build context, no retries)
            
            fixed_dockerfile = None
            build_log = ""
            verified = False
            attempts = 0

            current_dockerfile = dockerfile_content
            last_error = None

            while attempts < max_attempts:
                attempts += 1
                logger.info("[Job %s] AI attempt %d/%d (Mode A - no build context)", job_id, attempts, max_attempts)

                fixed_dockerfile = ai_svc.fix_dockerfile(
                    original_dockerfile=current_dockerfile,
                    vulnerability_summary=vulnerability_summary,
                    build_error=None,  # NEVER send build errors in Mode A (no context)
                    job_id=job_id,
                    selected_model=selected_model,
                )

                # v3.5 FIX: Handle dual-generation dict response
                # Extract compatibility_mode for build verification
                if isinstance(fixed_dockerfile, dict):
                    dockerfile_for_build = fixed_dockerfile.get("compatibility_mode", "")
                    logger.info("[Job %s] Extracted compatibility_mode for build verification", job_id)
                else:
                    # Fallback for legacy string response (shouldn't happen, but safe)
                    dockerfile_for_build = fixed_dockerfile or ""

            fixed_dockerfile_compat = ""
            fixed_dockerfile_strict = ""
            if isinstance(fixed_dockerfile, dict):
                fixed_dockerfile_compat = fixed_dockerfile.get("compatibility_mode", "")
                fixed_dockerfile_strict = fixed_dockerfile.get("strict_security_mode", "")
                logger.info("[Job %s] Dual-generation extracted: compat and strict modes", job_id)
            else:
                # Fallback for legacy string response
                fixed_dockerfile_compat = fixed_dockerfile or ""
                fixed_dockerfile_strict = fixed_dockerfile or ""

            # v5.0 ENHANCEMENT: Enable Dual Padded Build Verification for Mode A
            logger.info("[Job %s] Running Dual Padded Build Verification for Mode A...", job_id)
            
            # 1. Verify Compatibility Mode
            build_ok_compat, build_log_compat = docker_svc.build_image(
                dockerfile_content=fixed_dockerfile_compat,
                tag=f"cgp-verify-a-compat-{job_id}",
                mode_b=True,
            )
            
            # 2. Verify Strict Mode
            build_ok_strict, build_log_strict = docker_svc.build_image(
                dockerfile_content=fixed_dockerfile_strict,
                tag=f"cgp-verify-a-strict-{job_id}",
                mode_b=True,
            )
            
            verified = build_ok_compat and build_ok_strict
            logger.info("[Job %s] Verification results: Compat=%s, Strict=%s", job_id, build_ok_compat, build_ok_strict)

            # 4. Re-scan the fixed image for Before vs After comparison
            # v3.6 DUAL-SCAN: Scan BOTH compatibility and strict security mode images
            fixed_scan_summary = None
            fixed_base_image = None
            compat_scan_summary = None
            compat_base_image = None
            strict_scan_summary = None
            strict_base_image = None

            # Extract base images from BOTH modes
            # Retrieve the last FROM instruction for multi-stage builds
            compat_from_matches = re.findall(r'(?i)^FROM\s+([^\s]+)', fixed_dockerfile_compat, re.MULTILINE)
            compat_base_image = compat_from_matches[-1] if compat_from_matches else None
            
            strict_from_matches = re.findall(r'(?i)^FROM\s+([^\s]+)', fixed_dockerfile_strict, re.MULTILINE)
            strict_base_image = strict_from_matches[-1] if strict_from_matches else None

            # Scan Compatibility Mode Image (v3.6 DUAL-SCAN)
            if compat_base_image:
                try:
                    logger.info(
                        "[Job %s] Scanning COMPATIBILITY mode image '%s' ...",
                        job_id, compat_base_image,
                    )
                    _compat_raw = docker_svc.run_trivy_scan(
                        compat_base_image, job_id=f"{job_id}_compat"
                    )
                    compat_scan_summary = scan_svc.parse_report(_compat_raw)
                    logger.info(
                        "[Job %s] Compatibility mode scan done - %d total vulns",
                        job_id, compat_scan_summary.get("total", 0),
                    )
                except Exception as _compat_exc:  # pylint: disable=broad-except
                    logger.warning(
                        "[Job %s] Compatibility mode scan failed (non-fatal): %s",
                        job_id, _compat_exc,
                    )
                    compat_scan_summary = None
            else:
                logger.warning("[Job %s] Could not extract base image from compatibility mode", job_id)

            # Scan Strict Security Mode Image (v3.6 DUAL-SCAN)
            if strict_base_image:
                try:
                    logger.info(
                        "[Job %s] Scanning STRICT SECURITY mode image '%s' ...",
                        job_id, strict_base_image,
                    )
                    _strict_raw = docker_svc.run_trivy_scan(
                        strict_base_image, job_id=f"{job_id}_strict"
                    )
                    strict_scan_summary = scan_svc.parse_report(_strict_raw)
                    logger.info(
                        "[Job %s] Strict security mode scan done - %d total vulns",
                        job_id, strict_scan_summary.get("total", 0),
                    )
                except Exception as _strict_exc:  # pylint: disable=broad-except
                    logger.warning(
                        "[Job %s] Strict security mode scan failed (non-fatal): %s",
                        job_id, _strict_exc,
                    )
                    strict_scan_summary = None
            else:
                logger.warning("[Job %s] Could not extract base image from strict security mode", job_id)

            # Retrieve the strategic response from the initial generation phase (100% Truthful)
            strategy_data = fixed_dockerfile.get("ai_analysis") if isinstance(fixed_dockerfile, dict) else {}

            # Use compatibility mode as default for legacy fixed_scan_summary (backward compat)
            fixed_scan_summary = compat_scan_summary
            fixed_base_image = compat_base_image

            # ========================================================================
            # S5-T4: REMEDIATION LOOP & VERIFICATION PHASE
            # ========================================================================
            # After AI generates fixes, verify the Dockerfile content (config scan)
            # to ensure the fixes actually resolve the issues.
            logger.info("[Job %s] *** S5-T4 VERIFICATION PHASE: Running config scan on fixed Dockerfile ***", job_id)
            
            verification_status = "skipped"
            config_issues_before = 0
            config_issues_after = 0
            config_issues_fixed = 0
            verification_details = None
            
            if fixed_dockerfile_compat:
                import tempfile as _tempfile_s5t4
                           # Initialize temp paths as None
                temp_fixed_path = None
                temp_orig_path = None
                
                try:
                    # --- Write fixed Dockerfile ---
                    tf = _tempfile_s5t4.NamedTemporaryFile(
                        mode="w", suffix=".dockerfile", delete=False, dir=UPLOAD_FOLDER
                    )
                    temp_fixed_path = tf.name
                    tf.write(fixed_dockerfile_compat)
                    tf.close() # Close file handle to let Docker daemon access it
                    
                    # --- Write original Dockerfile ---
                    to = _tempfile_s5t4.NamedTemporaryFile(
                        mode="w", suffix=".dockerfile", delete=False, dir=UPLOAD_FOLDER
                    )
                    temp_orig_path = to.name
                    to.write(dockerfile_content)
                    to.close()
                    
                    logger.info("[Job %s] [S5-T4] Scanning original Dockerfile for config issues (before fix)", job_id)
                    original_config_report = docker_svc.run_trivy_config_scan(temp_orig_path, job_id=f"{job_id}_orig_config")
                    original_config_summary = scan_svc.parse_config_report(original_config_report)
                    config_issues_before = original_config_summary.get("total_misconfigs", 0)
                    
                    logger.info("[Job %s] [S5-T4] Scanning fixed Dockerfile for config issues (after fix)", job_id)
                    fixed_config_report = docker_svc.run_trivy_config_scan(temp_fixed_path, job_id=f"{job_id}_fixed_config")
                    fixed_config_summary = scan_svc.parse_config_report(fixed_config_report)
                    config_issues_after = fixed_config_summary.get("total_misconfigs", 0)
                    
                    config_issues_fixed = max(0, config_issues_before - config_issues_after)
 
                    before_issues = original_config_summary.get("config_issues", [])
                    after_issues = fixed_config_summary.get("config_issues", [])
                    after_ids = {i["id"] for i in after_issues if isinstance(i, dict) and "id" in i}
 
                    resolved_issues_list = [
                        i for i in before_issues 
                        if isinstance(i, dict) and i.get("id") not in after_ids
                    ]
                    
                    if config_issues_before == 0:
                        verification_status = "no_issues_detected"
                    elif config_issues_fixed > 0:
                        verification_status = "partial_resolution" if config_issues_after > 0 else "complete_resolution"
                    else:
                        verification_status = "no_improvement"
                    
                    verification_details = {
                        "config_issues_before": config_issues_before,
                        "config_issues_after": config_issues_after,
                        "config_issues_fixed": config_issues_fixed,
                        "original_config_summary": original_config_summary,
                        "fixed_config_summary": fixed_config_summary,
                        "resolved_config_issues": resolved_issues_list,
                        "verification_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    }
                    
                except Exception as _verify_exc:
                    logger.warning("[Job %s] [S5-T4] Verification phase error (non-fatal): %s", job_id, _verify_exc)
                    verification_status = "error"
                    verification_details = {"error": str(_verify_exc)}
                    
                finally:
                    # Clean up temporary files on completion
                    if temp_fixed_path:
                        Path(temp_fixed_path).unlink(missing_ok=True)
                    if temp_orig_path:
                        Path(temp_orig_path).unlink(missing_ok=True)
            
            # ========================================================================
            # END S5-T4 VERIFICATION PHASE
            # ========================================================================

            result = {
                "job_id": job_id,
                "mode": "fix",
                "base_image": base_image,
                "original_dockerfile": dockerfile_content,
                "fixed_dockerfile_compat": fixed_dockerfile_compat,
                "fixed_dockerfile_strict": fixed_dockerfile_strict,
                "vulnerability_summary": vulnerability_summary,
                # v3.6 DUAL-SCAN: Return BOTH scan summaries for frontend comparison
                "compat_scan_summary": compat_scan_summary,
                "strict_scan_summary": strict_scan_summary,
                # Legacy fields (backward compat)
                "fixed_scan_summary": fixed_scan_summary,
                "fixed_base_image": fixed_base_image,
                "compat_base_image": compat_base_image,
                "strict_base_image": strict_base_image,
                "build_log": build_log_compat,
                "build_log_compat": build_log_compat,
                "build_log_strict": build_log_strict,
                "verified": verified,
                "verified_compat": build_ok_compat,
                "verified_strict": build_ok_strict,
                "attempts": attempts,
                # v3.7: AI model used for this job
                "ai_model": selected_model or "argus-llama (default)",
                "ai_analysis": strategy_data,
                # Deprecated: kept for backward compatibility
                "fixed_dockerfile": fixed_dockerfile_compat,
                # S5-T4: Remediation verification results
                "execution_time": round(time.time() - start_time, 2),
                "verification_status": verification_status,
                "config_issues_fixed": config_issues_fixed,
                "config_issues_before": config_issues_before,
                "config_issues_after": config_issues_after,
                "verification_details": verification_details,
            }

            # 5. Final low/medium vulnerability advisory (non-fatal)
            # v3.6 DUAL-SCAN: Generate tips for BOTH modes
            try:
                if compat_scan_summary:
                    logger.info("[Job %s] Generating zero-vuln tip for compatibility mode ...", job_id)
                    result["compat_zero_vuln_tip"] = ai_svc.generate_zero_vuln_tip(
                        compat_scan_summary,
                        job_id=f"{job_id}_compat_zero_tip",
                        selected_model=selected_model,
                    )
                else:
                    result["compat_zero_vuln_tip"] = (
                        "The compatibility mode scan was unavailable, so ARGUS could not explain "
                        "the remaining vulnerabilities for this version."
                    )
            except Exception as _tip_exc:  # pylint: disable=broad-except
                logger.warning("[Job %s] Compat zero-vuln tip failed (non-fatal): %s", job_id, _tip_exc)
                result["compat_zero_vuln_tip"] = None

            try:
                if strict_scan_summary:
                    logger.info("[Job %s] Generating zero-vuln tip for strict security mode ...", job_id)
                    result["strict_zero_vuln_tip"] = ai_svc.generate_zero_vuln_tip(
                        strict_scan_summary,
                        job_id=f"{job_id}_strict_zero_tip",
                        selected_model=selected_model
                    )
                else:
                    result["strict_zero_vuln_tip"] = (
                        "The strict security mode scan was unavailable, so ARGUS could not explain "
                        "the remaining vulnerabilities for this version."
                    )
            except Exception as _tip_exc:  # pylint: disable=broad-except
                logger.warning("[Job %s] Strict zero-vuln tip failed (non-fatal): %s", job_id, _tip_exc)
                result["strict_zero_vuln_tip"] = None

            # 6. AI security recommendations (non-fatal) - v3.7 DUAL-MODE
            # Generate AI summaries for BOTH compatibility and strict modes
            try:
                logger.info("[Job %s] Generating AI security summary for COMPATIBILITY mode ...", job_id)
                result["compat_ai_summary"] = ai_svc.generate_fix_summary(
                    original_dockerfile=dockerfile_content,
                    secured_dockerfile=fixed_dockerfile_compat or dockerfile_content,
                    job_id=f"{job_id}_compat_summary",
                    selected_model=selected_model,
                )
            except Exception as _sum_exc:  # pylint: disable=broad-except
                logger.warning("[Job %s] Compat AI summary failed (non-fatal): %s", job_id, _sum_exc)
                result["compat_ai_summary"] = None

            try:
                logger.info("[Job %s] Generating AI security summary for STRICT SECURITY mode ...", job_id)
                result["strict_ai_summary"] = ai_svc.generate_fix_summary(
                    original_dockerfile=dockerfile_content,
                    secured_dockerfile=fixed_dockerfile_strict or dockerfile_content,
                    job_id=f"{job_id}_strict_summary",
                    selected_model=selected_model,
                )
            except Exception as _sum_exc:  # pylint: disable=broad-except
                logger.warning("[Job %s] Strict AI summary failed (non-fatal): %s", job_id, _sum_exc)
                result["strict_ai_summary"] = None

            # Legacy ai_security_summary (backward compat, uses compat mode)
            result["ai_security_summary"] = result.get("compat_ai_summary")

            actual_elapsed = round(time.time() - start_time, 2)
            result["execution_time"] = actual_elapsed

            # Persist to SQLite for report page (survives server restarts)
            save_job(job_id, result)
            logger.info("[Job %s] Mode A completed and saved to DB", job_id)

            return jsonify(result)
        
        except Exception as e:
            logger.error("[Job %s] Mode A error: %s", job_id, e, exc_info=True)
            return jsonify({"error": str(e)}), 500
        finally:
            try:
                saved_path.unlink(missing_ok=True)
            except OSError:
                pass

    # ------------------------------------------------------------------
    # API - Mode B: Smart Generator
    # ------------------------------------------------------------------

    @app.route("/api/generate", methods=["POST"])
    def api_generate():
        """
        Pulls, scans, and generates TWO secure Dockerfiles (Compat & Strict) from scratch.
        Bypasses LLM loops and enforces a single build verification attempt.
        """
        pipeline_start_clock = time.time()

        body = request.get_json(silent=True) or {}
        image_name = (body.get("image") or "").strip()
        if not image_name:
            return jsonify({"error": "image field is required"}), 400

        # Extract optional dynamic parameters
        port = (body.get("port") or "").strip() or None
        install_cmd = (body.get("install_cmd") or "").strip() or None
        run_cmd = (body.get("run_cmd") or "").strip() or None
        selected_model = (body.get("selected_model") or "").strip() or None
        
        # Determine if requesting deterministic Mode B scaffolding
        is_deterministic_mode_b = bool(port or install_cmd or run_cmd)

        job_id = uuid.uuid4().hex
        logger.info("[Job %s] Mode B Dual-Pipeline started for %s", job_id, image_name)

        # Initialize temporary paths as None to avoid NameError in finally block
        temp_compat_path = None
        temp_strict_path = None

        try:
            # 1. Scan the base image with Trivy (Before Scan)
            raw_report = docker_svc.run_trivy_scan(image_name, pull=True, job_id=job_id)
            vulnerability_summary = scan_svc.parse_report(raw_report)

            # 2. Fetch dynamic properties for the dual pipelines
            # Option 1: Compatibility Mode (Preserve base image version)
            from services.ai_service import _get_dynamic_prompt_vars
            vars_compat = _get_dynamic_prompt_vars(image_name, is_strict_mode=False)
            
            # Option 2: Strict Security Mode (Fetch latest stable tag via Docker Hub API)
            vars_strict = _get_dynamic_prompt_vars(image_name, is_strict_mode=True)
            logger.info("[Job %s] Base Images selected -> Compat: %s | Strict: %s", 
                        job_id, vars_compat.target_image, vars_strict.target_image)

            # 3. Generate Dockerfiles (Deterministic template or LLM-based)
            if is_deterministic_mode_b:
                from services.ai_service import generate_mode_b_template
                generated_dockerfile_compat = generate_mode_b_template(vars_compat.target_image, port, install_cmd, run_cmd)
                generated_dockerfile_strict = generate_mode_b_template(vars_strict.target_image, port, install_cmd, run_cmd)
            else:
                generated_dockerfile_compat = ai_svc.generate_dockerfile(vars_compat.target_image, vulnerability_summary, port, install_cmd, run_cmd, job_id=f"{job_id}_compat", selected_model=selected_model)
                generated_dockerfile_strict = ai_svc.generate_dockerfile(vars_strict.target_image, vulnerability_summary, port, install_cmd, run_cmd, job_id=f"{job_id}_strict", selected_model=selected_model)

            # ========================================================================
            # [PIPELINE POST-PROCESSING: COMPILE-LAYER ELEVATOR]
            # Reorder compile layers before building and persisting to DB
            # ========================================================================
            generated_dockerfile_compat = docker_svc.reorder_compile_layers(generated_dockerfile_compat)
            generated_dockerfile_strict = docker_svc.reorder_compile_layers(generated_dockerfile_strict)
            # ========================================================================

            # 4. Run build verification (1 attempt only)
            logger.info("[Job %s] Running single build verification for Compatibility Mode...", job_id)
            build_ok_compat, build_log_compat = docker_svc.build_image(
                dockerfile_content=generated_dockerfile_compat,
                tag=f"cgp-verify-b-compat-{job_id}",
                mode_b=True
            )

            logger.info("[Job %s] Running single build verification for Strict Security Mode...", job_id)
            build_ok_strict, build_log_strict = docker_svc.build_image(
                dockerfile_content=generated_dockerfile_strict,
                tag=f"cgp-verify-b-strict-{job_id}",
                mode_b=True
            )

            # 5. Scan the built images with Trivy (After Scans)
            compat_scan_summary = None
            strict_scan_summary = None

            if vars_compat.target_image:
                try:
                    _raw = docker_svc.run_trivy_scan(vars_compat.target_image, job_id=f"{job_id}_compat_after")
                    compat_scan_summary = scan_svc.parse_report(_raw)
                except Exception as e:
                    logger.warning("[Job %s] Compat image re-scan failed: %s", job_id, e)

            if vars_strict.target_image:
                try:
                    _raw = docker_svc.run_trivy_scan(vars_strict.target_image, job_id=f"{job_id}_strict_after")
                    strict_scan_summary = scan_svc.parse_report(_raw)
                except Exception as e:
                    logger.warning("[Job %s] Strict image re-scan failed: %s", job_id, e)

            # 6. Perform strategic analysis (required dynamically for Mode B)
            strategy_data = ai_svc.analyze_strategy(
                generated_dockerfile_compat, 
                vulnerability_summary, 
                job_id=job_id, 
                selected_model=selected_model
            )

            # ========================================================================
            # 7. S5-T4 VERIFICATION PHASE: HISTORICAL SIMULATION FOR MODE B
            # Construct simulated naive Dockerfile to scan for config issues
            # ========================================================================
            logger.info("[Job %s] *** S5-T4 VERIFICATION PHASE: Running config scan on simulated naive Dockerfile ***", job_id)
            verification_status = "skipped"
            config_issues_before = 0
            config_issues_after = 0
            config_issues_fixed = 0
            verification_details = None

            import tempfile as _tf
            temp_naive_path = None
            temp_compat_cfg_path = None

            # Simulate original Dockerfile structure
            naive_lines = [f"FROM {image_name}", "WORKDIR /app", "COPY . ."]
            if install_cmd and install_cmd.strip():
                naive_lines.append(f"RUN {install_cmd.strip()}")
            if run_cmd and run_cmd.strip():
                naive_lines.append(f"CMD {json.dumps(run_cmd.strip().split())}")
            
            simulated_original_dockerfile = "\n".join(naive_lines) + "\n"

            try:
                # 1. Write simulated original to temporary file
                tf_n = _tf.NamedTemporaryFile(mode="w", suffix=".dockerfile", delete=False, dir=UPLOAD_FOLDER)
                temp_naive_path = tf_n.name
                tf_n.write(simulated_original_dockerfile)
                tf_n.close()

                # 2. Write compat Dockerfile to temporary file
                tf_c = _tf.NamedTemporaryFile(mode="w", suffix=".dockerfile", delete=False, dir=UPLOAD_FOLDER)
                temp_compat_cfg_path = tf_c.name
                tf_c.write(generated_dockerfile_compat)
                tf_c.close()

                # 3. Scan before and after states to evaluate fixed issues
                logger.info("[Job %s] Scanning Simulated Naive Dockerfile (Before)...", job_id)
                naive_config_report = docker_svc.run_trivy_config_scan(temp_naive_path, job_id=f"{job_id}_naive_cfg")
                naive_summary = scan_svc.parse_config_report(naive_config_report)
                config_issues_before = naive_summary.get("total_misconfigs", 0)

                logger.info("[Job %s] Scanning Hardened Compat Dockerfile (After)...", job_id)
                gen_config_report = docker_svc.run_trivy_config_scan(temp_compat_cfg_path, job_id=f"{job_id}_gen_cfg")
                gen_summary = scan_svc.parse_config_report(gen_config_report)
                config_issues_after = gen_summary.get("total_misconfigs", 0)

                config_issues_fixed = max(0, config_issues_before - config_issues_after)
                verification_status = "complete_resolution" if config_issues_after == 0 else "partial_resolution"

                before_issues = naive_summary.get("config_issues", [])
                after_issues = gen_summary.get("config_issues", [])
                after_ids = {i["id"] for i in after_issues if isinstance(i, dict) and "id" in i}
                resolved_list = [i for i in before_issues if isinstance(i, dict) and i.get("id") not in after_ids]

                verification_details = {
                    "config_issues_before": config_issues_before,
                    "config_issues_after": config_issues_after,
                    "config_issues_fixed": config_issues_fixed,
                    "original_config_summary": naive_summary,
                    "fixed_config_summary": gen_summary,
                    "resolved_config_issues": resolved_list,
                }
            except Exception as ev:
                logger.warning("[Job %s] Verification error: %s", job_id, ev)
            finally:
                if temp_naive_path: Path(temp_naive_path).unlink(missing_ok=True)
                if temp_compat_cfg_path: Path(temp_compat_cfg_path).unlink(missing_ok=True)
            # ========================================================================

            # Assemble result JSON structure
            result = {
                "job_id": job_id,
                "mode": "generate",
                "image_name": image_name,
                "base_image": image_name,
                "original_dockerfile": simulated_original_dockerfile,
                "fixed_dockerfile_compat": generated_dockerfile_compat,
                "fixed_dockerfile_strict": generated_dockerfile_strict,
                "vulnerability_summary": vulnerability_summary,
                "compat_scan_summary": compat_scan_summary,
                "strict_scan_summary": strict_scan_summary,
                "compat_base_image": vars_compat.target_image if 'vars_compat' in locals() and vars_compat else None,
                "strict_base_image": vars_strict.target_image if 'vars_strict' in locals() and vars_strict else None,
                "fixed_base_image": vars_compat.target_image if 'vars_compat' in locals() and vars_compat else None,
                "fixed_scan_summary": compat_scan_summary, # Default to compat mode for backward compatibility
                "build_log": build_log_compat,
                "build_log_compat": build_log_compat,
                "build_log_strict": build_log_strict,
                "verified": build_ok_compat and build_ok_strict,
                "verified_compat": build_ok_compat,
                "verified_strict": build_ok_strict,
                "attempts": 1,
                "ai_model": selected_model or "argus-llama (default)",
                "ai_analysis": strategy_data,
                "is_deterministic_mode_b": is_deterministic_mode_b,
                "generation_method": "deterministic_template" if is_deterministic_mode_b else "llm_based",
                "execution_time": round(time.time() - pipeline_start_clock, 2),
                "verification_status": verification_status,
                "config_issues_fixed": config_issues_fixed,
                "config_issues_before": config_issues_before,
                "config_issues_after": config_issues_after,
                "verification_details": verification_details,
            }

            # 8. Generate security suggestions and summaries (Non-Fatal)
            try:
                if compat_scan_summary:
                    result["compat_zero_vuln_tip"] = ai_svc.generate_zero_vuln_tip(compat_scan_summary, job_id=f"{job_id}_c_tip", selected_model=selected_model)
                if strict_scan_summary:
                    result["strict_zero_vuln_tip"] = ai_svc.generate_zero_vuln_tip(strict_scan_summary, job_id=f"{job_id}_s_tip", selected_model=selected_model)
                result["zero_vuln_tip"] = result.get("compat_zero_vuln_tip")
            except Exception: pass

            try:
                result["compat_ai_summary"] = ai_svc.generate_fix_summary("", generated_dockerfile_compat, job_id=f"{job_id}_c_sum", selected_model=selected_model)
                result["strict_ai_summary"] = ai_svc.generate_fix_summary("", generated_dockerfile_strict, job_id=f"{job_id}_s_sum", selected_model=selected_model)
                result["ai_security_summary"] = result.get("compat_ai_summary")
            except Exception: pass

            actual_elapsed = round(time.time() - pipeline_start_clock, 2)
            result["execution_time"] = actual_elapsed

            # Persist results to SQLite database
            save_job(job_id, result)
            logger.info("[Job %s] Mode B completed and saved to DB", job_id)
            return jsonify(result)

        except Exception as exc:
            logger.error("[Job %s] Mode B pipeline fatal error: %s", job_id, exc, exc_info=True)
            return jsonify({"error": str(exc)}), 500
            
        finally:
            # Clean up temporary files on completion
            if temp_compat_path:
                Path(temp_compat_path).unlink(missing_ok=True)
            if temp_strict_path:
                Path(temp_strict_path).unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # API - Fetch stored job result (for report page)
    # ------------------------------------------------------------------

    @app.route("/api/result/<job_id>")
    def api_result(job_id: str):
        result = get_job(job_id)
        if result is None:
            return jsonify({"error": "Job not found."}), 404
        return jsonify(result)

    # ------------------------------------------------------------------
    # API - Health check
    # ------------------------------------------------------------------

    @app.route("/api/health")
    def api_health():
        docker_ok = docker_svc.is_available()
        ollama_ok = ai_svc.is_available()
        return jsonify(
            {
                "status": "ok" if (docker_ok and ollama_ok) else "degraded",
                "docker": docker_ok,
                "ollama": ollama_ok,
            }
        )

    # ------------------------------------------------------------------
    # API - List available Ollama models
    # ------------------------------------------------------------------

    @app.route("/api/models")
    def api_models():
        models = ai_svc.list_models()
        return jsonify({"models": models})

    # ------------------------------------------------------------------
    # API - Delete job(s)
    # ------------------------------------------------------------------

    @app.route("/api/delete/<job_id>", methods=["POST"])
    def api_delete(job_id: str):
        if not delete_job(job_id):
            return jsonify({"error": "Job not found"}), 404
        
        # Best-effort: remove audit log files
        _remove_audit_logs(job_id)
        docker_svc.remove_image(f"cgp-verify-a-compat-{job_id}")
        docker_svc.remove_image(f"cgp-verify-a-strict-{job_id}")
        logger.info("[API] Deleted job %s", job_id)
        return jsonify({"success": True})

    @app.route("/api/bulk-delete", methods=["POST"])
    def api_bulk_delete():
        body = request.get_json(silent=True) or {}
        job_ids = body.get("job_ids", [])
        if not job_ids:
            return jsonify({"error": "No job IDs provided"}), 400
        
        count = delete_jobs_bulk(job_ids)
        for jid in job_ids:
            _remove_audit_logs(jid)
            docker_svc.remove_image(f"cgp-verify-a-compat-{jid}")
            docker_svc.remove_image(f"cgp-verify-a-strict-{jid}")
        logger.info("[API] Bulk deleted %d jobs", count)
        return jsonify({"success": True, "count": count})

    @app.route("/api/clear-history", methods=["POST"])
    def api_clear_history():
        count = clear_all_jobs()
        # Note: Clearing all audit logs is more complex, skipping for now
        logger.info("[API] Cleared entire job history: %d rows", count)
        return jsonify({"success": True, "count": count})

    def _remove_audit_logs(job_id: str):
        from config import ENABLE_AUDIT_LOGGING
        if ENABLE_AUDIT_LOGGING:
            from services.docker_service import LOG_DIR as _LOG_DIR
            for suffix in ("trivy_raw", "ai_prompt", "ai_response"):
                for pattern in (f"{suffix}_{job_id}.json", f"{suffix}_{job_id}.txt",
                                f"{suffix}_{job_id}_fixed.json", f"{suffix}_{job_id}_fixed.txt"):
                    _p = _LOG_DIR / pattern
                    try:
                        _p.unlink(missing_ok=True)
                    except OSError:
                        pass

    return app


# ---------------------------------------------------------------------------
# Entry point - Waitress production WSGI server
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from waitress import serve
    from services.monitor_service import get_monitoring_handler

    application = create_app()
    
    # Attach monitoring handler to root logger for immediate stdout output
    logging.getLogger().addHandler(get_monitoring_handler())
    
    host = os.environ.get("CGP_HOST", "0.0.0.0")
    port = int(os.environ.get("CGP_PORT", "5000"))

    logger.info("Container Guardian Platform starting on http://%s:%d", host, port)
    serve(application, host=host, port=port, threads=8)
