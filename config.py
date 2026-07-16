"""
config.py
Global runtime configuration for ARGUS.

Set ENABLE_AUDIT_LOGGING = True  during demos / development to save
raw Trivy JSON, AI prompts, and AI responses to the logs/ directory.

Set ENABLE_AUDIT_LOGGING = False in production to skip all log-file
I/O entirely — the logs/ directory will not be created.
"""

# ---------------------------------------------------------------------------
# Audit / Debug Logging
# ---------------------------------------------------------------------------

# When True:  each scan job writes up to three files under logs/
#               logs/trivy_raw_<job_id>.json
#               logs/ai_prompt_<job_id>.txt
#               logs/ai_response_<job_id>.txt
# When False: no files are created and the logs/ directory is never touched.
ENABLE_AUDIT_LOGGING: bool = True
