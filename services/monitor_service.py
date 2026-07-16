"""
monitor_service.py - Real-time Monitoring & Event Streaming

Provides:
  1. Thread-safe logging handler to capture logs from ai_service, docker_service
  2. Event queue for SSE streaming
  3. System metrics aggregation (cache stats, Ollama health)
  4. Agent status tracking (Trivy Scanner, AI Engine, Docker Builder)
"""

import json
import logging
import queue
import threading
import time
from datetime import datetime
from typing import Optional, Dict, Any
from pathlib import Path
import subprocess
import shutil

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

logger = logging.getLogger(__name__)


# ========================================================================
# Thread-Safe Event Queue & Logging Handler
# ========================================================================

class MonitorEventQueue:
    """
    Thread-safe queue for streaming events to SSE clients.
    Events are JSON-serializable dicts with timestamp and metadata.
    """
    
    def __init__(self, maxsize: int = 500):
        self._queue: queue.Queue = queue.Queue(maxsize=maxsize)
        self._lock = threading.Lock()
    
    def put(self, event: Dict[str, Any]) -> None:
        """Enqueue an event (thread-safe)."""
        try:
            self._queue.put_nowait(event)
        except queue.Full:
            # Drop oldest event if queue is full
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(event)
            except queue.Empty:
                pass
    
    def get_all(self) -> list:
        """
        Get all pending events (non-blocking).
        Returns empty list if queue is empty.
        """
        events = []
        while True:
            try:
                events.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return events
    
    def peek(self) -> Optional[Dict[str, Any]]:
        """Peek at next event without removing it."""
        try:
            return self._queue.queue[0]
        except (IndexError, AttributeError):
            return None
    
    def size(self) -> int:
        """Current queue size."""
        return self._queue.qsize()


# Global event queue (singleton)
_monitor_queue = MonitorEventQueue()


# ========================================================================
# Cache Hit Rate Tracker
# ========================================================================

class CacheHitTracker:
    """Tracks cache hit rate for display in dashboard."""
    
    def __init__(self):
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()
    
    def record_hit(self):
        """Record a cache hit."""
        with self._lock:
            self.hits += 1
    
    def record_miss(self):
        """Record a cache miss."""
        with self._lock:
            self.misses += 1
    
    def get_hit_rate(self) -> float:
        """Return hit rate as percentage (0-100)."""
        with self._lock:
            total = self.hits + self.misses
            if total == 0:
                return 0.0
            return (self.hits / total) * 100


_cache_hit_tracker = CacheHitTracker()


class MonitorLoggingHandler(logging.Handler):
    """
    Custom logging handler that pushes log records to the monitor event queue.
    
    This interceptslogger.info(), logger.debug(), etc. and converts them to
    structured events that can be streamed via SSE.
    
    Usage:
        handler = MonitorLoggingHandler()
        logging.getLogger("ai_service").addHandler(handler)
        logging.getLogger("docker_service").addHandler(handler)
        logging.getLogger("cache_service").addHandler(handler)
    """
    
    # Map logging levels to display labels
    LEVEL_LABELS = {
        logging.DEBUG: "🐛 DEBUG",
        logging.INFO: "ℹ️ INFO",
        logging.WARNING: "⚠️ WARN",
        logging.ERROR: "❌ ERROR",
        logging.CRITICAL: "🔴 CRIT",
    }
    
    # Color codes for terminal output (ANSI)
    LEVEL_COLORS = {
        logging.DEBUG: "\033[36m",      # Cyan
        logging.INFO: "\033[92m",       # Green
        logging.WARNING: "\033[93m",    # Yellow
        logging.ERROR: "\033[91m",      # Red
        logging.CRITICAL: "\033[95m",   # Magenta
    }
    
    def __init__(self, queue: Optional[MonitorEventQueue] = None):
        super().__init__()
        self.queue = queue or _monitor_queue
    
    def emit(self, record: logging.LogRecord) -> None:
        """
        Called by logging system for each log record.
        Converts to structured event and pushes to queue, and prints to stdout.
        Also detects keywords to trigger agent status changes.
        """
        try:
            # Extract message
            msg = record.getMessage()
            
            # DEPRECATED: Standard printing is now handled by RichHandler in app.py
            # print(f"DEBUG_STREAM: {msg}", flush=True)
            
            # Extract job_id from message if present
            import re
            job_id = None
            match = re.search(r'\[Job\s+([a-f0-9]{32})\]', msg)
            if match:
                job_id = match.group(1)
            
            # Determine agent based on logger name
            agent = self._get_agent(record.name)
            
            # Build event dict
            event = {
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "type": "log",
                "level": record.levelname,
                "level_label": self.LEVEL_LABELS.get(record.levelno, "INFO"),
                "logger": record.name,
                "agent": agent,
                "message": msg,
                "job_id": job_id,
            }
            
            # Push to queue for SSE streaming
            self.queue.put(event)
            
            # ================================================================
            # AUTO-DETECT AGENT STATUS FROM LOG KEYWORDS
            # ================================================================
            
            msg_lower = msg.lower()
            status_to_push = None
            agent_id_to_update = None
            
            # 1. IDLE/COMPLETE triggers (Check stop commands first to prevent keyword overlap)
            if "[db] saved job" in msg_lower or "completed and saved" in msg_lower:
                # Reset all agent statuses when the job finishes
                for agent_id in ["inspector_robot", "mechanic_robot", "constructor_robot"]:
                    status_event = create_agent_event(agent_id, "ว่าง", job_id)
                    self.queue.put(status_event)
                status_to_push = None  # Already pushed to the queue
                
            elif any(k in msg_lower for k in [
                "parsed trivy report", 
                "executed successfully", 
                "[trivy] scanner found", 
                "found 0 misconfigurations",
                "remediation verification",
                "config scan report saved"
            ]):
                agent_id_to_update = "inspector_robot"
                status_to_push = "ว่าง"
                
            elif any(k in msg_lower for k in [
                "response ok", 
                "json extraction successful", 
                "ai response saved"
            ]):
                agent_id_to_update = "mechanic_robot"
                status_to_push = "ว่าง"
                
            elif any(k in msg_lower for k in [
                "build verification complete",
                "successfully built"
            ]):
                agent_id_to_update = "constructor_robot"
                status_to_push = "ว่าง"
                
            # 2. WORKING triggers (Check start commands if not matched with stop commands)
            elif any(k in msg_lower for k in [
                "[trivy] starting scan", 
                "cache miss", 
                "scanning", 
                "extracting config report",
                "running trivy scan",
                "scanning base image",
                "scanning original dockerfile",
                "scanning compat",
                "scanning strict",
                "scanning fixed dockerfile",
                "re-scan",
                "pulling image",
                "registry download"
            ]):
                agent_id_to_update = "inspector_robot"
                status_to_push = "กำลังทำงาน"
                
            elif any(k in msg_lower for k in [
                "[ai] attempt", 
                "requesting", 
                "sending request", 
                "generating",
                "analyze_strategy",
                "strategy selected",
                "fix_dockerfile",
                "calling ai",
                "ai_svc.fix_dockerfile",
                "generating fix",
                "generating secure dockerfile",
                "generate_dockerfile",
                "scaffolder",
                "hardening only mode",
                "zero-vuln tip",
                "ai security summary",
                "docker hub search",
                "get_best_tag",
                "get_compatible_tags",
                "compatibility: selected",
                "compatible variants"
            ]):
                agent_id_to_update = "mechanic_robot"
                status_to_push = "กำลังทำงาน"
                
            elif any(k in msg_lower for k in [
                "auto-fixer started",
                "[build] starting physical build",
                "build verification",
                "cgp-verify-a",
                "cgp-verify-b",
                "verifying"
            ]):
                agent_id_to_update = "constructor_robot"
                status_to_push = "กำลังทำงาน"
            
            # 3. Dispatch to Frontend if condition matches
            if status_to_push and agent_id_to_update:
                status_event = create_agent_event(agent_id_to_update, status_to_push, job_id)
                self.queue.put(status_event)
                
                # Ensure sequential execution: when one agent starts working, others are set to idle
                if status_to_push == "กำลังทำงาน":
                    for other_id in ["inspector_robot", "mechanic_robot", "constructor_robot"]:
                        if other_id != agent_id_to_update:
                            other_event = create_agent_event(other_id, "ว่าง", job_id)
                            self.queue.put(other_event)
            
        except Exception as exc:
            # Fail silently to avoid breaking logging
            pass
    
    @staticmethod
    def _get_agent(logger_name: str) -> str:
        """Determine which robot agent is responsible based on logger name."""
        name_lower = logger_name.lower()
        
        if "docker_service" in name_lower:
            return "inspector_robot"  # Trivy Scanner
        elif "ai_service" in name_lower:
            return "mechanic_robot"   # AI Engine
        elif "cache_service" in name_lower:
            return "inspector_robot"  # Cache is part of scanning
        elif "scan_service" in name_lower:
            return "inspector_robot"
        else:
            return "constructor_robot"  # Default to Docker Builder


# ========================================================================
# Agent Status Tracking
# ========================================================================

class AgentStatus:
    """
    Real-time status of each robot agent.
    Updated by monitoring events.
    """
    
    STATUS_IDLE = "ว่าง"           # Idle
    STATUS_WORKING = "กำลังทำงาน"   # Working
    STATUS_COMPLETE = "เสร็จสิ้น"   # Complete
    STATUS_ERROR = "ผิดพลาด"       # Error
    
    def __init__(self, agent_id: str, agent_name_th: str):
        self.agent_id = agent_id          # "inspector_robot", "mechanic_robot", "constructor_robot"
        self.agent_name_th = agent_name_th
        self.status = self.STATUS_IDLE
        self.current_job_id = None
        self.last_activity = None
        self.error_message = None
        self.metrics = {}
        self._lock = threading.Lock()
    
    def update(self, status: str, job_id: Optional[str] = None, 
               error: Optional[str] = None, metrics: Optional[Dict] = None) -> None:
        """Update agent status (thread-safe)."""
        with self._lock:
            self.status = status
            self.current_job_id = job_id
            self.error_message = error
            self.last_activity = datetime.utcnow().isoformat() + "Z"
            if metrics:
                self.metrics.update(metrics)
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dict for JSON response."""
        with self._lock:
            return {
                "agent_id": self.agent_id,
                "agent_name_th": self.agent_name_th,
                "status": self.status,
                "current_job_id": self.current_job_id,
                "last_activity": self.last_activity,
                "error_message": self.error_message,
                "metrics": self.metrics.copy(),
            }


# Global agent status objects (singletons)
_agents = {
    "inspector_robot": AgentStatus("inspector_robot", "หุ่นยนต์นักสแกน"),     # Trivy Scanner
    "mechanic_robot": AgentStatus("mechanic_robot", "หุ่นยนต์ช่างซ่อม"),       # AI Engine
    "constructor_robot": AgentStatus("constructor_robot", "หุ่นยนต์นักสร้าง"),  # Docker Builder
}


def get_agent_status(agent_id: str) -> Optional[AgentStatus]:
    """Get status of a specific agent."""
    return _agents.get(agent_id)


def get_all_agents() -> Dict[str, Dict[str, Any]]:
    """Get status of all agents as dicts."""
    return {
        agent_id: agent.to_dict()
        for agent_id, agent in _agents.items()
    }


# ========================================================================
# System Metrics Aggregation
# ========================================================================

class SystemMetrics:
    """
    Aggregates real-time metrics from all services.
    """
    
    def __init__(self):
        self._lock = threading.Lock()
        self.cache_stats = {}
        self.ollama_status = {"healthy": False, "available": False}
        self.docker_status = {"healthy": False, "available": False}
        self.last_update = None
    
    def update_cache_stats(self, stats: Dict[str, Any]) -> None:
        """Update cache statistics."""
        with self._lock:
            self.cache_stats = stats
            self.last_update = datetime.utcnow().isoformat() + "Z"
    
    def update_ollama_status(self, healthy: bool, available: bool) -> None:
        """Update Ollama status."""
        with self._lock:
            self.ollama_status = {"healthy": healthy, "available": available}
            self.last_update = datetime.utcnow().isoformat() + "Z"
    
    def update_docker_status(self, healthy: bool, available: bool) -> None:
        """Update Docker status."""
        with self._lock:
            self.docker_status = {"healthy": healthy, "available": available}
            self.last_update = datetime.utcnow().isoformat() + "Z"
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dict for JSON response."""
        with self._lock:
            return {
                "cache_stats": self.cache_stats.copy(),
                "ollama": self.ollama_status.copy(),
                "docker": self.docker_status.copy(),
                "last_update": self.last_update,
            }


# Global metrics object
_system_metrics = SystemMetrics()


def get_system_metrics() -> SystemMetrics:
    """Get the global SystemMetrics instance."""
    return _system_metrics


# ========================================================================
# Monitoring API
# ========================================================================

def get_monitor_event_queue() -> MonitorEventQueue:
    """Get the global event queue for SSE streaming."""
    return _monitor_queue


def get_monitoring_handler() -> MonitorLoggingHandler:
    """Create a monitoring handler to attach to loggers."""
    return MonitorLoggingHandler(_monitor_queue)


def create_agent_event(agent_id: str, status: str, job_id: Optional[str] = None,
                      metrics: Optional[Dict] = None) -> Dict[str, Any]:
    """Create and enqueue an agent status event."""
    agent = get_agent_status(agent_id)
    if agent:
        agent.update(status, job_id=job_id, metrics=metrics)
    
    return {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "type": "agent_status",
        "agent_id": agent_id,
        "status": status,
        "job_id": job_id,
        "metrics": metrics or {},
    }


def estimate_vram_usage() -> float:
    """
    Get real VRAM usage percentage on Nvidia GPU using nvidia-smi.
    Falls back to simulated/estimated usage based on agent states if nvidia-smi is unavailable.
    """
    # 1. Try to find the nvidia-smi executable path, checking common paths on Windows
    nvidia_smi_path = shutil.which("nvidia-smi")
    if not nvidia_smi_path:
        # Check standard Windows installation paths
        paths_to_check = [
            r"C:\Windows\System32\nvidia-smi.exe",
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
            r"C:\Windows\System32\nvidia-smi"
        ]
        for p in paths_to_check:
            if Path(p).exists():
                nvidia_smi_path = p
                break

    # 2. Try to get real Nvidia GPU VRAM stats via nvidia-smi
    if nvidia_smi_path:
        try:
            # Query used and total memory in MB
            result = subprocess.run(
                [nvidia_smi_path, "--query-gpu=memory.used,memory.total", "--format=csv,nounits,noheader"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=True
            )
            output = result.stdout.strip()
            if output:
                # Split lines in case of multiple GPUs or warning messages
                lines = [line.strip() for line in output.splitlines() if line.strip()]
                total_used = 0.0
                total_mem = 0.0
                for line in lines:
                    parts = line.split(",")
                    if len(parts) == 2:
                        try:
                            used = float(parts[0].strip())
                            total = float(parts[1].strip())
                            total_used += used
                            total_mem += total
                        except ValueError:
                            continue
                if total_mem > 0:
                    percent = (total_used / total_mem) * 100
                    return float(percent)
        except Exception as e:
            logger.warning(f"[METRICS] Failed to parse nvidia-smi output: {e}")

    # 3. Fallback: Simulated VRAM estimation based on agent states
    try:
        # Check if any agents are in WORKING state
        for agent in get_all_agents().values():
            if agent.get("status") == "WORKING" or agent.get("status") == "กำลังทำงาน":
                # LLM job is running, estimate 30-40% VRAM usage
                # Use a stable number derived from agent_id instead of hash() to prevent wild fluctuations
                agent_id = agent.get("agent_id", "default")
                stable_num = sum(ord(c) for c in agent_id)
                return float(30 + (stable_num % 10))  # 30-40%
        # Idle or no jobs, minimal VRAM (5-10%)
        return 5.0
    except Exception:
        return 5.0


def get_cpu_usage() -> float:
    """
    Get real-time CPU usage percentage (0-100).
    Falls back to 0 if psutil not available.
    """
    if not HAS_PSUTIL:
        return 0.0
    try:
        # Get CPU usage as percentage over 1-second interval
        cpu_percent = psutil.cpu_percent(interval=0.5)
        return float(cpu_percent)
    except Exception as e:
        logger.warning(f"[METRICS] Failed to get CPU usage: {e}")
        return 0.0


def get_ram_usage() -> Dict[str, float]:
    """
    Get real-time RAM usage (used and total in GB).
    Returns dict with 'used_gb' and 'total_gb' keys.
    Falls back to zeros if psutil not available.
    """
    if not HAS_PSUTIL:
        return {"used_gb": 0.0, "total_gb": 0.0}
    try:
        mem = psutil.virtual_memory()
        # Convert bytes to GB
        used_gb = mem.used / (1024 ** 3)
        total_gb = mem.total / (1024 ** 3)
        return {
            "used_gb": float(used_gb),
            "total_gb": float(total_gb),
            "percent": float(mem.percent),
        }
    except Exception as e:
        logger.warning(f"[METRICS] Failed to get RAM usage: {e}")
        return {"used_gb": 0.0, "total_gb": 0.0, "percent": 0.0}


def get_system_metrics_summary() -> Dict[str, Any]:
    """
    Get complete system metrics summary including CPU, RAM, cache stats.
    Used by SSE stream to push comprehensive metrics updates.
    """
    return {
        "cpu_percent": get_cpu_usage(),
        "ram": get_ram_usage(),
    }


# ========================================================================
# Initialization
# ========================================================================

def init_monitoring(ai_service, docker_service, cache_service) -> None:
    """
    Initialize monitoring system by attaching handlers to service loggers.
    
    Call this once at application startup, after creating services.
    
    Example:
        docker_svc = DockerService()
        ai_svc = AIService()
        scan_svc = ScanService()
        init_monitoring(ai_svc, docker_svc, cache_service=scan_svc)
    """
    handler = get_monitoring_handler()
    
    # Service loggers to attach monitoring handler to
    service_loggers = [
        "docker_service",
        "ai_service",
        "cache_service",
        "scan_service",
    ]
    
    for logger_name in service_loggers:
        svc_logger = logging.getLogger(logger_name)
        # CRITICAL: Ensure propagate is TRUE so logs go to root logger (stdout)
        svc_logger.propagate = True
        # Add monitoring handler without clearing existing ones
        svc_logger.addHandler(handler)
    
    logger.info("[MONITOR] Logging handler initialized for SSE streaming")
