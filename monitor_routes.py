"""
monitor_routes.py - Flask routes for AI Monitor Center dashboard

Provides:
  1. Route to serve monitor.html: /monitor
  2. SSE endpoint for real-time streaming: /api/monitor/stream
  3. Health and metrics endpoints
"""

import json
import logging
import time
from flask import blueprints, render_template, Response, jsonify

logger = logging.getLogger(__name__)


def create_monitor_blueprint(docker_svc, ai_svc, cache_svc):
    """
    Create Flask blueprint for monitor routes.
    
    Args:
        docker_svc: DockerService instance
        ai_svc: AIService instance
        cache_svc: ScanService instance (or cache_service module)
    
    Returns:
        Blueprint object to register with Flask app
    
    Usage in app.py:
        from services.monitor_service import init_monitoring, get_monitor_event_queue
        from monitor_routes import create_monitor_blueprint
        
        # ... after creating services ...
        init_monitoring(ai_svc, docker_svc, cache_svc)
        
        # ... in create_app() ...
        monitor_bp = create_monitor_blueprint(docker_svc, ai_svc, cache_svc)
        app.register_blueprint(monitor_bp)
    """
    
    bp = blueprints.Blueprint(
        'monitor',
        __name__,
        template_folder='templates',
        url_prefix=''  # Routes are at root level (/monitor, /api/monitor/...)
    )
    
    # ====================================================================
    # Page Route: Dashboard
    # ====================================================================
    
    @bp.route("/monitor-legacy")
    def monitor_dashboard():
        """
        Render the AI Monitor Center dashboard page (monitor.html).
        This is a Jinja2 template that includes EventSource setup.
        """
        logger.info("[MONITOR] Dashboard page requested")
        return render_template("monitor.html")
    
    # ====================================================================
    # API Route: Health Status
    # ====================================================================
    
    @bp.route("/api/monitor/health")
    def monitor_health():
        """
        Quick health check for docker, ollama, and services.
        Returns JSON with status of each component.
        """
        docker_ok = docker_svc.is_available()
        ollama_ok = ai_svc.is_available()
        
        return jsonify({
            "status": "ok" if (docker_ok and ollama_ok) else "degraded",
            "docker": docker_ok,
            "ollama": ollama_ok,
            "timestamp": time.time(),
        })
    
    # ====================================================================
    # API Route: System Metrics (Cache Stats)
    # ====================================================================
    
    @bp.route("/api/monitor/metrics")
    def monitor_metrics():
        """
        Return current system metrics: cache stats, ollama status, docker status, VRAM, CPU, RAM.
        """
        from services.cache_service import get_cache_stats
        from services.monitor_service import (
            estimate_vram_usage,
            _cache_hit_tracker,
            get_system_metrics_summary,
        )
        
        docker_ok = docker_svc.is_available()
        ollama_ok = ai_svc.is_available()
        cache_stats = get_cache_stats()
        vram_usage = estimate_vram_usage()  # Estimate based on running jobs
        system_metrics = get_system_metrics_summary()
        
        # Get hit rate from tracker
        hit_rate = _cache_hit_tracker.get_hit_rate()
        
        return jsonify({
            "cache_stats": {
                "hit_rate": hit_rate,
                "disk_usage_bytes": cache_stats.get('disk_usage_bytes', 0),
                "total_entries": cache_stats.get('total_entries', 0),
                "oldest_entry_hours": cache_stats.get('oldest_entry_hours', 0),
                "newest_entry_hours": cache_stats.get('newest_entry_hours', 0),
            },
            "ollama": {
                "healthy": ollama_ok,
                "status": "online" if ollama_ok else "offline",
            },
            "docker": {
                "healthy": docker_ok,
                "status": "online" if docker_ok else "offline",
            },
            "vram_usage": vram_usage,
            "cpu_percent": system_metrics.get("cpu_percent", 0),
            "ram": system_metrics.get("ram", {}),
            "timestamp": time.time(),
        })
    
    # ====================================================================
    # SSE Route: Real-Time Event Stream
    # ====================================================================
    
    @bp.route("/api/monitor/stream")
    def monitor_stream():
        """
        Server-Sent Events (SSE) stream for real-time monitoring.
        
        Yields JSON events:
        - type: "log" - log messages from services
        - type: "agent_status" - agent status changes
        - type: "metrics" - system metrics updates
        
        Client usage:
            const eventSource = new EventSource('/api/monitor/stream');
            eventSource.addEventListener('message', e => {
                const data = JSON.parse(e.data);
                console.log(data);
            });
        """
        from services.monitor_service import (
            get_monitor_event_queue,
            get_all_agents,
            get_system_metrics,
        )
        
        logger.info("[MONITOR] SSE stream opened")
        
        def generate():
            """Generator function that yields SSE data."""
            from services.cache_service import get_cache_stats
            from services.monitor_service import (
                estimate_vram_usage,
                get_system_metrics_summary,
                _cache_hit_tracker,
            )
            
            queue = get_monitor_event_queue()
            
            # Send initial state
            yield f"data: {json.dumps({'type': 'connect', 'message': 'Monitor stream connected'})}\n\n"
            yield f"data: {json.dumps({'type': 'agents', 'agents': get_all_agents()})}\n\n"
            
            try:
                last_metrics_update = time.time()
                last_ping = time.time()
                
                while True:
                    # Yield all pending events from queue
                    events = queue.get_all()
                    for event in events:
                        yield f"data: {json.dumps(event)}\n\n"
                    
                    now = time.time()
                    
                    # Periodically send FRESH metrics update (every 10 seconds)
                    if now - last_metrics_update >= 10:
                        docker_ok = docker_svc.is_available()
                        ollama_ok = ai_svc.is_available()
                        cache_stats = get_cache_stats()
                        vram_usage = estimate_vram_usage()
                        system_metrics = get_system_metrics_summary()
                        
                        metrics_data = {
                            "cache_stats": {
                                "hit_rate": _cache_hit_tracker.get_hit_rate(),
                                "disk_usage_bytes": cache_stats.get('disk_usage_bytes', 0),
                                "total_entries": cache_stats.get('total_entries', 0),
                                "oldest_entry_hours": cache_stats.get('oldest_entry_hours', 0),
                                "newest_entry_hours": cache_stats.get('newest_entry_hours', 0),
                            },
                            "ollama": {
                                "healthy": ollama_ok,
                                "status": "online" if ollama_ok else "offline",
                            },
                            "docker": {
                                "healthy": docker_ok,
                                "status": "online" if docker_ok else "offline",
                            },
                            "vram_usage": vram_usage,
                            "cpu_percent": system_metrics.get("cpu_percent", 0),
                            "ram": system_metrics.get("ram", {}),
                        }
                        yield f"data: {json.dumps({'type': 'metrics', 'metrics': metrics_data})}\n\n"
                        last_metrics_update = now
                    
                    # Send ping event every 2 seconds to keep connection alive
                    if now - last_ping >= 2:
                        yield f"data: {json.dumps({'type': 'ping', 'timestamp': now})}\n\n"
                        last_ping = now
                    
                    # Small sleep to avoid busy loop
                    time.sleep(0.1)
                    
            except GeneratorExit:
                logger.info("[MONITOR] SSE stream closed by client")
            except Exception as exc:
                logger.error("[MONITOR] SSE stream error: %s", exc)
        
        return Response(generate(), mimetype='text/event-stream')
    
    return bp
