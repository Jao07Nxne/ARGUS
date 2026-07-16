/**
 * main.js
 * Container Guardian Platform – Global JS
 * Responsibilities:
 *  1. Dark/Light mode toggle with localStorage persistence
 *  2. Health check polling (Docker + Ollama badges)
 *  3. Drop-zone drag & drop enhancement
 */

/* ============================================================
   1. Theme Toggle
   ============================================================ */

const THEME_KEY   = 'cgp-theme';
const themeToggle = document.getElementById('themeToggle');
const themeIcon   = document.getElementById('themeIcon');
const htmlEl      = document.documentElement;

function applyTheme(theme) {
  htmlEl.setAttribute('data-bs-theme', theme);
  if (themeToggle) {
    themeToggle.checked = theme === 'light';
  }
  if (themeIcon) {
    themeIcon.className = theme === 'light'
      ? 'bi bi-sun-fill text-warning'
      : 'bi bi-moon-stars-fill';
  }
}

function initTheme() {
  const saved = localStorage.getItem(THEME_KEY);
  // Default: dark
  applyTheme(saved || 'dark');
}

if (themeToggle) {
  themeToggle.addEventListener('change', () => {
    const next = themeToggle.checked ? 'light' : 'dark';
    localStorage.setItem(THEME_KEY, next);
    applyTheme(next);
  });
}

/* ============================================================
   2. Health Badge Polling
   ============================================================ */

const dockerBadge = document.getElementById('dockerBadge');
const ollamaBadge = document.getElementById('ollamaBadge');

async function checkHealth() {
  setBadge(dockerBadge, 'checking');
  setBadge(ollamaBadge, 'checking');

  try {
    const res  = await fetch('/api/health', { cache: 'no-store' });
    const data = await res.json();

    setBadge(dockerBadge, data.docker  ? 'online' : 'offline');
    setBadge(ollamaBadge, data.ollama  ? 'online' : 'offline');
  } catch {
    setBadge(dockerBadge, 'offline');
    setBadge(ollamaBadge, 'offline');
  }
}

function setBadge(el, state) {
  if (!el) return;
  el.classList.remove('badge-online', 'badge-offline', 'badge-checking', 'bg-secondary');
  el.classList.add(`badge-${state}`);
}

/* ============================================================
   3. Drag & Drop enhancement for the upload drop-zone
   ============================================================ */

function initDropZone() {
  const dropZone = document.getElementById('dropZone');
  const fileInput = document.getElementById('dockerfileInput');
  if (!dropZone || !fileInput) return;

  ['dragenter', 'dragover'].forEach(evt => {
    dropZone.addEventListener(evt, e => {
      e.preventDefault();
      dropZone.classList.add('drag-over');
    });
  });

  ['dragleave', 'drop'].forEach(evt => {
    dropZone.addEventListener(evt, () => {
      dropZone.classList.remove('drag-over');
    });
  });

  dropZone.addEventListener('drop', e => {
    e.preventDefault();
    const files = e.dataTransfer?.files;
    if (files && files.length > 0) {
      // Inject the dropped file into the hidden file input
      const dt = new DataTransfer();
      dt.items.add(files[0]);
      fileInput.files = dt.files;
      fileInput.dispatchEvent(new Event('change'));
    }
  });
}

/* ============================================================
   Init
   ============================================================ */

document.addEventListener('DOMContentLoaded', () => {
  initTheme();
  initDropZone();

  // Initial health check, then poll every 30 s
  checkHealth();
  setInterval(checkHealth, 30_000);
});
