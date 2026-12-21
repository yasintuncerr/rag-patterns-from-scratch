/* Shared theme resolver + accessible Light/Dark toggle for GitHub Pages visualizers.
 * Resolves raw --*-light / --*-dark hex tokens directly so <canvas> never receives
 * unresolved `light-dark(...)` strings from getComputedStyle().
 */
(() => {
  const STORAGE_KEY = 'rag-color-scheme';
  const mqDark = window.matchMedia('(prefers-color-scheme: dark)');

  function getMeta() {
    return document.querySelector('meta[name="color-scheme"]');
  }

  function getStored() {
    try {
      const val = localStorage.getItem(STORAGE_KEY);
      return val === 'light' || val === 'dark' ? val : null;
    } catch {
      return null;
    }
  }

  function isDarkActive() {
    const meta = getMeta();
    const content = meta ? meta.content : 'light dark';
    if (content === 'dark') return true;
    if (content === 'light') return false;
    return mqDark.matches;
  }

  function syncButton(btn) {
    if (!btn) return;
    const dark = isDarkActive();
    btn.textContent = dark ? '☀ Light' : '☾ Dark';
    btn.setAttribute('aria-label', dark ? 'Switch to light theme' : 'Switch to dark theme');
  }

  function notify() {
    const btn = document.getElementById('theme-toggle');
    syncButton(btn);
    window.dispatchEvent(new Event('rag-themechange'));
  }

  function applyScheme(scheme) {
    const meta = getMeta();
    if (scheme === 'light' || scheme === 'dark') {
      if (meta) meta.content = scheme;
      document.documentElement.dataset.theme = scheme;
    } else {
      if (meta) meta.content = 'light dark';
      delete document.documentElement.dataset.theme;
    }
  }

  function applyStored() {
    applyScheme(getStored());
    notify();
  }

  window.getVisualizerTheme = function getVisualizerTheme() {
    const dark = isDarkActive();
    const suffix = dark ? '-dark' : '-light';
    const cs = getComputedStyle(document.documentElement);
    const tok = name => cs.getPropertyValue(`--${name}${suffix}`).trim();
    return {
      isDark: dark,
      bg: tok('bg') || (dark ? '#09090b' : '#fafafa'),
      surface: tok('surface') || (dark ? '#141418' : '#ffffff'),
      subtle: tok('subtle') || (dark ? '#1d1d22' : '#f4f4f5'),
      border: tok('border') || (dark ? '#27272a' : '#e4e4e7'),
      fg: tok('fg') || (dark ? '#f4f4f5' : '#18181b'),
      muted: tok('muted') || (dark ? '#a1a1aa' : '#52525b'),
      primary: tok('primary') || (dark ? '#60a5fa' : '#2563eb'),
      accent2: tok('accent2') || (dark ? '#a78bfa' : '#7c3aed'),
      success: tok('success') || (dark ? '#4ade80' : '#15803d'),
      warning: tok('warning') || (dark ? '#fbbf24' : '#b45309'),
      error: tok('error') || (dark ? '#f87171' : '#dc2626'),
    };
  };

  window.hexAlpha = function hexAlpha(col, alpha) {
    if (!col) return `rgba(128,128,128,${alpha})`;
    if (col.startsWith('#')) {
      let h = col.slice(1);
      if (h.length === 3) h = h.split('').map(x => x + x).join('');
      const n = parseInt(h, 16);
      return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`;
    }
    if (col.startsWith('rgb(')) {
      return col.replace('rgb(', 'rgba(').replace(')', `, ${alpha})`);
    }
    return col;
  };

  function initToggle() {
    const btn = document.getElementById('theme-toggle');
    if (!btn) return;
    syncButton(btn);
    btn.addEventListener('click', () => {
      const target = isDarkActive() ? 'light' : 'dark';
      const system = mqDark.matches ? 'dark' : 'light';
      try {
        if (target === system) localStorage.removeItem(STORAGE_KEY);
        else localStorage.setItem(STORAGE_KEY, target);
      } catch {
        // Storage blocked; still update meta in memory
      }
      const nextOverride = target === system ? null : target;
      applyScheme(nextOverride);
      notify();
    });
  }

  mqDark.addEventListener('change', notify);
  window.addEventListener('storage', ev => {
    if (ev.key === STORAGE_KEY) applyStored();
  });

  applyScheme(getStored());
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initToggle);
  } else {
    initToggle();
  }
})();
