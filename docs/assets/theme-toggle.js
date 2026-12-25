/* Light/dark toggle, plus the color helpers used by the canvas visualizers.
 * The site follows the system setting until the reader picks a theme.
 */
(() => {
  const STORAGE_KEY = 'rag-color-scheme';
  const root = document.documentElement;
  const systemDark = window.matchMedia('(prefers-color-scheme: dark)');

  const isDark = () => (root.dataset.theme ? root.dataset.theme === 'dark' : systemDark.matches);

  function setTheme(theme) {
    if (theme === 'light' || theme === 'dark') root.dataset.theme = theme;
    else delete root.dataset.theme;
  }

  function update() {
    const btn = document.getElementById('theme-toggle');
    if (btn) {
      btn.textContent = isDark() ? 'Light theme' : 'Dark theme';
      btn.hidden = false;
    }
    window.dispatchEvent(new Event('rag-themechange'));
  }

  function toggle() {
    const next = isDark() ? 'light' : 'dark';
    // Choosing the system's own theme clears the override, so the site follows the system again.
    const override = next === (systemDark.matches ? 'dark' : 'light') ? null : next;
    try {
      if (override) localStorage.setItem(STORAGE_KEY, override);
      else localStorage.removeItem(STORAGE_KEY);
    } catch {
      // Storage is blocked: the choice still applies to this page.
    }
    setTheme(override);
    update();
  }

  /* Current theme colors as hex strings, for drawing on <canvas>. */
  window.getVisualizerTheme = () => {
    const styles = getComputedStyle(root);
    const names = [
      'bg', 'surface', 'subtle', 'border', 'control', 'fg', 'muted', 'primary',
      'dense', 'sparse', 'fused', 'success', 'warning', 'error', 'accent2',
    ];
    const colors = Object.fromEntries(
      names.map(name => [name, styles.getPropertyValue(`--${name}`).trim()]),
    );
    return { isDark: isDark(), ...colors };
  };

  window.hexAlpha = (hex, alpha) => {
    const n = parseInt(hex.slice(1), 16);
    return `rgba(${n >> 16}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`;
  };

  systemDark.addEventListener('change', update);
  window.addEventListener('storage', event => {
    if (event.key === STORAGE_KEY) {
      setTheme(event.newValue);
      update();
    }
  });
  document.addEventListener('DOMContentLoaded', () => {
    document.getElementById('theme-toggle')?.addEventListener('click', toggle);
    update();
  });
})();
