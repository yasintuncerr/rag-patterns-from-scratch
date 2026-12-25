/* Accessible tabs: arrow keys, Home, and End move between tabs (WAI-ARIA tabs pattern).
 * Each tab names its panel in aria-controls. onSelect receives the tab's data-tab value.
 */
window.initTabs = (tablist, onSelect) => {
  const tabs = [...tablist.querySelectorAll('[role="tab"]')];

  function select(tab, focus = false) {
    for (const t of tabs) {
      const active = t === tab;
      t.setAttribute('aria-selected', String(active));
      t.tabIndex = active ? 0 : -1;
    }
    // Several tabs may share one panel, so hide first and then show the active one.
    for (const t of tabs) document.getElementById(t.getAttribute('aria-controls')).hidden = true;
    const panel = document.getElementById(tab.getAttribute('aria-controls'));
    panel.hidden = false;
    panel.setAttribute('aria-labelledby', tab.id);
    if (focus) tab.focus();
    onSelect(tab.dataset.tab);
  }

  tabs.forEach((tab, i) => {
    tab.addEventListener('click', () => select(tab));
    tab.addEventListener('keydown', event => {
      const target = {
        ArrowRight: tabs[(i + 1) % tabs.length],
        ArrowLeft: tabs[(i - 1 + tabs.length) % tabs.length],
        Home: tabs[0],
        End: tabs[tabs.length - 1],
      }[event.key];
      if (!target) return;
      event.preventDefault();
      select(target, true);
    });
  });

  select(tabs.find(t => t.getAttribute('aria-selected') === 'true') ?? tabs[0]);
};
