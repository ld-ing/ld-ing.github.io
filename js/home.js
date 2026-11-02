(() => {
  const root = document.documentElement;
  const button = document.querySelector('.theme-toggle');
  const systemTheme = window.matchMedia('(prefers-color-scheme: dark)');
  let preference = root.dataset.theme || null;

  function currentTheme() {
    return preference || (systemTheme.matches ? 'dark' : 'light');
  }

  function updateButton() {
    const dark = currentTheme() === 'dark';
    button.dataset.dark = String(dark);
    button.setAttribute('aria-label', dark ? 'Switch to light theme' : 'Switch to dark theme');
    button.title = button.getAttribute('aria-label');
  }

  if (button) {
    updateButton();
    button.hidden = false;
    button.addEventListener('click', () => {
      preference = currentTheme() === 'dark' ? 'light' : 'dark';
      root.dataset.theme = preference;
      try { localStorage.setItem('theme', preference); } catch (_) { /* Retain the choice for this visit. */ }
      updateButton();
    });
    systemTheme.addEventListener('change', updateButton);
    window.addEventListener('storage', (event) => {
      if (event.key !== 'theme' && event.key !== null) return;
      preference = event.newValue === 'dark' || event.newValue === 'light' ? event.newValue : null;
      if (preference) root.dataset.theme = preference;
      else delete root.dataset.theme;
      updateButton();
    });
  }

  const year = document.getElementById('copyright-year');
  if (year) year.textContent = new Date().getFullYear();
})();
