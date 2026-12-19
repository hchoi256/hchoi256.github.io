(function () {
  // New opt-in key: old theme versions saved the OS theme automatically.
  var storageKey = "homepage-theme-choice";
  var root = document.documentElement;
  var choices;

  function normalizeTheme(theme) {
    return theme === "light" || theme === "dark" ? theme : "dark";
  }

  function getTheme() {
    try {
      return normalizeTheme(localStorage.getItem(storageKey));
    } catch (error) {
      return "dark";
    }
  }

  function setTheme(theme, remember) {
    theme = normalizeTheme(theme);
    root.setAttribute("data-theme", theme);
    if (remember) {
      try {
        localStorage.setItem(storageKey, theme);
      } catch (error) { /* Theme still switches when storage is unavailable. */ }
    }
    if (!choices) return;
    choices.forEach(function (choice) {
      choice.setAttribute("aria-pressed", String(choice.dataset.themeChoice === theme));
    });
  }

  function init() {
    choices = document.querySelectorAll("[data-theme-choice]");
    setTheme(getTheme(), false);
    choices.forEach(function (choice) {
      choice.addEventListener("click", function () {
        setTheme(choice.dataset.themeChoice, true);
      });
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
