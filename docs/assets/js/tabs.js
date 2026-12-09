/* Tabbed project pages: <nav class="part-tabs"> links to <div class="part" id="…"> panels.
   One panel shows at a time; the URL hash selects it (e.g. thesis.html#eeg-imagery-probe). */
(function () {
  "use strict";
  const tabs = document.querySelectorAll(".part-tabs a");
  const parts = document.querySelectorAll(".part");
  if (!tabs.length || !parts.length) return;
  function show(id, scroll) {
    const target = document.getElementById(id);
    if (!target || !target.classList.contains("part")) id = parts[0].id;
    parts.forEach((p) => { p.hidden = p.id !== id; });
    tabs.forEach((t) => t.setAttribute("aria-selected", t.getAttribute("href") === "#" + id));
    if (scroll) document.querySelector(".part-tabs").scrollIntoView({ block: "start" });
  }
  tabs.forEach((t) => t.addEventListener("click", (e) => {
    e.preventDefault();
    const id = t.getAttribute("href").slice(1);
    history.replaceState(null, "", "#" + id);
    show(id, false);
  }));
  window.addEventListener("hashchange", () => show(location.hash.slice(1), true));
  show(location.hash.slice(1), false);
  if (location.hash) {
    // The browser jumps to the panel's anchor on load, past the tab bar: return to the top.
    if ("scrollRestoration" in history) history.scrollRestoration = "manual";
    window.scrollTo(0, 0);
    window.addEventListener("load", () => setTimeout(() => window.scrollTo(0, 0), 0));
  }
})();
