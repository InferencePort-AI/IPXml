"use strict";
for (const group of document.querySelectorAll("[data-format-group]")) {
  const buttons = [...group.querySelectorAll("[data-format]")];
  const panels = [...group.querySelectorAll("[data-format-panel]")];
  if (!buttons.length || !panels.length) continue;
  function select(format) {
    for (const button of buttons) button.setAttribute("aria-pressed", String(button.dataset.format === format));
    for (const panel of panels) panel.hidden = panel.dataset.formatPanel !== format;
  }
  for (const button of buttons) button.addEventListener("click", () => select(button.dataset.format));
  select(buttons[0].dataset.format);
  group.classList.add("enhanced");
}
if (navigator.clipboard && window.isSecureContext) {
  for (const figure of document.querySelectorAll("figure.code")) {
    const caption = figure.querySelector("figcaption");
    const code = figure.querySelector("pre code");
    if (!caption || !code) continue;
    const button = document.createElement("button");
    button.type = "button";
    button.className = "copy-code";
    button.textContent = "Copy";
    button.setAttribute("aria-label", "Copy code");
    const status = document.createElement("span");
    status.className = "sr-only";
    status.setAttribute("role", "status");
    caption.append(button, status);
    button.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(code.textContent);
        status.textContent = "Code copied.";
        button.textContent = "Copied";
      } catch {
        status.textContent = "Could not copy. Select the source manually.";
        button.textContent = "Copy failed";
      }
    });
  }
}
