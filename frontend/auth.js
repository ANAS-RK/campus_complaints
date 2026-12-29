"use strict";

const form = document.querySelector("form");
const reveal = document.querySelector(".reveal");
const password = document.querySelector("#password");
const confirmation = document.querySelector("#confirm-password");
const submit = form.querySelector('button[type="submit"]');
const error = document.querySelector("#auth-error");

reveal.addEventListener("click", () => {
  const show = password.type === "password";
  password.type = show ? "text" : "password";
  if (confirmation) confirmation.type = password.type;
  reveal.setAttribute("aria-pressed", String(show));
});

if (confirmation) {
  form.addEventListener("input", () => {
    const mismatch = confirmation.value && confirmation.value !== password.value;
    confirmation.setCustomValidity(mismatch ? "Passwords do not match." : "");
  });
} else if (location.hash === "#registered") {
  document.querySelector(".intro").hidden = true;
  document.querySelector("#registered").hidden = false;
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  if (submit.disabled) return;

  error.textContent = "";
  submit.disabled = true;
  try {
    const response = await fetch(form.action, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(Object.fromEntries(new FormData(form)))
    });
    const data = await response.json();
    if (!response.ok || data.success !== true) {
      error.textContent = data.message || "Please try again.";
      return;
    }

    if (form.id === "registerForm") {
      location.replace("/login.html#registered");
    } else if (data.role === "user") {
      location.replace("/index.html");
    } else if (data.role === "admin") {
      location.replace("/admin.html");
    } else {
      error.textContent = "No dashboard is available for this account.";
    }
  } catch {
    error.textContent = "Cannot reach Campus Desk. Open the app at http://127.0.0.1:8000 and try again.";
  } finally {
    submit.disabled = false;
  }
});
