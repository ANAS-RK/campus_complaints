"use strict";

const form = document.querySelector("form");
const reveal = document.querySelector(".reveal");
const password = document.querySelector("#password");
const confirmation = document.querySelector("#confirm-password");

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

// Demo only. Navigate without submitting or storing the entered details.
form.addEventListener("submit", event => {
  event.preventDefault();
  form.reset();
  location.href = form.action;
});
