// ── Dynamic Model Dropdown ────────────────────────────────────────────────
const brandSelect = document.getElementById("brandSelect");
const modelSelect = document.getElementById("modelSelect");

// All models by brand (mirror of utils.py for instant client-side update)
const modelsByBrand = {
  "Toyota":      ["Camry", "Corolla", "Highlander", "Prius", "RAV4"],
  "Honda":       ["Accord", "Civic", "CR-V", "Fit", "Pilot"],
  "BMW":         ["3 Series", "5 Series", "7 Series", "X3", "X5"],
  "Mercedes":    ["C-Class", "E-Class", "GLC", "GLE", "S-Class"],
  "Ford":        ["Escape", "Explorer", "F-150", "Focus", "Mustang"],
  "Hyundai":     ["Elantra", "Kona", "Santa Fe", "Sonata", "Tucson"],
  "Volkswagen":  ["Golf", "Jetta", "Passat", "Polo", "Tiguan"],
  "Audi":        ["A3", "A4", "A6", "Q5", "Q7"],
  "Kia":         ["Optima", "Soul", "Sorento", "Sportage", "Stinger"],
  "Nissan":      ["Altima", "Leaf", "Pathfinder", "Rogue", "Sentra"],
  "Chevrolet":   ["Camaro", "Equinox", "Malibu", "Silverado", "Tahoe"],
  "Mazda":       ["CX-5", "CX-9", "Mazda3", "Mazda6", "MX-5"],
  "Subaru":      ["Crosstrek", "Forester", "Impreza", "Legacy", "Outback"],
  "Jeep":        ["Cherokee", "Compass", "Grand Cherokee", "Renegade", "Wrangler"],
  "Lexus":       ["ES", "GX", "IS", "NX", "RX"],
};

function populateModels(selectedBrand, selectedModel = "") {
  const models = modelsByBrand[selectedBrand] || [];
  modelSelect.innerHTML = '<option value="">Select model...</option>';
  models.forEach(m => {
    const opt = document.createElement("option");
    opt.value = m;
    opt.textContent = m;
    if (m === selectedModel) opt.selected = true;
    modelSelect.appendChild(opt);
  });
}

if (brandSelect) {
  // Populate on brand change
  brandSelect.addEventListener("change", () => {
    populateModels(brandSelect.value);
  });

  // Populate on page load if brand already selected (after form submit)
  const initialBrand = brandSelect.value;
  const initialModel = modelSelect ? modelSelect.getAttribute("data-selected") || "" : "";
  if (initialBrand) {
    // Read the currently selected model from the existing options
    const existingSelected = modelSelect
      ? Array.from(modelSelect.options).find(o => o.selected)?.value || ""
      : "";
    populateModels(initialBrand, existingSelected);
  }
}

// ── Electric Engine CC hint ───────────────────────────────────────────────
const fuelSelect = document.querySelector('select[name="fuel_type"]');
const engineInput = document.querySelector('input[name="engine_cc"]');

if (fuelSelect && engineInput) {
  fuelSelect.addEventListener("change", () => {
    if (fuelSelect.value === "Electric") {
      engineInput.value = "0";
      engineInput.setAttribute("readonly", "true");
      engineInput.parentElement.querySelector(".input-group-text").textContent = "N/A";
    } else {
      engineInput.removeAttribute("readonly");
      if (engineInput.value === "0") engineInput.value = "1600";
      engineInput.parentElement.querySelector(".input-group-text").textContent = "cc";
    }
  });
}

// ── Loading state on submit ───────────────────────────────────────────────
const form = document.getElementById("predictForm");
const submitBtn = document.getElementById("submitBtn");

if (form && submitBtn) {
  form.addEventListener("submit", () => {
    const btnText = submitBtn.querySelector(".btn-text");
    const btnLoading = submitBtn.querySelector(".btn-loading");
    if (btnText) btnText.classList.add("d-none");
    if (btnLoading) btnLoading.classList.remove("d-none");
    submitBtn.disabled = true;
  });
}

// ── Smooth scroll to result ───────────────────────────────────────────────
const result = document.querySelector(".result-card");
if (result) {
  setTimeout(() => result.scrollIntoView({ behavior: "smooth", block: "nearest" }), 200);
}
