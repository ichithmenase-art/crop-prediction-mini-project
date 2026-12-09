document.addEventListener("DOMContentLoaded", function () {
  const stateSelect = document.getElementById("stateSelect");
  const districtSelect = document.getElementById("districtSelect");
  const mandiSelect = document.getElementById("mandiSelect");

  function populateDistricts(selectedDistrict = "") {
    if (!stateSelect || !districtSelect || typeof LOCATIONS_MAP === "undefined") return;
    const state = stateSelect.value;
    const districts = LOCATIONS_MAP[state] ? Object.keys(LOCATIONS_MAP[state]) : [];
    districtSelect.innerHTML = "";
    districts.forEach((d) => {
      const opt = document.createElement("option");
      opt.value = d;
      opt.textContent = d;
      if (d === selectedDistrict) opt.selected = true;
      districtSelect.appendChild(opt);
    });
    populateMandis();
  }

  function populateMandis(selectedMandi = "") {
    if (!stateSelect || !districtSelect || !mandiSelect || typeof LOCATIONS_MAP === "undefined") return;
    const state = stateSelect.value;
    const dist = districtSelect.value;
    const mandis = LOCATIONS_MAP[state]?.[dist]?.mandis || [];
    mandiSelect.innerHTML = "";
    mandis.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m;
      opt.textContent = m;
      if (m === selectedMandi) opt.selected = true;
      mandiSelect.appendChild(opt);
    });
  }

  if (stateSelect && districtSelect) {
    const preDistrict = districtSelect.dataset.selected || "";
    const preMandi = mandiSelect ? mandiSelect.dataset.selected || "" : "";
    populateDistricts(preDistrict);
    if (mandiSelect && preMandi) populateMandis(preMandi);

    stateSelect.addEventListener("change", () => populateDistricts());
    districtSelect.addEventListener("change", () => populateMandis());
  }

  // NASA POWER Weather Auto-fill
  const weatherBtn = document.getElementById("fetchWeatherBtn");
  if (weatherBtn) {
    weatherBtn.addEventListener("click", async () => {
      const state = stateSelect ? stateSelect.value : "Karnataka";
      const district = districtSelect ? districtSelect.value : "Bengaluru Rural";
      const statusEl = document.getElementById("weatherStatus");
      weatherBtn.disabled = true;
      if (statusEl) statusEl.textContent = "Fetching weather data...";
      try {
        const res = await fetch(`/api/weather?state=${encodeURIComponent(state)}&district=${encodeURIComponent(district)}`);
        const data = await res.json();
        if (res.ok) {
          const tempEl = document.getElementById("temperatureInput");
          const humEl = document.getElementById("humidityInput");
          const rainEl = document.getElementById("rainfallInput");
          if (tempEl && data.temperature !== undefined) tempEl.value = data.temperature;
          if (humEl && data.humidity !== undefined) humEl.value = data.humidity;
          if (rainEl && data.rainfall !== undefined) rainEl.value = data.rainfall;
          if (statusEl) statusEl.textContent = `Loaded from: ${data.source}`;
        } else if (statusEl) {
          statusEl.textContent = data.error || "Could not fetch weather.";
        }
      } catch (e) {
        if (statusEl) statusEl.textContent = "Network error; please enter weather manually.";
      } finally {
        weatherBtn.disabled = false;
      }
    });
  }

  // Loading indicator on prediction forms
  document.querySelectorAll("form.predict-form").forEach((form) => {
    form.addEventListener("submit", () => {
      const btn = form.querySelector("button[type='submit']");
      if (btn) {
        btn.disabled = true;
        btn.innerHTML = `<span class="spinner-border spinner-border-sm me-2"></span>Processing...`;
      }
    });
  });
});
