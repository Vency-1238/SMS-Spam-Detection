const MAX_LENGTH = 1000;

const form = document.getElementById("predictForm");
const input = document.getElementById("smsInput");
const charCount = document.getElementById("charCount");
const clearBtn = document.getElementById("clearBtn");
const submitBtn = document.getElementById("submitBtn");
const submitLabel = document.getElementById("submitLabel");
const spinner = document.getElementById("spinner");
const formError = document.getElementById("formError");

const result = document.getElementById("result");
const resultBadge = document.getElementById("resultBadge");
const resultTitle = document.getElementById("resultTitle");
const resultSummary = document.getElementById("resultSummary");
const resultMessage = document.getElementById("resultMessage");
const spamValue = document.getElementById("spamValue");
const hamValue = document.getElementById("hamValue");
const spamBar = document.getElementById("spamBar");
const hamBar = document.getElementById("hamBar");
const spamTrack = document.getElementById("spamTrack");
const hamTrack = document.getElementById("hamTrack");

const apiStatus = document.getElementById("apiStatus");
const apiStatusText = document.getElementById("apiStatusText");
const themeToggle = document.getElementById("themeToggle");

function updateCharacterCount() {
    const length = input.value.length;
    charCount.textContent = `${length.toLocaleString()} / ${MAX_LENGTH.toLocaleString()}`;
    charCount.classList.toggle("near-limit", length >= MAX_LENGTH * 0.9);
}

function showError(message) {
    formError.textContent = message;
    formError.hidden = false;
    result.hidden = true;
}

function hideError() {
    formError.hidden = true;
    formError.textContent = "";
}

function setLoading(isLoading) {
    submitBtn.disabled = isLoading;
    spinner.hidden = !isLoading;
    submitLabel.textContent = isLoading ? "Analyzing..." : "Check Message";
    form.setAttribute("aria-busy", String(isLoading));
}

function setApiStatus(state, text) {
    apiStatus.classList.remove("status-ok", "status-error", "status-checking");
    apiStatus.classList.add(`status-${state}`);
    apiStatusText.textContent = text;
}

function formatPercentage(probability) {
    return `${(Number(probability) * 100).toFixed(2)}%`;
}

function extractErrorMessage(data, fallback) {
    if (!data) {
        return fallback;
    }

    let detail = data.detail;
    if (Array.isArray(detail)) {
        detail = detail
            .map((item) => item.msg || item.message || String(item))
            .join(" ");
    }

    if (typeof detail === "string" && detail.trim()) {
        return detail;
    }
    return fallback;
}

function renderResult(data) {
    const isSpam = data.prediction === "SPAM";
    const spamPercent = Number(data.spam_probability) * 100;
    const hamPercent = Number(data.ham_probability) * 100;

    result.classList.remove("is-spam", "is-ham");
    result.classList.add(isSpam ? "is-spam" : "is-ham");

    resultBadge.textContent = data.prediction;
    resultTitle.textContent = isSpam ? "Likely spam" : "Looks like a normal message";
    resultSummary.textContent = isSpam
        ? "The model found patterns that are common in spam messages."
        : "The model did not find strong spam patterns in this message.";

    resultMessage.textContent = `“${data.message}”`;

    spamValue.textContent = formatPercentage(data.spam_probability);
    hamValue.textContent = formatPercentage(data.ham_probability);

    spamBar.style.width = `${spamPercent}%`;
    hamBar.style.width = `${hamPercent}%`;

    spamTrack.setAttribute("aria-valuenow", spamPercent.toFixed(2));
    hamTrack.setAttribute("aria-valuenow", hamPercent.toFixed(2));

    result.hidden = false;
    hideError();
}

async function requestPrediction(message) {
    const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message }),
    });

    let data = null;
    try {
        data = await response.json();
    } catch {
        data = null;
    }

    if (!response.ok) {
        throw new Error(
            extractErrorMessage(data, `The API returned status ${response.status}.`)
        );
    }

    if (!data || !data.prediction || typeof data.spam_probability !== "number") {
        throw new Error("The API returned an unexpected response.");
    }

    return data;
}

async function checkApiHealth() {
    try {
        const response = await fetch("/api/health", {
            headers: { Accept: "application/json" },
        });
        if (!response.ok) {
            throw new Error("Health check failed.");
        }

        const data = await response.json();
        if (data.model_loaded) {
            setApiStatus("ok", `${data.model_name || "Model"} ready`);
        } else {
            setApiStatus("error", "Model unavailable");
        }
    } catch {
        setApiStatus("error", "API offline");
    }
}

function getCurrentTheme() {
    return document.documentElement.dataset.theme === "dark" ? "dark" : "light";
}

function updateThemeButton() {
    const label =
        getCurrentTheme() === "dark"
            ? "Switch to light theme"
            : "Switch to dark theme";
    themeToggle.setAttribute("aria-label", label);
    themeToggle.title = label;
}

function setTheme(theme) {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("sms-theme", theme);
    updateThemeButton();
}

form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (submitBtn.disabled) {
        return;
    }

    const message = input.value.trim();
    if (!message) {
        showError("Please enter an SMS message before checking.");
        input.focus();
        return;
    }

    hideError();
    setLoading(true);

    try {
        const data = await requestPrediction(message);
        renderResult(data);
    } catch (error) {
        showError(
            error instanceof TypeError
                ? "Could not reach the prediction API. Make sure the FastAPI server is running."
                : error.message || "Something went wrong. Please try again."
        );
    } finally {
        setLoading(false);
    }
});

input.addEventListener("input", updateCharacterCount);

input.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
        event.preventDefault();
        form.requestSubmit();
    }
});

clearBtn.addEventListener("click", () => {
    input.value = "";
    updateCharacterCount();
    hideError();
    result.hidden = true;
    input.focus();
});

document.querySelectorAll(".chip[data-message]").forEach((chip) => {
    chip.addEventListener("click", () => {
        input.value = chip.dataset.message || "";
        updateCharacterCount();
        hideError();
        input.focus();
    });
});

themeToggle.addEventListener("click", () => {
    setTheme(getCurrentTheme() === "dark" ? "light" : "dark");
});

updateCharacterCount();
updateThemeButton();
checkApiHealth();
