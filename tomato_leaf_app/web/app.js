const imageInput = document.querySelector("#image-input");
const dropZone = document.querySelector("#drop-zone");
const modelSelect = document.querySelector("#models");
const modelHint = document.querySelector("#model-hint");
const predictButton = document.querySelector("#predict-button");
const statusMessage = document.querySelector("#form-status");
const imagePreview = document.querySelector("#image-preview");
const result = document.querySelector("#result");
const placeholder = document.querySelector("#result-placeholder");
const percent = new Intl.NumberFormat("zh-CN", { style: "percent", maximumFractionDigits: 2 });
const dateTime = new Intl.DateTimeFormat("zh-CN", { dateStyle: "short", timeStyle: "short" });

let currentFile = null;
let previewUrl = null;
let predicting = false;

function showStatus(message, error = false) {
  statusMessage.hidden = !message;
  statusMessage.textContent = message;
  statusMessage.classList.toggle("error", error);
}

function updateButton() {
  predictButton.disabled = predicting || !currentFile || !modelSelect.value;
  predictButton.textContent = predicting ? "正在预测…" : "开始预测";
}

function clearResult() {
  result.hidden = true;
  placeholder.hidden = false;
  placeholder.textContent = "选择图片和模型后，点击「开始预测」。";
}

function selectImage(file) {
  if (!file || predicting) return;
  if (file.size > 10 * 1024 * 1024) {
    showStatus("图片文件不能超过 10 MB。", true);
    return;
  }

  if (previewUrl) URL.revokeObjectURL(previewUrl);
  currentFile = file;
  previewUrl = URL.createObjectURL(file);
  imagePreview.src = previewUrl;
  imagePreview.hidden = false;
  document.querySelector("#drop-prompt").hidden = true;
  document.querySelector("#selected-image").hidden = false;
  document.querySelector("#image-name").textContent = file.name;
  clearResult();
  showStatus("");
  updateButton();
}

async function loadModels() {
  try {
    const response = await fetch("/api/models");
    if (!response.ok) throw new Error("读取模型失败。");
    const { models } = await response.json();

    modelSelect.replaceChildren(new Option("请选择模型", ""));
    for (const model of models) {
      const option = new Option(model.available ? model.name : `${model.name}（缺少权重）`, model.id);
      option.disabled = !model.available;
      modelSelect.add(option);
    }
    const firstAvailable = models.find((model) => model.available);
    modelSelect.disabled = !firstAvailable;
    if (firstAvailable) modelSelect.value = firstAvailable.id;

    const missing = models.filter((model) => !model.available).map((model) => model.weights_file);
    modelHint.hidden = missing.length === 0;
    if (missing.length) {
      modelHint.textContent = `放入 weights/ 后刷新即可使用：${missing.join("、")}`;
    }
  } catch {
    modelSelect.replaceChildren(new Option("模型列表读取失败", ""));
    modelHint.textContent = "请确认本地服务正在运行，然后刷新页面。";
    modelHint.hidden = false;
  }
  updateButton();
}

async function loadHistory() {
  const message = document.querySelector("#history-message");
  const table = document.querySelector("#history-table");
  const rows = document.querySelector("#history-rows");
  try {
    const response = await fetch("/api/predictions");
    if (!response.ok) throw new Error("读取失败。");
    const { predictions } = await response.json();
    rows.replaceChildren();
    for (const entry of predictions) {
      const row = rows.insertRow();
      const values = [entry.image_name, entry.model_name, entry.predicted_label,
        percent.format(entry.score), dateTime.format(new Date(entry.created_at))];
      for (const value of values) row.insertCell().textContent = value;
    }
    table.hidden = predictions.length === 0;
    message.hidden = predictions.length > 0;
    message.textContent = "预测成功后会在这里显示记录。";
  } catch {
    message.hidden = false;
    message.textContent = "暂时无法读取预测记录。";
  }
}

async function submitPrediction(event) {
  event.preventDefault();
  if (predictButton.disabled) return;

  const form = new FormData();
  form.set("image", currentFile);
  form.set("model_id", modelSelect.value);
  predicting = true;
  modelSelect.disabled = true;
  updateButton();
  clearResult();
  placeholder.textContent = "正在使用所选模型分析图片…";
  showStatus("");

  try {
    const response = await fetch("/api/predict", { method: "POST", body: form });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(typeof payload.detail === "string" ? payload.detail : "预测失败，请重试。");
    }
    document.querySelector("#result-model").textContent = payload.model_name;
    document.querySelector("#result-label").textContent = payload.predicted_label;
    document.querySelector("#result-score").textContent = percent.format(payload.score);
    document.querySelector("#result-bar").value = payload.score;
    placeholder.hidden = true;
    result.hidden = false;
    await loadHistory();
  } catch (error) {
    placeholder.textContent = "调整图片或模型后可以重新预测。";
    showStatus(error instanceof SyntaxError || error.message === "Failed to fetch"
      ? "暂时无法连接预测服务，请检查本地服务。"
      : error.message, true);
  } finally {
    predicting = false;
    modelSelect.disabled = false;
    updateButton();
  }
}

for (const id of ["choose-image", "replace-image"]) {
  document.querySelector(`#${id}`).addEventListener("click", () => {
    if (!predicting) imageInput.click();
  });
}
imageInput.addEventListener("change", () => {
  selectImage(imageInput.files[0]);
  imageInput.value = "";
});
dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  if (!predicting) dropZone.classList.add("dragging");
});
dropZone.addEventListener("dragleave", (event) => {
  if (!dropZone.contains(event.relatedTarget)) dropZone.classList.remove("dragging");
});
dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("dragging");
  if (!predicting && event.dataTransfer.files.length !== 1) {
    showStatus("请每次导入一张图片。", true);
  } else {
    selectImage(event.dataTransfer.files[0]);
  }
});
imagePreview.addEventListener("error", () => {
  if (currentFile) showStatus("图片预览失败，请换一张格式正确的图片。", true);
});
modelSelect.addEventListener("change", () => {
  clearResult();
  showStatus("");
  updateButton();
});
document.querySelector("#prediction-form").addEventListener("submit", submitPrediction);

loadModels();
loadHistory();
