(() => {
  const API_PREDICT = "/api/predict";

  const canvas = document.getElementById("drawCanvas");
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const clearBtn = document.getElementById("clearBtn");
  const fileInput = document.getElementById("fileInput");
  const predictBtn = document.getElementById("predictBtn");

  const mosaicEl = document.getElementById("mosaic");
  const readoutEmpty = document.getElementById("readoutEmpty");
  const readoutResult = document.getElementById("readoutResult");
  const predictedDigitEl = document.getElementById("predictedDigit");
  const circleMarkEl = document.getElementById("circleMark");
  const confidenceTextEl = document.getElementById("confidenceText");
  const probListEl = document.getElementById("probList");
  const statusEl = document.getElementById("statusMsg");

  const STROKE_WIDTH = 16;
  let isDrawing = false;
  let hasInk = false;
  let lastUploadedFile = null;   // when set, predict sends this instead of canvas content
  let autoPredictTimer = null;

  // Canvas setup 

  function resetCanvas() {
    ctx.fillStyle = "#000000";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = "#FFFFFF";
    ctx.lineWidth = STROKE_WIDTH;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    hasInk = false;
    lastUploadedFile = null;
  }
  resetCanvas();

  //  Mosaic (28x28 signature grid) 

  const mosaicCells = [];
  (function buildMosaic() {
    const frag = document.createDocumentFragment();
    for (let i = 0; i < 28 * 28; i++) {
      const cell = document.createElement("div");
      cell.className = "mosaic-cell";
      frag.appendChild(cell);
      mosaicCells.push(cell);
    }
    mosaicEl.appendChild(frag);
  })();

  function renderMosaic(grid) {
    let idx = 0;
    for (let r = 0; r < 28; r++) {
      for (let c = 0; c < 28; c++) {
        const v = grid[r][c];
        mosaicCells[idx].style.background = `rgba(246, 241, 228, ${v})`;
        idx++;
      }
    }
  }

  function clearMosaic() {
    mosaicCells.forEach((cell) => (cell.style.background = "transparent"));
  }

  //  Pointer drawing 

  function getCanvasPoint(evt) {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    return {
      x: (evt.clientX - rect.left) * scaleX,
      y: (evt.clientY - rect.top) * scaleY,
    };
  }

  let lastPoint = null;

  canvas.addEventListener("pointerdown", (evt) => {
    canvas.setPointerCapture(evt.pointerId);
    isDrawing = true;
    hasInk = true;
    lastUploadedFile = null;
    lastPoint = getCanvasPoint(evt);
    // draw a dot for single clicks/taps
    ctx.beginPath();
    ctx.arc(lastPoint.x, lastPoint.y, STROKE_WIDTH / 2, 0, Math.PI * 2);
    ctx.fillStyle = "#FFFFFF";
    ctx.fill();
  });

  canvas.addEventListener("pointermove", (evt) => {
    if (!isDrawing) return;
    const point = getCanvasPoint(evt);
    ctx.beginPath();
    ctx.moveTo(lastPoint.x, lastPoint.y);
    ctx.lineTo(point.x, point.y);
    ctx.stroke();
    lastPoint = point;
  });

  function endStroke() {
    if (!isDrawing) return;
    isDrawing = false;
    scheduleAutoPredict();
  }
  canvas.addEventListener("pointerup", endStroke);
  canvas.addEventListener("pointerleave", endStroke);
  canvas.addEventListener("pointercancel", endStroke);

  function scheduleAutoPredict() {
    if (!hasInk) return;
    clearTimeout(autoPredictTimer);
    autoPredictTimer = setTimeout(() => runPredict(), 350);
  }

  //  Clear 

  clearBtn.addEventListener("click", () => {
    clearTimeout(autoPredictTimer);
    resetCanvas();
    clearMosaic();
    showEmptyReadout();
    setStatus("");
  });

  //  Upload 

  fileInput.addEventListener("change", () => {
    const file = fileInput.files[0];
    if (!file) return;
    lastUploadedFile = file;
    hasInk = true;

    const img = new Image();
    const reader = new FileReader();
    reader.onload = (e) => {
      img.onload = () => {
        ctx.fillStyle = "#000000";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        const scale = Math.min(canvas.width / img.width, canvas.height / img.height);
        const w = img.width * scale;
        const h = img.height * scale;
        ctx.drawImage(img, (canvas.width - w) / 2, (canvas.height - h) / 2, w, h);
        runPredict();
      };
      img.src = e.target.result;
    };
    reader.readAsDataURL(file);
  });

  //  Predict 

  predictBtn.addEventListener("click", () => runPredict());

  async function runPredict() {
    if (!hasInk) {
      setStatus("Draw a digit or upload an image first.");
      return;
    }
    clearTimeout(autoPredictTimer);
    setStatus("Reading…");
    predictBtn.disabled = true;

    try {
      const formData = new FormData();
      if (lastUploadedFile) {
        formData.append("file", lastUploadedFile, lastUploadedFile.name);
      } else {
        const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
        formData.append("file", blob, "drawing.png");
      }

      const res = await fetch(API_PREDICT, { method: "POST", body: formData });

      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || `Server returned ${res.status}`);
      }

      const data = await res.json();
      renderMosaic(data.processed_grid);
      renderReadout(data);
      setStatus("");
    } catch (err) {
      setStatus(err.message || "Something went wrong reading the digit.");
    } finally {
      predictBtn.disabled = false;
    }
  }

  //  Readout rendering 

  function showEmptyReadout() {
    readoutEmpty.hidden = false;
    readoutResult.hidden = true;
    circleMarkEl.classList.remove("drawn");
  }

  function renderReadout(data) {
    readoutEmpty.hidden = true;
    readoutResult.hidden = false;

    predictedDigitEl.textContent = String(data.predicted_digit);
    confidenceTextEl.textContent =
      `Best guess: ${data.predicted_digit} — ${(data.confidence * 100).toFixed(1)}% confident`;

    circleMarkEl.classList.remove("drawn");
    // restart the circle-draw animation
    void circleMarkEl.offsetWidth;
    circleMarkEl.classList.add("drawn");

    probListEl.innerHTML = "";
    data.probabilities.forEach((p, digit) => {
      const li = document.createElement("li");
      li.className = "prob-row" + (digit === data.predicted_digit ? " top" : "");
      li.innerHTML = `
        <span class="digit-label">${digit}</span>
        <span class="prob-bar-track"><span class="prob-bar-fill" style="width:${(p * 100).toFixed(1)}%"></span></span>
        <span class="pct">${(p * 100).toFixed(1)}%</span>
      `;
      probListEl.appendChild(li);
    });
  }

  function setStatus(msg) {
    statusEl.textContent = msg;
  }

  showEmptyReadout();
})();
