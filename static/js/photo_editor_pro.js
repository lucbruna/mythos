class ProPhotoEditor {
  constructor(canvasId) {
    this.canvas = document.getElementById(canvasId);
    this.ctx = this.canvas.getContext('2d');
    this.originalImage = null;
    this.processedImageData = null;
    this.zoom = 1;
    this.panX = 0;
    this.panY = 0;
    this.isDragging = false;
    this.dragStart = { x: 0, y: 0 };
    this.showOriginal = false;

    this.params = {
      brightness: 0, contrast: 0, saturation: 0,
      exposure: 0, highlights: 0, shadows: 0,
      temperature: 0, tint: 0, vibrance: 0,
      clarity: 0, dehaze: 0, sharpness: 0,
      blacks: 0, whites: 0, grain: 0, vignette: 0,
    };

    this.activeFilter = null;
    this.history = [];
    this.maxHistory = 20;

    // Offscreen canvas for pixel processing (downsampled for perf)
    this._offscreen = document.createElement('canvas');
    this._offCtx = this._offscreen.getContext('2d');
    this._MAX_PROCESS_PX = 1000000; // ~1MP max for real-time processing

    // Filter cache canvas (avoid creating DOM elements per render)
    this._filterCanvas = document.createElement('canvas');
    this._filterCtx = this._filterCanvas.getContext('2d');

    // Debounce render timer
    this._renderTimer = null;
    this._pendingRender = false;

    this._setupCanvasControls();
    this._setupKeyboard();
  }

  loadImage(file) {
    return new Promise((resolve) => {
      const reader = new FileReader();
      reader.onload = (e) => {
        const img = new Image();
        img.onload = () => {
          this.originalImage = img;
          this._offscreen.width = img.width;
          this._offscreen.height = img.height;
          this._fitToCanvas();
          this._render();
          this._updateHistogram();
          resolve();
        };
        img.src = e.target.result;
      };
      reader.readAsDataURL(file);
    });
  }

  loadFromUrl(url) {
    return new Promise((resolve) => {
      const img = new Image();
      img.crossOrigin = 'anonymous';
      img.onload = () => {
        this.originalImage = img;
        this._offscreen.width = img.width;
        this._offscreen.height = img.height;
        this._fitToCanvas();
        this._render();
        this._updateHistogram();
        resolve();
      };
      img.src = url;
    });
  }

  _fitToCanvas() {
    if (!this.originalImage) return;
    const cw = this.canvas.parentElement.clientWidth;
    const ch = this.canvas.parentElement.clientHeight - 80;
    this.canvas.width = cw;
    this.canvas.height = ch;
    const scaleX = cw / this.originalImage.width;
    const scaleY = ch / this.originalImage.height;
    this.zoom = Math.min(scaleX, scaleY, 1) * 0.9;
    this.panX = (cw - this.originalImage.width * this.zoom) / 2;
    this.panY = (ch - this.originalImage.height * this.zoom) / 2;
  }

  _render() {
    if (!this.originalImage) return;
    const ctx = this.ctx;
    const cw = this.canvas.width;
    const ch = this.canvas.height;

    ctx.clearRect(0, 0, cw, ch);
    ctx.fillStyle = '#0f0f1a';
    ctx.fillRect(0, 0, cw, ch);

    ctx.save();
    ctx.translate(this.panX, this.panY);
    ctx.scale(this.zoom, this.zoom);

    if (this.showOriginal) {
      ctx.drawImage(this.originalImage, 0, 0);
    } else {
      this._applyAllAdjustments(ctx);
    }

    ctx.restore();
    this._drawGrid(ctx, cw, ch);
  }

  _applyAllAdjustments(ctx) {
    const img = this.originalImage;
    const p = this.params;
    const ow = img.width;
    const oh = img.height;

    const hasBasic = p.brightness !== 0 || p.contrast !== 0 ||
                     p.saturation !== 0 || p.exposure !== 0;
    const hasAdvanced = p.highlights !== 0 || p.shadows !== 0 ||
                        p.temperature !== 0 || p.tint !== 0 ||
                        p.vibrance !== 0 || p.clarity !== 0 ||
                        p.dehaze !== 0 || p.blacks !== 0 ||
                        p.whites !== 0 || p.grain !== 0 ||
                        p.vignette !== 0;
    const hasFilter = !!this.activeFilter;

    if (!hasBasic && !hasAdvanced && !hasFilter) {
      ctx.drawImage(img, 0, 0);
      return;
    }

    // Use downsampled resolution for pixel processing (perf optimization)
    let procW = ow, procH = oh;
    const totalPx = ow * oh;
    if (totalPx > this._MAX_PROCESS_PX) {
      const scale = Math.sqrt(this._MAX_PROCESS_PX / totalPx);
      procW = Math.round(ow * scale);
      procH = Math.round(oh * scale);
    }

    this._offscreen.width = procW;
    this._offscreen.height = procH;
    const oc = this._offCtx;
    oc.drawImage(img, 0, 0, procW, procH);

    if (hasBasic || hasAdvanced) {
      const imgData = oc.getImageData(0, 0, procW, procH);
      const d = imgData.data;
      const len = d.length;

      // Combine brightness + exposure into single multiplier to avoid double-apply
      const brightVal = (p.brightness / 100) * 0.5;
      const exposureVal = Math.pow(2, p.exposure / 100);
      const totalMult = (1 + brightVal) * exposureVal;

      const cVal = 1 + (p.contrast / 100);
      const sVal = 1 + (p.saturation / 100);

      for (let i = 0; i < len; i += 4) {
        let r = d[i], g = d[i + 1], b = d[i + 2];

        // --- Global adjustments (with intermediate clamp) ---
        if (totalMult !== 1) { r *= totalMult; g *= totalMult; b *= totalMult; }
        if (cVal !== 1) {
          r = ((r / 255 - 0.5) * cVal + 0.5) * 255;
          g = ((g / 255 - 0.5) * cVal + 0.5) * 255;
          b = ((b / 255 - 0.5) * cVal + 0.5) * 255;
        }
        // Clamp after global stage
        r = Math.max(0, Math.min(255, r));
        g = Math.max(0, Math.min(255, g));
        b = Math.max(0, Math.min(255, b));

        // --- Local adjustments ---
        if (p.highlights !== 0 || p.shadows !== 0) {
          const gray = 0.299 * r + 0.587 * g + 0.114 * b;
          if (gray > 128 && p.highlights !== 0) {
            const f = (gray - 128) / 128;
            r += p.highlights * 2.55 * f;
            g += p.highlights * 2.55 * f;
            b += p.highlights * 2.55 * f;
          }
          if (gray <= 128 && p.shadows !== 0) {
            const f = (128 - gray) / 128;
            r += p.shadows * 2.55 * f;
            g += p.shadows * 2.55 * f;
            b += p.shadows * 2.55 * f;
          }
        }

        if (p.temperature !== 0) { r += p.temperature * 1.5; b -= p.temperature * 1.5; }
        if (p.tint !== 0) { g += p.tint; }

        if (p.vibrance !== 0) {
          const mx = Math.max(r, g, b);
          const mn = Math.min(r, g, b);
          const sat = mx === 0 ? 0 : (mx - mn) / mx;
          const boost = 1 + (p.vibrance / 100) * (1 - sat) * 0.8;
          const avg = (r + g + b) / 3;
          r += (r - avg) * (boost - 1);
          g += (g - avg) * (boost - 1);
          b += (b - avg) * (boost - 1);
        }

        if (p.clarity !== 0) {
          const mid = (r + g + b) / 3;
          const delta = (r - mid) * (p.clarity / 200);
          r += delta; g -= delta * 0.3; b -= delta * 0.3;
        }

        if (p.dehaze !== 0) {
          const haze = Math.min(r, g, b);
          const amt = p.dehaze * 0.5;
          r += amt * (255 - haze) / 255 * (r - haze);
          g += amt * (255 - haze) / 255 * (g - haze);
          b += amt * (255 - haze) / 255 * (b - haze);
        }

        if (p.blacks !== 0) {
          const dark = Math.min(r, g, b);
          if (dark < 64) {
            const f = (64 - dark) / 64;
            r -= p.blacks * 2.55 * f;
            g -= p.blacks * 2.55 * f;
            b -= p.blacks * 2.55 * f;
          }
        }

        if (p.whites !== 0) {
          const bright = Math.max(r, g, b);
          if (bright > 192) {
            const f = (bright - 192) / 64;
            r += p.whites * 2.55 * f;
            g += p.whites * 2.55 * f;
            b += p.whites * 2.55 * f;
          }
        }

        if (sVal !== 1) {
          const gray = 0.299 * r + 0.587 * g + 0.114 * b;
          r = gray + (r - gray) * sVal;
          g = gray + (g - gray) * sVal;
          b = gray + (b - gray) * sVal;
        }

        // Final clamp
        d[i] = Math.max(0, Math.min(255, Math.round(r)));
        d[i + 1] = Math.max(0, Math.min(255, Math.round(g)));
        d[i + 2] = Math.max(0, Math.min(255, Math.round(b)));
      }

      oc.putImageData(imgData, 0, 0);
    }

    if (hasFilter) {
      const f = this.FILTERS[this.activeFilter];
      if (f && f.css) {
        this._filterCanvas.width = procW;
        this._filterCanvas.height = procH;
        this._filterCtx.filter = f.css;
        this._filterCtx.drawImage(this._offscreen, 0, 0);
        oc.clearRect(0, 0, procW, procH);
        oc.drawImage(this._filterCanvas, 0, 0);
      }
    }

    // Draw processed (downsampled) result scaled up to canvas
    ctx.drawImage(this._offscreen, 0, 0, ow, oh);
  }

  // Debounced render for slider updates
  _requestRender() {
    if (this._pendingRender) return;
    this._pendingRender = true;
    if (this._renderTimer) clearTimeout(this._renderTimer);
    this._renderTimer = setTimeout(() => {
      this._pendingRender = false;
      this._render();
    }, 16); // ~60fps
  }

  updateParam(name, value) {
    this.params[name] = parseFloat(value);
    this._requestRender();
  }

  _scheduleRender() {
    if (this._renderPending) return;
    this._renderPending = true;
    requestAnimationFrame(() => {
      this._renderPending = false;
      this._render();
    });
  }

  setFilter(name) {
    this.activeFilter = this.activeFilter === name ? null : name;
    this._requestRender();
  }

  resetAll() {
    for (const key in this.params) this.params[key] = 0;
    this.activeFilter = null;
    this.zoom = 1;
    this._fitToCanvas();
    this._requestRender();
  }

  _drawGrid(ctx, cw, ch) {
    ctx.strokeStyle = 'rgba(255,255,255,0.03)';
    ctx.lineWidth = 1;
    const step = 50;
    for (let x = step; x < cw; x += step) {
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, ch); ctx.stroke();
    }
    for (let y = step; y < ch; y += step) {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(cw, y); ctx.stroke();
    }
  }

  _setupCanvasControls() {
    const canvas = this.canvas;
    canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      const delta = e.deltaY > 0 ? 0.9 : 1.1;
      this.zoom *= delta;
      this.zoom = Math.max(0.1, Math.min(10, this.zoom));
      this._render();
    });

    canvas.addEventListener('mousedown', (e) => {
      this.isDragging = true;
      this.dragStart.x = e.clientX - this.panX;
      this.dragStart.y = e.clientY - this.panY;
    });

    window.addEventListener('mousemove', (e) => {
      if (!this.isDragging) return;
      this.panX = e.clientX - this.dragStart.x;
      this.panY = e.clientY - this.dragStart.y;
      this._render();
    });

    window.addEventListener('mouseup', () => { this.isDragging = false; });
  }

  _setupKeyboard() {
    window.addEventListener('keydown', (e) => {
      if (e.key === 'h' || e.key === 'H') {
        this.showOriginal = !this.showOriginal;
        this._render();
      }
      if (e.key === 'r' || e.key === 'R') {
        this.resetAll();
      }
      if (e.key === '0') { this.zoom = 1; this._fitToCanvas(); this._render(); }
    });
  }

  _updateHistogram() {
    const histCanvas = document.getElementById('histogramCanvas');
    if (!histCanvas || !this.originalImage) return;
    const hctx = histCanvas.getContext('2d');
    histCanvas.width = histCanvas.parentElement.clientWidth;
    histCanvas.height = 80;

    const tc = document.createElement('canvas');
    tc.width = this.originalImage.width;
    tc.height = this.originalImage.height;
    const tctx = tc.getContext('2d');
    tctx.drawImage(this.originalImage, 0, 0);
    const imgData = tctx.getImageData(0, 0, tc.width, tc.height);
    const data = imgData.data;

    const rH = new Uint32Array(256);
    const gH = new Uint32Array(256);
    const bH = new Uint32Array(256);

    for (let i = 0; i < data.length; i += 4) {
      rH[data[i]]++;
      gH[data[i + 1]]++;
      bH[data[i + 2]]++;
    }

    const maxR = Math.max(...rH, 1);
    const maxG = Math.max(...gH, 1);
    const maxB = Math.max(...bH, 1);
    const w = histCanvas.width, hh = histCanvas.height;

    hctx.fillStyle = '#0f0f1a';
    hctx.fillRect(0, 0, w, hh);

    const draw = (h, mx, c) => {
      hctx.fillStyle = c;
      for (let i = 0; i < 256; i++) {
        const barH = (h[i] / mx) * hh;
        hctx.fillRect((i / 256) * w, hh - barH, Math.max(1, w / 256), barH);
      }
    };

    draw(rH, maxR, 'rgba(255,50,50,0.4)');
    draw(gH, maxG, 'rgba(50,255,50,0.4)');
    draw(bH, maxB, 'rgba(50,50,255,0.4)');
  }

  async exportToServer() {
    if (!this.originalImage) return null;
    const tc = document.createElement('canvas');
    tc.width = this.originalImage.width;
    tc.height = this.originalImage.height;
    const tctx = tc.getContext('2d');
    this._applyAllAdjustments(tctx);

    return new Promise((resolve) => {
      tc.toBlob(async (blob) => {
        const fd = new FormData();
        fd.append('file', blob, 'edited_photo.png');
        try {
          const resp = await fetch('/api/photo/upload', { method: 'POST', body: fd });
          const data = await resp.json();
          resolve(data.path || data.filename);
        } catch { resolve(null); }
      }, 'image/png');
    });
  }

  getImageDataUrl() {
    if (!this.originalImage) return null;
    const tc = document.createElement('canvas');
    tc.width = this.originalImage.width;
    tc.height = this.originalImage.height;
    const tctx = tc.getContext('2d');
    this._applyAllAdjustments(tctx);
    return tc.toDataURL('image/png');
  }

  async sendToHeavyOperation(operation, params = {}) {
    const dataUrl = this.getImageDataUrl();
    if (!dataUrl) return;

    try {
      const resp = await fetch('/api/photo/edit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: dataUrl, operation, ...params }),
      });
      const result = await resp.json();
      if (result.success && result.result_image) {
        const img = new Image();
        img.onload = () => {
          this.originalImage = img;
          this._offscreen.width = img.width;
          this._offscreen.height = img.height;
          this._fitToCanvas();
          this._render();
          this._updateHistogram();
        };
        img.src = result.result_image;
      }
      return result;
    } catch (e) {
      return { success: false, message: e.message };
    }
  }
}

ProPhotoEditor.prototype.FILTERS = {
  vintage: { name: 'Vintage', css: 'sepia(0.3) contrast(0.85) brightness(1.05) saturate(0.7)' },
  cinematic: { name: 'Cinematic', css: 'contrast(1.15) saturate(0.6) brightness(0.9) sepia(0.1)' },
  bnw: { name: 'B&W', css: 'grayscale(1) contrast(1.1)' },
  warm: { name: 'Warm', css: 'sepia(0.15) saturate(1.2) brightness(1.05)' },
  cool: { name: 'Cool', css: 'hue-rotate(180deg) saturate(0.8) brightness(0.95)' },
  dramatic: { name: 'Dramatic', css: 'contrast(1.3) brightness(0.85) saturate(1.1)' },
  soft: { name: 'Soft', css: 'contrast(0.85) brightness(1.1) saturate(0.8) blur(0.5px)' },
  vivid: { name: 'Vivid', css: 'saturate(1.4) contrast(1.1) brightness(1.05)' },
  sepia: { name: 'Sepia', css: 'sepia(0.8) saturate(0.6) brightness(1.05)' },
  fade: { name: 'Fade', css: 'contrast(0.8) brightness(1.15) saturate(0.5) sepia(0.1)' },
  noir: { name: 'Noir', css: 'grayscale(1) contrast(1.3) brightness(0.8)' },
  retro: { name: 'Retro', css: 'sepia(0.4) saturate(0.6) contrast(0.9) brightness(1.1)' },
  dreamy: { name: 'Dreamy', css: 'blur(1px) saturate(0.7) brightness(1.2) contrast(0.8)' },
  matte: { name: 'Matte', css: 'contrast(0.75) brightness(1.2) saturate(0.6)' },
  teal_orange: { name: 'Teal&Orange', css: 'sepia(0.2) saturate(1.3) contrast(1.1) hue-rotate(-10deg)' },
  pastel: { name: 'Pastel', css: 'saturate(0.5) brightness(1.15) contrast(0.85)' },
  bleach: { name: 'Bleach', css: 'contrast(1.2) brightness(1.1) saturate(0.7) sepia(0.05)' },
  golden: { name: 'Golden', css: 'sepia(0.25) saturate(1.15) brightness(1.08) hue-rotate(5deg)' },
  moody: { name: 'Moody', css: 'contrast(0.9) brightness(0.8) saturate(0.5) sepia(0.15)' },
  film: { name: 'Film', css: 'contrast(1.05) saturate(0.7) brightness(0.95) sepia(0.2)' },
};

let proEditor = null;

document.addEventListener('DOMContentLoaded', () => {
  proEditor = new ProPhotoEditor('editorCanvas');

  const dropZone = document.getElementById('editorDropZone');
  const fileInput = document.getElementById('editorFileInput');

  if (dropZone) {
    dropZone.addEventListener('click', () => fileInput.click());
    dropZone.addEventListener('dragover', (e) => { e.preventDefault(); dropZone.style.borderColor = '#6c63ff'; });
    dropZone.addEventListener('dragleave', () => { dropZone.style.borderColor = '#2a2a4a'; });
    dropZone.addEventListener('drop', (e) => {
      e.preventDefault();
      dropZone.style.borderColor = '#2a2a4a';
      if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
    });
  }

  if (fileInput) {
    fileInput.addEventListener('change', (e) => {
      if (e.target.files[0]) handleFile(e.target.files[0]);
    });
  }

  document.querySelectorAll('.slider-row input[type="range"]').forEach((slider) => {
    slider.addEventListener('input', () => {
      const name = slider.dataset.param;
      const val = slider.value;
      slider.parentElement.querySelector('.slider-value').textContent = val;
      if (proEditor) proEditor.updateParam(name, val);
    });
    slider.addEventListener('change', () => {
      // When slider is released, do a full-quality render
      if (proEditor) {
        proEditor._pendingRender = false;
        if (proEditor._renderTimer) clearTimeout(proEditor._renderTimer);
        proEditor._render();
      }
    });
  });

  document.querySelectorAll('.filter-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const name = btn.dataset.filter;
      document.querySelectorAll('.filter-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      if (proEditor) proEditor.setFilter(name);
    });
  });

  document.querySelectorAll('.editor-tab').forEach((tab) => {
    tab.addEventListener('click', () => {
      document.querySelectorAll('.editor-tab').forEach((t) => t.classList.remove('active'));
      tab.classList.add('active');
      document.querySelectorAll('.editor-panel').forEach((p) => p.style.display = 'none');
      const panel = document.getElementById(tab.dataset.panel);
      if (panel) panel.style.display = 'block';
    });
  });

  const resetBtn = document.getElementById('btnResetAll');
  if (resetBtn) {
    resetBtn.addEventListener('click', () => {
      if (proEditor) {
        proEditor.resetAll();
        document.querySelectorAll('.slider-row input[type="range"]').forEach((s) => {
          s.value = 0;
          s.parentElement.querySelector('.slider-value').textContent = '0';
        });
        document.querySelectorAll('.filter-btn').forEach((b) => b.classList.remove('active'));
        document.getElementById('btnCompare').classList.remove('active');
      }
    });
  }

  const compareBtn = document.getElementById('btnCompare');
  if (compareBtn) {
    compareBtn.addEventListener('click', () => {
      compareBtn.classList.toggle('active');
      if (proEditor) {
        proEditor.showOriginal = compareBtn.classList.contains('active');
        proEditor._render();
      }
    });
  }

  const zoomInBtn = document.getElementById('btnZoomIn');
  const zoomOutBtn = document.getElementById('btnZoomOut');
  const zoomFitBtn = document.getElementById('btnZoomFit');

  if (zoomInBtn) zoomInBtn.addEventListener('click', () => { if (proEditor) { proEditor.zoom *= 1.2; proEditor._render(); } });
  if (zoomOutBtn) zoomOutBtn.addEventListener('click', () => { if (proEditor) { proEditor.zoom *= 0.8; proEditor._render(); } });
  if (zoomFitBtn) zoomFitBtn.addEventListener('click', () => { if (proEditor) { proEditor._fitToCanvas(); proEditor._render(); } });

  const exportBtn = document.getElementById('btnExport');
  if (exportBtn) {
    exportBtn.addEventListener('click', async () => {
      if (!proEditor || !proEditor.originalImage) return;
      exportBtn.textContent = 'Exportando...';
      exportBtn.disabled = true;
      const dataUrl = proEditor.getImageDataUrl();
      if (dataUrl) {
        const link = document.createElement('a');
        link.download = 'mythos_photo_edit.png';
        link.href = dataUrl;
        link.click();
      }
      exportBtn.textContent = 'Exportar PNG';
      exportBtn.disabled = false;
    });
  }

  const btnRemoveBg = document.getElementById('btnHeavyRemoveBg');
  if (btnRemoveBg) btnRemoveBg.addEventListener('click', () => proEditor.sendToHeavyOperation('remover_fundo'));

  const btnEnhance = document.getElementById('btnHeavyEnhance');
  if (btnEnhance) btnEnhance.addEventListener('click', () => proEditor.sendToHeavyOperation('melhorar_qualidade'));

  const btnSharpen = document.getElementById('btnHeavySharpen');
  if (btnSharpen) btnSharpen.addEventListener('click', () => proEditor.sendToHeavyOperation('pro_sharpen'));

  const btnDenoise = document.getElementById('btnHeavyDenoise');
  if (btnDenoise) btnDenoise.addEventListener('click', () => proEditor.sendToHeavyOperation('pro_denoise'));

  const btnAIEdit = document.getElementById('btnAIEdit');
  const aiPromptInput = document.getElementById('aiPromptInput');
  const aiEditStatus = document.getElementById('aiEditStatus');
  const btnAIEditText = document.getElementById('btnAIEditText');

  if (btnAIEdit && aiPromptInput) {
    btnAIEdit.addEventListener('click', async () => {
      const prompt = aiPromptInput.value.trim();
      if (!prompt) {
        aiPromptInput.style.borderColor = '#ef4444';
        setTimeout(() => { aiPromptInput.style.borderColor = '#2a2a4a'; }, 2000);
        return;
      }
      if (!proEditor || !proEditor.originalImage) return;

      btnAIEdit.disabled = true;
      btnAIEditText.textContent = '⏳ Processando...';
      aiEditStatus.style.display = 'block';
      aiEditStatus.textContent = '🧠 Analisando imagem e entendendo seu pedido...';

      try {
        const dataUrl = proEditor.getImageDataUrl();
        const resp = await fetch('/api/photo/ai-edit', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ image: dataUrl, prompt }),
        });
        const result = await resp.json();

        if (result.success && result.result_image) {
          aiEditStatus.textContent = result.description
            ? `✅ ${result.description}${result.operations_count ? ` (${result.operations_count} operaçoes)` : ''}`
            : '✅ Edicao concluida!';
          const img = new Image();
          img.onload = () => {
            proEditor.originalImage = img;
            proEditor._offscreen.width = img.width;
            proEditor._offscreen.height = img.height;
            proEditor._fitToCanvas();
            proEditor._render();
            proEditor._updateHistogram();
            document.querySelectorAll('.slider-row input[type="range"]').forEach((s) => {
              s.value = 0;
              s.parentElement.querySelector('.slider-value').textContent = '0';
            });
            proEditor.resetAll();
          };
          img.src = result.result_image;
        } else {
          aiEditStatus.textContent = `❌ Erro: ${result.error || 'Falha ao editar'}`;
        }
      } catch (e) {
        aiEditStatus.textContent = `❌ Erro: ${e.message}`;
      } finally {
        btnAIEdit.disabled = false;
        btnAIEditText.textContent = '⚡ Executar com IA';
        setTimeout(() => { aiEditStatus.style.display = 'none'; }, 5000);
      }
    });

    aiPromptInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); btnAIEdit.click(); }
    });
  }

  document.querySelectorAll('.ai-suggestion-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const prompt = btn.dataset.prompt;
      if (aiPromptInput) {
        aiPromptInput.value = prompt;
        if (btnAIEdit && proEditor && proEditor.originalImage) btnAIEdit.click();
      }
    });
  });
});

function handleFile(file) {
  if (!file.type.startsWith('image/')) return;
  document.getElementById('emptyState').style.display = 'none';
  document.getElementById('editorCanvas').style.display = 'block';
  document.querySelector('.canvas-controls').style.display = 'flex';
  document.getElementById('compareToggle').style.display = 'flex';
  document.getElementById('histogramContainer').style.display = 'block';
  proEditor.loadImage(file);
}
