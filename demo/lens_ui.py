"""Interactive Touch Photo Cropper & Full-Screen Google Lens-Style AR Viewfinder.

Provides:
  1. `LENS_CSS` — Styles for the full-screen cropper modal, Google Lens camera overlay,
     4-corner touch-draggable selection reticle, floating `Select text` / `Translate` pills,
     frosted bottom sheet, and hidden Gradio bridge container.
  2. `LENS_HEAD_JS` — Self-contained client controller (`window.MayekLensUI`) mounted via
     Gradio `head` HTML:
       - `openCameraWithCrop()`: Opens native rear phone camera, then launches the
         interactive cropper before injecting the cropped high-res photo into `#ml-photo-input`.
       - `openCropFromPhotoInput()`: Opens the interactive cropper on whatever photo is
         currently loaded in `#ml-photo-input` (gallery upload, clipboard, or webcam).
       - `openFullscreenLens()`: Opens a true full-screen (`100dvh`) rear-camera viewfinder
         with an expandable/minimizable 4-corner Google Lens selection box, floating
         `Select text` and `Translate` buttons, inline quick settings, and a live bottom
         sheet that never closes the camera.
"""

from __future__ import annotations

LENS_CSS = """
/* Hidden Gradio bridge for full-screen Lens ROI requests (kept mounted in DOM) */
.ml-sr-bridge {
  position: fixed !important;
  left: -9999px !important;
  top: 0 !important;
  width: 2px !important;
  height: 2px !important;
  overflow: hidden !important;
  opacity: 0 !important;
  pointer-events: none !important;
}

/* Shared Full-Screen Overlay Base (Photo Cropper + Google Lens AR) */
.ml-fs-overlay {
  position: fixed;
  inset: 0;
  width: 100vw;
  height: 100dvh;
  z-index: 99999;
  background: #05070b;
  color: #f3f5f8;
  display: flex;
  flex-direction: column;
  overflow: hidden;
  overscroll-behavior: none;
  touch-action: none;
  font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
  -webkit-user-select: none;
  user-select: none;
}

.ml-fs-overlay[hidden] {
  display: none !important;
}

.ml-fs-topbar {
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  z-index: 30;
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: max(12px, env(safe-area-inset-top)) 14px 14px 14px;
  background: linear-gradient(180deg, rgba(4, 7, 12, 0.78) 0%, rgba(4, 7, 12, 0) 100%);
  pointer-events: none;
}

.ml-fs-topbar > * {
  pointer-events: auto;
}

.ml-fs-brand {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 1.02rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: #ffffff;
  text-shadow: 0 1px 6px rgba(0, 0, 0, 0.55);
}

.ml-fs-brand-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #2dd4bf;
  box-shadow: 0 0 10px rgba(45, 212, 191, 0.85);
}

.ml-fs-icon-group {
  display: flex;
  align-items: center;
  gap: 8px;
}

.ml-fs-icon-btn {
  width: 40px;
  height: 40px;
  border-radius: 999px;
  border: 1px solid rgba(255, 255, 255, 0.22);
  background: rgba(12, 16, 24, 0.62);
  backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px);
  color: #ffffff;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  font-size: 1.05rem;
  padding: 0;
  transition: background 0.15s ease, transform 0.1s ease;
}

.ml-fs-icon-btn:active {
  transform: scale(0.93);
  background: rgba(45, 212, 191, 0.35);
}

/* Stage for Video or Croppable Image */
.ml-fs-stage {
  position: relative;
  flex: 1;
  width: 100%;
  height: 100%;
  overflow: hidden;
  display: flex;
  align-items: center;
  justify-content: center;
  background: #05070b;
}

.ml-fs-video {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  object-fit: cover;
}

.ml-crop-img-wrap {
  position: relative;
  max-width: 94vw;
  max-height: calc(100dvh - 154px);
  display: flex;
  align-items: center;
  justify-content: center;
  overflow: hidden;
  border-radius: 8px;
}

.ml-crop-img {
  display: block;
  max-width: 94vw;
  max-height: calc(100dvh - 154px);
  width: auto;
  height: auto;
  pointer-events: none;
  user-select: none;
}

/* Google Lens Expand/Minimize 4-Corner Reticle */
.ml-reticle {
  position: absolute;
  z-index: 15;
  box-shadow: 0 0 0 9999px rgba(4, 7, 12, 0.50);
  border-radius: 16px;
  border: 1.5px solid rgba(255, 255, 255, 0.28);
  touch-action: none;
  cursor: move;
  box-sizing: border-box;
}

.ml-reticle--dragging {
  border-color: rgba(45, 212, 191, 0.72);
}

.ml-reticle-corner {
  position: absolute;
  width: 46px;
  height: 46px;
  touch-action: none;
  z-index: 20;
}

.ml-reticle-corner::after {
  content: "";
  position: absolute;
  width: 24px;
  height: 24px;
  border-color: #ffffff;
  border-style: solid;
  border-width: 0;
  filter: drop-shadow(0 1px 4px rgba(0, 0, 0, 0.65));
  transition: border-color 0.12s ease;
}

.ml-reticle--dragging .ml-reticle-corner::after {
  border-color: #2dd4bf;
}

.ml-reticle-corner[data-corner="tl"] { top: -12px; left: -12px; cursor: nwse-resize; }
.ml-reticle-corner[data-corner="tl"]::after { top: 10px; left: 10px; border-top-width: 3.5px; border-left-width: 3.5px; border-top-left-radius: 13px; }

.ml-reticle-corner[data-corner="tr"] { top: -12px; right: -12px; cursor: nesw-resize; }
.ml-reticle-corner[data-corner="tr"]::after { top: 10px; right: 10px; border-top-width: 3.5px; border-right-width: 3.5px; border-top-right-radius: 13px; }

.ml-reticle-corner[data-corner="bl"] { bottom: -12px; left: -12px; cursor: nesw-resize; }
.ml-reticle-corner[data-corner="bl"]::after { bottom: 10px; left: 10px; border-bottom-width: 3.5px; border-left-width: 3.5px; border-bottom-left-radius: 13px; }

.ml-reticle-corner[data-corner="br"] { bottom: -12px; right: -12px; cursor: nwse-resize; }
.ml-reticle-corner[data-corner="br"]::after { bottom: 10px; right: 10px; border-bottom-width: 3.5px; border-right-width: 3.5px; border-bottom-right-radius: 13px; }

.ml-reticle-hint {
  position: absolute;
  top: -32px;
  left: 50%;
  transform: translateX(-50%);
  white-space: nowrap;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.68rem;
  font-weight: 500;
  letter-spacing: 0.03em;
  color: rgba(255, 255, 255, 0.90);
  background: rgba(8, 12, 20, 0.65);
  border: 1px solid rgba(255, 255, 255, 0.16);
  backdrop-filter: blur(8px);
  -webkit-backdrop-filter: blur(8px);
  padding: 4px 10px;
  border-radius: 999px;
  pointer-events: none;
}

/* Google Lens Floating Action Pills (Select text / Translate) */
.ml-lens-actions {
  position: absolute;
  z-index: 25;
  left: 50%;
  transform: translateX(-50%);
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 9px;
  pointer-events: none;
}

.ml-lens-pill-row {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 10px;
  pointer-events: auto;
}

.ml-lens-pill {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 11px 20px;
  border-radius: 999px;
  border: 1px solid rgba(255, 255, 255, 0.25);
  background: rgba(248, 250, 252, 0.94);
  color: #0f1419;
  font-size: 0.92rem;
  font-weight: 600;
  letter-spacing: -0.01em;
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.42);
  cursor: pointer;
  white-space: nowrap;
  transition: transform 0.12s ease, background 0.15s ease;
}

.ml-lens-pill:active {
  transform: scale(0.95);
}

.ml-lens-pill--accent {
  background: rgba(20, 184, 166, 0.95);
  color: #041311;
  border-color: rgba(45, 212, 191, 0.75);
}

.ml-lens-pill[disabled] {
  opacity: 0.65;
  cursor: wait;
}

/* Inline Quick Settings Popover inside Full-Screen Lens */
.ml-lens-popover {
  position: absolute;
  top: calc(max(12px, env(safe-area-inset-top)) + 50px);
  right: 14px;
  z-index: 40;
  width: min(290px, calc(100vw - 28px));
  padding: 14px;
  border-radius: 14px;
  background: rgba(13, 17, 26, 0.94);
  border: 1px solid rgba(255, 255, 255, 0.16);
  backdrop-filter: blur(18px);
  -webkit-backdrop-filter: blur(18px);
  box-shadow: 0 16px 40px rgba(0, 0, 0, 0.55);
  display: flex;
  flex-direction: column;
  gap: 10px;
  color: #f3f5f8;
}

.ml-lens-popover[hidden] {
  display: none !important;
}

.ml-lens-pop-row {
  display: flex;
  flex-direction: column;
  gap: 4px;
  font-size: 0.78rem;
  color: #cbd5e1;
}

.ml-lens-pop-row select {
  background: #171c26;
  color: #f3f5f8;
  border: 1px solid rgba(255, 255, 255, 0.16);
  border-radius: 8px;
  padding: 7px 9px;
  font-size: 0.84rem;
}

.ml-lens-pop-check {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 0.82rem;
  color: #e2e8f0;
  cursor: pointer;
}

/* Frosted Bottom Sheet inside Full-Screen Lens (Camera stays open!) */
.ml-lens-sheet {
  position: absolute;
  left: 10px;
  right: 10px;
  bottom: max(12px, env(safe-area-inset-bottom));
  z-index: 35;
  max-height: 48dvh;
  display: flex;
  flex-direction: column;
  border-radius: 18px;
  background: rgba(14, 18, 26, 0.94);
  border: 1px solid rgba(45, 212, 191, 0.34);
  backdrop-filter: blur(20px);
  -webkit-backdrop-filter: blur(20px);
  box-shadow: 0 18px 44px rgba(0, 0, 0, 0.65);
  overflow: hidden;
}

.ml-lens-sheet[hidden] {
  display: none !important;
}

.ml-sheet-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 11px 14px;
  border-bottom: 1px solid rgba(255, 255, 255, 0.10);
}

.ml-sheet-status {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  color: #2dd4bf;
}

.ml-sheet-meta {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.ml-sheet-badge {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.69rem;
  padding: 3px 7px;
  border-radius: 999px;
  background: rgba(45, 212, 191, 0.14);
  color: #2dd4bf;
  border: 1px solid rgba(45, 212, 191, 0.32);
}

.ml-sheet-close {
  background: rgba(255, 255, 255, 0.08);
  border: 1px solid rgba(255, 255, 255, 0.14);
  color: #f3f5f8;
  width: 28px;
  height: 28px;
  border-radius: 999px;
  cursor: pointer;
  font-size: 0.85rem;
}

.ml-sheet-body {
  padding: 12px 14px;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 10px;
  -webkit-user-select: text;
  user-select: text;
  touch-action: pan-y;
}

.ml-sheet-trans {
  font-size: 1.02rem;
  font-weight: 600;
  line-height: 1.5;
  color: #ffffff;
}

.ml-sheet-mtei {
  font-family: 'Noto Sans Meetei Mayek', 'Plus Jakarta Sans', sans-serif;
  font-size: 1.18rem;
  line-height: 1.65;
  color: #f1f5f9;
  background: rgba(255, 255, 255, 0.06);
  border: 1px solid rgba(255, 255, 255, 0.09);
  border-radius: 10px;
  padding: 10px 12px;
  word-break: break-word;
}

.ml-sheet-foot {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  padding: 10px 14px 12px 14px;
  border-top: 1px solid rgba(255, 255, 255, 0.08);
}

.ml-sheet-btn {
  flex: 1;
  min-width: 112px;
  padding: 9px 12px;
  border-radius: 10px;
  border: 1px solid rgba(255, 255, 255, 0.16);
  background: rgba(255, 255, 255, 0.08);
  color: #f8fafc;
  font-size: 0.84rem;
  font-weight: 600;
  cursor: pointer;
}

.ml-sheet-btn--primary {
  background: #14b8a6;
  color: #041311;
  border-color: transparent;
}

/* Cropper Bottom Controls */
.ml-crop-bar {
  z-index: 30;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 12px 14px max(14px, env(safe-area-inset-bottom)) 14px;
  background: rgba(11, 15, 22, 0.94);
  border-top: 1px solid rgba(255, 255, 255, 0.10);
}

.ml-crop-bar-left {
  display: flex;
  gap: 8px;
}

.ml-crop-btn {
  padding: 10px 14px;
  border-radius: 10px;
  border: 1px solid rgba(255, 255, 255, 0.16);
  background: rgba(255, 255, 255, 0.08);
  color: #f3f5f8;
  font-size: 0.86rem;
  font-weight: 600;
  cursor: pointer;
  white-space: nowrap;
}

.ml-crop-btn--apply {
  background: #14b8a6;
  color: #041311;
  border-color: transparent;
  padding: 10px 20px;
}

.ml-lens-error {
  padding: 18px 20px;
  max-width: 340px;
  text-align: center;
  border-radius: 14px;
  background: rgba(15, 20, 28, 0.92);
  border: 1px solid rgba(255, 255, 255, 0.15);
  color: #e2e8f0;
  font-size: 0.88rem;
  line-height: 1.5;
  z-index: 20;
}
"""

LENS_HEAD_JS = """
<script>
(() => {
  if (window.MayekLensUI) return;

  function setInputValue(el, val) {
    const proto = el.tagName === 'TEXTAREA' ? window.HTMLTextAreaElement.prototype : window.HTMLInputElement.prototype;
    const setter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;
    if (setter) setter.call(el, val);
    else el.value = val;
    el.dispatchEvent(new Event('input', { bubbles: true }));
    el.dispatchEvent(new Event('change', { bubbles: true }));
  }

  function injectFileIntoGradioPhoto(file) {
    const tryInject = () => {
      const root = document.getElementById('ml-photo-input');
      if (!root) return false;
      const target = root.querySelector('input[type="file"]');
      if (!target) return false;
      const dt = new DataTransfer();
      dt.items.add(file);
      target.files = dt.files;
      target.dispatchEvent(new Event('change', { bubbles: true }));
      target.dispatchEvent(new Event('input', { bubbles: true }));
      return true;
    };
    if (tryInject()) return;
    const root = document.getElementById('ml-photo-input');
    if (root) {
      const clearBtn =
        root.querySelector('button[aria-label="Clear"]') ||
        root.querySelector('button[aria-label="Remove Image"]') ||
        root.querySelector('button[title="Clear"]') ||
        root.querySelector('.icon-button-wrapper button:last-child');
      if (clearBtn) clearBtn.click();
    }
    let attempts = 0;
    const timer = setInterval(() => {
      attempts += 1;
      if (tryInject() || attempts >= 15) clearInterval(timer);
    }, 80);
  }

  function attachReticleGestures(reticleEl, boundsEl, getState, setState, onInteractionStart) {
    let dragMode = null;
    let startX = 0, startY = 0;
    let initBox = null;
    const minW = 64, minH = 44;

    const applyBox = (b) => {
      const bw = boundsEl.clientWidth || 1;
      const bh = boundsEl.clientHeight || 1;
      const w = Math.max(minW, Math.min(bw, b.w));
      const h = Math.max(minH, Math.min(bh, b.h));
      const x = Math.max(0, Math.min(bw - w, b.x));
      const y = Math.max(0, Math.min(bh - h, b.y));
      const clamped = { x, y, w, h };
      setState(clamped);
      reticleEl.style.left = x + 'px';
      reticleEl.style.top = y + 'px';
      reticleEl.style.width = w + 'px';
      reticleEl.style.height = h + 'px';
    };

    reticleEl.addEventListener('pointerdown', (e) => {
      const corner = e.target.closest('.ml-reticle-corner');
      dragMode = corner ? corner.dataset.corner : 'move';
      startX = e.clientX;
      startY = e.clientY;
      initBox = { ...getState() };
      reticleEl.classList.add('ml-reticle--dragging');
      if (onInteractionStart) onInteractionStart();
      try { reticleEl.setPointerCapture(e.pointerId); } catch (_) {}
      e.preventDefault();
    });

    reticleEl.addEventListener('pointermove', (e) => {
      if (!dragMode || !initBox) return;
      const dx = e.clientX - startX;
      const dy = e.clientY - startY;
      const bw = boundsEl.clientWidth || 1;
      const bh = boundsEl.clientHeight || 1;
      let { x, y, w, h } = initBox;

      if (dragMode === 'move') {
        x = Math.max(0, Math.min(bw - w, x + dx));
        y = Math.max(0, Math.min(bh - h, y + dy));
      } else {
        if (dragMode.includes('l')) {
          const nx = Math.max(0, Math.min(initBox.x + initBox.w - minW, initBox.x + dx));
          w = initBox.w + (initBox.x - nx);
          x = nx;
        }
        if (dragMode.includes('r')) {
          w = Math.max(minW, Math.min(bw - initBox.x, initBox.w + dx));
        }
        if (dragMode.includes('t')) {
          const ny = Math.max(0, Math.min(initBox.y + initBox.h - minH, initBox.y + dy));
          h = initBox.h + (initBox.y - ny);
          y = ny;
        }
        if (dragMode.includes('b')) {
          h = Math.max(minH, Math.min(bh - initBox.y, initBox.h + dy));
        }
      }
      applyBox({ x, y, w, h });
      e.preventDefault();
    });

    const endDrag = (e) => {
      if (!dragMode) return;
      dragMode = null;
      initBox = null;
      reticleEl.classList.remove('ml-reticle--dragging');
      try { reticleEl.releasePointerCapture(e.pointerId); } catch (_) {}
    };
    reticleEl.addEventListener('pointerup', endDrag);
    reticleEl.addEventListener('pointercancel', endDrag);

    return { applyBox };
  }

  /* ===================== 1. INTERACTIVE PHOTO CROPPER MODAL ===================== */
  let cropModal = null;
  let cropState = { box: { x: 20, y: 20, w: 200, h: 140 }, rawFile: null, imgUrl: null, imgEl: null, wrapEl: null, ctrl: null };

  function ensureCropModal() {
    if (cropModal) return cropModal;
    const el = document.createElement('div');
    el.id = 'ml-crop-modal';
    el.className = 'ml-fs-overlay';
    el.hidden = true;
    el.innerHTML = `
      <div class="ml-fs-topbar">
        <button type="button" class="ml-fs-icon-btn" id="ml-crop-close" aria-label="Cancel crop">✕</button>
        <div class="ml-fs-brand"><span class="ml-fs-brand-dot"></span>Crop Text Area</div>
        <button type="button" class="ml-fs-icon-btn" id="ml-crop-rotate" aria-label="Rotate 90 degrees" title="Rotate 90°">↻</button>
      </div>
      <div class="ml-fs-stage">
        <div class="ml-crop-img-wrap" id="ml-crop-wrap">
          <img class="ml-crop-img" id="ml-crop-img" alt="Crop source" />
          <div class="ml-reticle" id="ml-crop-reticle">
            <span class="ml-reticle-corner" data-corner="tl"></span>
            <span class="ml-reticle-corner" data-corner="tr"></span>
            <span class="ml-reticle-corner" data-corner="bl"></span>
            <span class="ml-reticle-corner" data-corner="br"></span>
          </div>
        </div>
      </div>
      <div class="ml-crop-bar">
        <div class="ml-crop-bar-left">
          <button type="button" class="ml-crop-btn" id="ml-crop-full">Use Full</button>
          <button type="button" class="ml-crop-btn" id="ml-crop-reset">Reset</button>
        </div>
        <button type="button" class="ml-crop-btn ml-crop-btn--apply" id="ml-crop-apply">Apply Crop</button>
      </div>
    `;
    document.body.appendChild(el);
    cropModal = el;

    const wrapEl = el.querySelector('#ml-crop-wrap');
    const imgEl = el.querySelector('#ml-crop-img');
    const retEl = el.querySelector('#ml-crop-reticle');
    cropState.wrapEl = wrapEl;
    cropState.imgEl = imgEl;

    const ctrl = attachReticleGestures(
      retEl,
      wrapEl,
      () => cropState.box,
      (b) => { cropState.box = b; },
      null
    );
    cropState.ctrl = ctrl;

    const resetBox = () => {
      const w = wrapEl.clientWidth;
      const h = wrapEl.clientHeight;
      if (w < 20 || h < 20) return;
      ctrl.applyBox({
        x: Math.round(w * 0.06),
        y: Math.round(h * 0.08),
        w: Math.round(w * 0.88),
        h: Math.round(h * 0.84),
      });
    };

    imgEl.onload = () => {
      requestAnimationFrame(() => requestAnimationFrame(resetBox));
    };

    const closeCrop = () => {
      el.hidden = true;
      if (cropState.imgUrl && cropState.imgUrl.startsWith('blob:')) {
        try { URL.revokeObjectURL(cropState.imgUrl); } catch (_) {}
      }
      cropState.imgUrl = null;
      cropState.rawFile = null;
    };

    el.querySelector('#ml-crop-close').onclick = closeCrop;
    el.querySelector('#ml-crop-reset').onclick = resetBox;

    el.querySelector('#ml-crop-full').onclick = () => {
      if (cropState.rawFile) {
        injectFileIntoGradioPhoto(cropState.rawFile);
      }
      closeCrop();
    };

    el.querySelector('#ml-crop-rotate').onclick = () => {
      if (!imgEl.naturalWidth || !imgEl.naturalHeight) return;
      const c = document.createElement('canvas');
      c.width = imgEl.naturalHeight;
      c.height = imgEl.naturalWidth;
      const ctx = c.getContext('2d');
      ctx.translate(c.width / 2, c.height / 2);
      ctx.rotate(Math.PI / 2);
      ctx.drawImage(imgEl, -imgEl.naturalWidth / 2, -imgEl.naturalHeight / 2);
      c.toBlob((blob) => {
        if (!blob) return;
        const rotatedFile = new File([blob], 'rotated_photo.jpg', { type: 'image/jpeg' });
        if (cropState.imgUrl && cropState.imgUrl.startsWith('blob:')) {
          try { URL.revokeObjectURL(cropState.imgUrl); } catch (_) {}
        }
        cropState.rawFile = rotatedFile;
        cropState.imgUrl = URL.createObjectURL(rotatedFile);
        imgEl.src = cropState.imgUrl;
      }, 'image/jpeg', 0.95);
    };

    el.querySelector('#ml-crop-apply').onclick = () => {
      const dispW = imgEl.clientWidth || wrapEl.clientWidth || 1;
      const dispH = imgEl.clientHeight || wrapEl.clientHeight || 1;
      const natW = imgEl.naturalWidth || dispW;
      const natH = imgEl.naturalHeight || dispH;
      const sx = Math.max(0, Math.round((cropState.box.x / dispW) * natW));
      const sy = Math.max(0, Math.round((cropState.box.y / dispH) * natH));
      const sw = Math.max(16, Math.min(natW - sx, Math.round((cropState.box.w / dispW) * natW)));
      const sh = Math.max(16, Math.min(natH - sy, Math.round((cropState.box.h / dispH) * natH)));
      const c = document.createElement('canvas');
      c.width = sw;
      c.height = sh;
      c.getContext('2d').drawImage(imgEl, sx, sy, sw, sh, 0, 0, sw, sh);
      c.toBlob((blob) => {
        if (blob) {
          const croppedFile = new File([blob], 'mayeklens_crop.jpg', { type: 'image/jpeg' });
          injectFileIntoGradioPhoto(croppedFile);
        }
        closeCrop();
      }, 'image/jpeg', 0.95);
    };

    window.addEventListener('resize', () => {
      if (!el.hidden) requestAnimationFrame(resetBox);
    });

    return el;
  }

  function openCropWithBlobOrUrl(source, rawFile) {
    const el = ensureCropModal();
    cropState.rawFile = rawFile || null;
    if (cropState.imgUrl && cropState.imgUrl.startsWith('blob:')) {
      try { URL.revokeObjectURL(cropState.imgUrl); } catch (_) {}
    }
    cropState.imgUrl = source;
    cropState.imgEl.crossOrigin = 'anonymous';
    cropState.imgEl.src = source;
    el.hidden = false;
  }

  function openCameraWithCrop() {
    const picker = document.createElement('input');
    picker.type = 'file';
    picker.accept = 'image/*';
    picker.setAttribute('capture', 'environment');
    picker.onchange = () => {
      const file = picker.files && picker.files[0];
      if (!file) return;
      openCropWithBlobOrUrl(URL.createObjectURL(file), file);
    };
    picker.click();
  }

  function openCropFromPhotoInput() {
    const root = document.getElementById('ml-photo-input');
    const img = root && root.querySelector('img');
    if (!img || !img.src) {
      alert('Upload or snap a photo first, then tap Crop Photo.');
      return;
    }
    fetch(img.src)
      .then((r) => r.blob())
      .then((blob) => {
        const f = new File([blob], 'source_photo.jpg', { type: blob.type || 'image/jpeg' });
        openCropWithBlobOrUrl(URL.createObjectURL(f), f);
      })
      .catch(() => openCropWithBlobOrUrl(img.src, null));
  }

  /* ===================== 2. FULL-SCREEN GOOGLE LENS AR VIEWFINDER ===================== */
  let lensModal = null;
  let lensStream = null;
  let lensFacing = 'environment';
  let lensBox = { x: 40, y: 120, w: 280, h: 220 };
  let lensCtrl = null;
  let lensLastRoiB64 = null;
  let lensPendingReqId = null;
  let lensPollTimer = null;

  function positionLensActions() {
    if (!lensModal) return;
    const actions = lensModal.querySelector('#ml-lens-actions');
    const stage = lensModal.querySelector('#ml-lens-stage');
    if (!actions || !stage) return;
    const sh = stage.clientHeight || window.innerHeight;
    const preferredTop = lensBox.y + lensBox.h + 18;
    const maxTop = Math.max(70, sh - 118);
    actions.style.top = Math.min(preferredTop, maxTop) + 'px';
  }

  function stopLensCamera() {
    if (lensStream) {
      lensStream.getTracks().forEach((t) => { try { t.stop(); } catch (_) {} });
      lensStream = null;
    }
  }

  async function startLensCamera() {
    if (!lensModal) return;
    stopLensCamera();
    const video = lensModal.querySelector('#ml-lens-video');
    const errBox = lensModal.querySelector('#ml-lens-error');
    errBox.hidden = true;
    video.hidden = false;
    try {
      let stream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: { ideal: lensFacing },
            width: { ideal: 1920 },
            height: { ideal: 1080 },
          },
          audio: false,
        });
      } catch (_) {
        stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      }
      lensStream = stream;
      video.srcObject = stream;
      await video.play();
    } catch (err) {
      video.hidden = true;
      errBox.hidden = false;
      errBox.textContent = 'Camera unavailable (' + (err && err.message ? err.message : 'permission denied') + '). Ensure HTTPS and allow camera permission in your browser.';
    }
  }

  function captureLensRoiBase64() {
    const video = lensModal.querySelector('#ml-lens-video');
    if (!video || !video.videoWidth || !video.videoHeight) return null;
    const rect = video.getBoundingClientRect();
    const vw = rect.width || window.innerWidth;
    const vh = rect.height || window.innerHeight;
    const nw = video.videoWidth;
    const nh = video.videoHeight;

    // Exact inverse mapping of CSS object-fit: cover
    const scale = Math.max(vw / nw, vh / nh);
    const dispW = nw * scale;
    const dispH = nh * scale;
    const offX = (vw - dispW) / 2;
    const offY = (vh - dispH) / 2;

    const sx = Math.max(0, Math.round((lensBox.x - offX) / scale));
    const sy = Math.max(0, Math.round((lensBox.y - offY) / scale));
    const sw = Math.max(24, Math.min(nw - sx, Math.round(lensBox.w / scale)));
    const sh = Math.max(24, Math.min(nh - sy, Math.round(lensBox.h / scale)));

    let outW = sw, outH = sh;
    const maxDim = Math.max(outW, outH);
    if (maxDim > 1280) {
      const s = 1280 / maxDim;
      outW = Math.round(outW * s);
      outH = Math.round(outH * s);
    }

    const c = document.createElement('canvas');
    c.width = outW;
    c.height = outH;
    c.getContext('2d').drawImage(video, sx, sy, sw, sh, 0, 0, outW, outH);
    return c.toDataURL('image/jpeg', 0.90);
  }

  function readLensResultBox() {
    const wrap = document.getElementById('ml-lens-result');
    const inp = wrap && wrap.querySelector('textarea, input');
    return inp ? inp.value : '';
  }

  function sendLensRoiRequest(action, reuseLastB64) {
    const b64 = reuseLastB64 && lensLastRoiB64 ? lensLastRoiB64 : captureLensRoiBase64();
    if (!b64) return;
    lensLastRoiB64 = b64;

    const lang = lensModal.querySelector('#ml-lens-lang').value || 'eng_Latn';
    const orient = lensModal.querySelector('#ml-lens-orient').value || 'auto';
    const group = lensModal.querySelector('#ml-lens-group').checked;
    const filterNoise = lensModal.querySelector('#ml-lens-filter').checked;
    const reqId = String(Date.now()) + '_' + Math.floor(Math.random() * 10000);
    lensPendingReqId = reqId;

    const sheet = lensModal.querySelector('#ml-lens-sheet');
    const statusEl = lensModal.querySelector('#ml-sheet-status-text');
    const metaEl = lensModal.querySelector('#ml-sheet-meta');
    const bodyEl = lensModal.querySelector('#ml-sheet-body');
    const footEl = lensModal.querySelector('#ml-sheet-foot');
    const selectBtn = lensModal.querySelector('#ml-btn-select-text');
    const transBtn = lensModal.querySelector('#ml-btn-translate-area');

    selectBtn.disabled = true;
    transBtn.disabled = true;
    sheet.hidden = false;
    statusEl.textContent = action === 'translate' ? 'Translating Area…' : 'Selecting Meetei Mayek…';
    metaEl.innerHTML = '';
    bodyEl.innerHTML = '<div style="color:#94a3b8;font-size:0.88rem;">Reading Meetei Mayek inside your selected box…</div>';
    footEl.innerHTML = '';

    const payloadWrap = document.getElementById('ml-lens-payload');
    const payloadInput = payloadWrap && payloadWrap.querySelector('textarea, input');
    const trigWrap = document.getElementById('ml-lens-trigger');
    const trigBtn = trigWrap && (trigWrap.tagName === 'BUTTON' ? trigWrap : trigWrap.querySelector('button'));

    if (!payloadInput || !trigBtn) {
      selectBtn.disabled = false;
      transBtn.disabled = false;
      statusEl.textContent = 'Bridge Error';
      bodyEl.innerHTML = '<div style="color:#fca5a5;">Could not reach MayekLens backend. Reload page and try again.</div>';
      return;
    }

    const payload = JSON.stringify({
      req_id: reqId,
      action,
      lang,
      orient,
      group_sentences: group,
      filter_noise: filterNoise,
      image_b64: b64,
    });
    setInputValue(payloadInput, payload);
    setTimeout(() => trigBtn.click(), 45);

    if (lensPollTimer) clearInterval(lensPollTimer);
    const started = Date.now();
    lensPollTimer = setInterval(() => {
      if (Date.now() - started > 28000) {
        clearInterval(lensPollTimer);
        selectBtn.disabled = false;
        transBtn.disabled = false;
        statusEl.textContent = 'Timed Out';
        bodyEl.innerHTML = '<div style="color:#fca5a5;">Server took too long. Try selecting a tighter area.</div>';
        return;
      }
      const raw = readLensResultBox();
      if (!raw) return;
      try {
        const res = JSON.parse(raw);
        if (res.req_id !== lensPendingReqId) return;
        clearInterval(lensPollTimer);
        selectBtn.disabled = false;
        transBtn.disabled = false;
        renderLensSheetResult(res);
      } catch (_) {}
    }, 100);
  }

  function escapeHtml(s) {
    return String(s || '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;');
  }

  function copyWithFeedback(btn, text) {
    const orig = btn.textContent;
    const done = () => {
      btn.textContent = 'Copied ✓';
      setTimeout(() => { btn.textContent = orig; }, 1400);
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(done).catch(done);
    } else {
      const ta = document.createElement('textarea');
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      try { document.execCommand('copy'); } catch (_) {}
      ta.remove();
      done();
    }
  }

  function renderLensSheetResult(res) {
    const statusEl = lensModal.querySelector('#ml-sheet-status-text');
    const metaEl = lensModal.querySelector('#ml-sheet-meta');
    const bodyEl = lensModal.querySelector('#ml-sheet-body');
    const footEl = lensModal.querySelector('#ml-sheet-foot');

    const badges = [];
    if (res.angle_deg) badges.push(`<span class="ml-sheet-badge">↻ ${res.angle_deg}°</span>`);
    if (res.confidence > 0) badges.push(`<span class="ml-sheet-badge">${Math.round(res.confidence * 100)}%</span>`);
    if (res.latency_ms > 0) badges.push(`<span class="ml-sheet-badge">${Math.round(res.latency_ms)} ms</span>`);
    metaEl.innerHTML = badges.join('');

    if (!res.ok || !res.mtei) {
      statusEl.textContent = 'No Meetei Mayek Found';
      bodyEl.innerHTML = `<div style="color:#cbd5e1;font-size:0.88rem;">${escapeHtml(res.message || 'No Meetei Mayek text detected inside the selected box. Expand or move the corners over the text and try again.')}</div>`;
      footEl.innerHTML = '';
      return;
    }

    if (res.action === 'translate' && res.translation) {
      statusEl.textContent = 'Translated';
      bodyEl.innerHTML =
        `<div class="ml-sheet-trans">${escapeHtml(res.translation)}</div>` +
        `<div class="ml-sheet-mtei">${escapeHtml(res.mtei)}</div>`;
      footEl.innerHTML =
        `<button type="button" class="ml-sheet-btn ml-sheet-btn--primary" id="ml-copy-trans">Copy Translation</button>` +
        `<button type="button" class="ml-sheet-btn" id="ml-copy-mtei">Copy Mayek</button>`;
      footEl.querySelector('#ml-copy-trans').onclick = (e) => copyWithFeedback(e.currentTarget, res.translation);
      footEl.querySelector('#ml-copy-mtei').onclick = (e) => copyWithFeedback(e.currentTarget, res.mtei);
    } else {
      statusEl.textContent = 'Text Selected';
      bodyEl.innerHTML = `<div class="ml-sheet-mtei">${escapeHtml(res.mtei)}</div>`;
      footEl.innerHTML =
        `<button type="button" class="ml-sheet-btn ml-sheet-btn--primary" id="ml-copy-mtei">Copy Text</button>` +
        `<button type="button" class="ml-sheet-btn" id="ml-translate-selected">Translate</button>`;
      footEl.querySelector('#ml-copy-mtei').onclick = (e) => copyWithFeedback(e.currentTarget, res.mtei);
      footEl.querySelector('#ml-translate-selected').onclick = () => sendLensRoiRequest('translate', true);
    }
  }

  function ensureLensModal() {
    if (lensModal) return lensModal;
    const el = document.createElement('div');
    el.id = 'ml-lens-modal';
    el.className = 'ml-fs-overlay';
    el.hidden = true;
    el.innerHTML = `
      <div class="ml-fs-topbar">
        <button type="button" class="ml-fs-icon-btn" id="ml-lens-close" aria-label="Close camera">✕</button>
        <div class="ml-fs-brand"><span class="ml-fs-brand-dot"></span>MayekLens</div>
        <div class="ml-fs-icon-group">
          <button type="button" class="ml-fs-icon-btn" id="ml-lens-flip" aria-label="Flip camera" title="Switch Camera">⟳</button>
          <button type="button" class="ml-fs-icon-btn" id="ml-lens-gear" aria-label="Lens Settings" title="Settings">⚙</button>
        </div>
      </div>

      <div class="ml-lens-popover" id="ml-lens-popover" hidden>
        <div class="ml-lens-pop-row">
          <label for="ml-lens-lang">Target Language</label>
          <select id="ml-lens-lang">
            <option value="eng_Latn" selected>English</option>
            <option value="mni_Beng">Bengali Script (Manipuri)</option>
            <option value="hin_Deva">Hindi</option>
          </select>
        </div>
        <div class="ml-lens-pop-row">
          <label for="ml-lens-orient">Orientation</label>
          <select id="ml-lens-orient">
            <option value="auto" selected>Auto (Portrait &amp; Landscape)</option>
            <option value="0">Original (0°)</option>
            <option value="90">Rotate 90° CW</option>
            <option value="180">Rotate 180°</option>
            <option value="270">Rotate 270° CW</option>
          </select>
        </div>
        <label class="ml-lens-pop-check"><input type="checkbox" id="ml-lens-group" checked /> Group multi-line sentences</label>
        <label class="ml-lens-pop-check"><input type="checkbox" id="ml-lens-filter" checked /> Filter non-Meetei noise</label>
      </div>

      <div class="ml-fs-stage" id="ml-lens-stage">
        <video class="ml-fs-video" id="ml-lens-video" autoplay playsinline muted></video>
        <div class="ml-lens-error" id="ml-lens-error" hidden></div>

        <div class="ml-reticle" id="ml-lens-reticle">
          <div class="ml-reticle-hint" id="ml-lens-hint">Drag corners to resize area</div>
          <span class="ml-reticle-corner" data-corner="tl"></span>
          <span class="ml-reticle-corner" data-corner="tr"></span>
          <span class="ml-reticle-corner" data-corner="bl"></span>
          <span class="ml-reticle-corner" data-corner="br"></span>
        </div>

        <div class="ml-lens-actions" id="ml-lens-actions">
          <div class="ml-lens-pill-row">
            <button type="button" class="ml-lens-pill" id="ml-btn-select-text">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><path d="M4 7V5a1 1 0 0 1 1-1h2M17 4h2a1 1 0 0 1 1 1v2M20 17v2a1 1 0 0 1-1 1h-2M7 20H5a1 1 0 0 1-1-1v-2M8 9h8M8 13h6M8 17h4"/></svg>
              Select text
            </button>
            <button type="button" class="ml-lens-pill ml-lens-pill--accent" id="ml-btn-translate-area">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="m5 8 6 6M4 14l6-6 2-3M2 5h12M7 2h1M22 22l-5-10-5 10M14 18h6"/></svg>
              Translate
            </button>
          </div>
        </div>

        <div class="ml-lens-sheet" id="ml-lens-sheet" hidden>
          <div class="ml-sheet-head">
            <div class="ml-sheet-status"><span class="ml-fs-brand-dot"></span><span id="ml-sheet-status-text">Selected Text</span></div>
            <div class="ml-sheet-meta">
              <span id="ml-sheet-meta"></span>
              <button type="button" class="ml-sheet-close" id="ml-sheet-close" aria-label="Dismiss">✕</button>
            </div>
          </div>
          <div class="ml-sheet-body" id="ml-sheet-body"></div>
          <div class="ml-sheet-foot" id="ml-sheet-foot"></div>
        </div>
      </div>
    `;
    document.body.appendChild(el);
    lensModal = el;

    const stage = el.querySelector('#ml-lens-stage');
    const reticle = el.querySelector('#ml-lens-reticle');
    const hint = el.querySelector('#ml-lens-hint');
    const popover = el.querySelector('#ml-lens-popover');
    const sheet = el.querySelector('#ml-lens-sheet');

    lensCtrl = attachReticleGestures(
      reticle,
      stage,
      () => lensBox,
      (b) => {
        lensBox = b;
        positionLensActions();
      },
      () => {
        if (hint) hint.style.opacity = '0';
        popover.hidden = true;
        sheet.hidden = true;
      }
    );

    const resetLensBox = () => {
      const sw = stage.clientWidth || window.innerWidth;
      const sh = stage.clientHeight || window.innerHeight;
      const w = Math.round(Math.min(sw * 0.80, 520));
      const h = Math.round(Math.min(sh * 0.36, 320));
      lensCtrl.applyBox({
        x: Math.round((sw - w) / 2),
        y: Math.round(Math.max(76, (sh - h) / 2 - 34)),
        w,
        h,
      });
      positionLensActions();
    };
    el._resetLensBox = resetLensBox;

    el.querySelector('#ml-lens-close').onclick = () => {
      if (lensPollTimer) clearInterval(lensPollTimer);
      stopLensCamera();
      popover.hidden = true;
      sheet.hidden = true;
      el.hidden = true;
    };

    el.querySelector('#ml-lens-flip').onclick = () => {
      lensFacing = lensFacing === 'environment' ? 'user' : 'environment';
      startLensCamera();
    };

    el.querySelector('#ml-lens-gear').onclick = () => {
      popover.hidden = !popover.hidden;
    };

    el.querySelector('#ml-sheet-close').onclick = () => {
      sheet.hidden = true;
    };

    el.querySelector('#ml-btn-select-text').onclick = () => {
      popover.hidden = true;
      sendLensRoiRequest('select', false);
    };

    el.querySelector('#ml-btn-translate-area').onclick = () => {
      popover.hidden = true;
      sendLensRoiRequest('translate', false);
    };

    window.addEventListener('resize', () => {
      if (!el.hidden) requestAnimationFrame(resetLensBox);
    });

    return el;
  }

  function openFullscreenLens() {
    const el = ensureLensModal();
    el.hidden = false;
    requestAnimationFrame(() => {
      el._resetLensBox();
      startLensCamera();
    });
  }

  window.MayekLensUI = {
    openCameraWithCrop,
    openCropFromPhotoInput,
    openFullscreenLens,
  };
})();
</script>
"""

NATIVE_CAMERA_WITH_CROP_JS = "() => window.MayekLensUI && window.MayekLensUI.openCameraWithCrop()"
OPEN_PHOTO_CROP_JS = "() => window.MayekLensUI && window.MayekLensUI.openCropFromPhotoInput()"
OPEN_FULLSCREEN_LENS_JS = "() => window.MayekLensUI && window.MayekLensUI.openFullscreenLens()"
