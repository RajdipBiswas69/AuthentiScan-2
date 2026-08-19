/**
 * ==========================================================================
 * AURA FORENSICS // AI FORENSIC INTELLIGENCE ENGINE (SCRIPT.JS)
 * Pure Vanilla JavaScript Frontend Scripting (No Frameworks, No Backend)
 * ==========================================================================
 */

document.addEventListener('DOMContentLoaded', () => {
  // Init All Modules
  initThemeToggle();
  initBackgroundCanvas();
  initHeroSparkline();
  initDashboardForensics();
  initTeamExpand();
  initModalsAndToasts();
  initMobileNav();
  initSmoothScroll();
  initBitmindStatusCheck();

  const modalCloseBtn = document.getElementById('result-modal-close');
  const modalOverlay = document.getElementById('result-modal-overlay');
  if (modalCloseBtn) modalCloseBtn.addEventListener('click', closeResultModal);
  if (modalOverlay) {
    modalOverlay.addEventListener('click', (e) => {
      if (e.target === modalOverlay) closeResultModal();
    });
  }
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') closeResultModal();
  });
});

/* --------------------------------------------------------------------------
   BitMind config status check — runs once on page load. If the backend's
   BITMIND_API_KEY isn't set (very common cause of "nothing happens when I
   click Analyze": most hosts don't deploy a gitignored .env file, so the
   key never reaches production even though it's in your local backend/.env),
   this shows a hard-to-miss banner instead of every scan silently failing.
   -------------------------------------------------------------------------- */
async function initBitmindStatusCheck() {
  try {
    const res = await fetch('/api/health');
    if (!res.ok) throw new Error(`health check failed (${res.status})`);
    const health = await res.json();
    if (!health.bitmind_configured) {
      showConfigBanner(
        'BitMind API key is not configured on this server — analysis requests will fail. ' +
        'Set BITMIND_API_KEY as a real environment variable on your hosting platform ' +
        '(not just in backend/.env, which most hosts never deploy).'
      );
    }
  } catch (err) {
    // The backend itself may be unreachable (wrong URL, not running, CORS).
    showConfigBanner(
      "Couldn't reach the backend API at all — check that the FastAPI server is running " +
      'and that the frontend is pointed at the right URL.'
    );
  }
}

function showConfigBanner(message) {
  if (document.getElementById('bitmind-config-banner')) return;
  const banner = document.createElement('div');
  banner.id = 'bitmind-config-banner';
  banner.style.cssText = [
    'position:fixed', 'top:0', 'left:0', 'right:0', 'z-index:9999',
    'background:#f59e0b', 'color:#1a1a1a', 'font-weight:600',
    'padding:10px 16px', 'text-align:center', 'font-size:14px',
    'font-family:system-ui,sans-serif', 'box-shadow:0 2px 8px rgba(0,0,0,0.3)',
  ].join(';');
  banner.innerHTML = `<i class="fa-solid fa-triangle-exclamation"></i> ${message}`;
  document.body.prepend(banner);
}

/* ==========================================================================
   1. THEME SWITCHER MODULE
   ========================================================================== */

function initThemeToggle() {
  const themeToggleBtn = document.getElementById('theme-toggle');
  if (!themeToggleBtn) return;

  // Read saved preference or default to dark
  const savedTheme = localStorage.getItem('aura-theme') || 'dark';
  document.documentElement.setAttribute('data-theme', savedTheme);

  themeToggleBtn.addEventListener('click', () => {
    const currentTheme = document.documentElement.getAttribute('data-theme');
    const newTheme = currentTheme === 'dark' ? 'light' : 'dark';

    document.documentElement.setAttribute('data-theme', newTheme);
    localStorage.setItem('aura-theme', newTheme);

    showToast(`Switched to ${newTheme === 'dark' ? 'Night Black Dark' : 'Clean Light'} Mode`, 'fa-palette');
  });
}

/* ==========================================================================
   2. AURORA & PARTICLE NETWORK CANVAS BACKGROUND
   ========================================================================== */

function initBackgroundCanvas() {
  const canvas = document.getElementById('bg-canvas');
  if (!canvas) return;

  const ctx = canvas.getContext('2d');
  let width, height;
  let particles = [];
  const particleCount = 45;

  function resize() {
    width = canvas.width = window.innerWidth;
    height = canvas.height = window.innerHeight;
  }

  window.addEventListener('resize', resize);
  resize();

  // Particle Constructor
  class Particle {
    constructor() {
      this.reset();
    }

    reset() {
      this.x = Math.random() * width;
      this.y = Math.random() * height;
      this.vx = (Math.random() - 0.5) * 0.4;
      this.vy = (Math.random() - 0.5) * 0.4;
      this.radius = Math.random() * 2 + 1;
      this.alpha = Math.random() * 0.5 + 0.2;
    }

    update() {
      this.x += this.vx;
      this.y += this.vy;

      if (this.x < 0 || this.x > width) this.vx *= -1;
      if (this.y < 0 || this.y > height) this.vy *= -1;
    }

    draw() {
      const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
      ctx.beginPath();
      ctx.arc(this.x, this.y, this.radius, 0, Math.PI * 2);
      ctx.fillStyle = isDark
        ? `rgba(99, 102, 241, ${this.alpha})`
        : `rgba(79, 70, 229, ${this.alpha * 0.6})`;
      ctx.fill();
    }
  }

  // Initialize Particles
  for (let i = 0; i < particleCount; i++) {
    particles.push(new Particle());
  }

  // Animation Loop
  function animate() {
    ctx.clearRect(0, 0, width, height);
    const isDark = document.documentElement.getAttribute('data-theme') === 'dark';

    // Draw connecting filaments between close particles
    for (let i = 0; i < particles.length; i++) {
      particles[i].update();
      particles[i].draw();

      for (let j = i + 1; j < particles.length; j++) {
        const dx = particles[i].x - particles[j].x;
        const dy = particles[i].y - particles[j].y;
        const dist = Math.sqrt(dx * dx + dy * dy);

        if (dist < 130) {
          ctx.beginPath();
          ctx.moveTo(particles[i].x, particles[i].y);
          ctx.lineTo(particles[j].x, particles[j].y);
          const alpha = (1 - dist / 130) * 0.18;
          ctx.strokeStyle = isDark
            ? `rgba(6, 182, 212, ${alpha})`
            : `rgba(37, 99, 235, ${alpha})`;
          ctx.lineWidth = 0.8;
          ctx.stroke();
        }
      }
    }

    requestAnimationFrame(animate);
  }

  animate();
}

/* ==========================================================================
   3. HERO HUD SPARKLINE GENERATOR
   ========================================================================== */

function initHeroSparkline() {
  const container = document.getElementById('hero-sparkline');
  if (!container) return;

  // Draw small inline SVG sparkline
  const points = [12, 18, 15, 25, 22, 38, 29, 45, 32, 50, 42, 60, 58, 70, 64, 85, 92];
  const width = 120;
  const height = 28;
  const max = Math.max(...points);
  
  let pathD = `M 0 ${height - (points[0] / max) * height}`;
  points.forEach((val, i) => {
    const x = (i / (points.length - 1)) * width;
    const y = height - (val / max) * height;
    pathD += ` L ${x} ${y}`;
  });

  container.innerHTML = `
    <svg width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" fill="none">
      <path d="${pathD}" stroke="var(--accent-cyan)" stroke-width="2" stroke-linecap="round"/>
    </svg>
  `;

  // Demo Preset Button in Hero — loads a real sample image, then scans it
  const demoBtn = document.getElementById('btn-demo-preset');
  if (demoBtn) {
    demoBtn.addEventListener('click', () => {
      showToast('Loading a sample image into the Image card…', 'fa-bolt');
      document.getElementById('dashboard')?.scrollIntoView({ behavior: 'smooth' });

      // Load a real sample first (honest: not a canned fake result), then scan it
      setTimeout(() => {
        document.getElementById('btn-sample-image')?.click();
        setTimeout(() => {
          document.getElementById('btn-detect-image')?.click();
        }, 900);
      }, 600);
    });
  }
}

/* ==========================================================================
   4. DASHBOARD FORENSIC MODULES (CARD 1, 2, 3, 4)
   ========================================================================== */

/* ==========================================================================
   4. DASHBOARD FORENSIC MODULES (CARD 1, 2, 3, 4) — REAL BACKEND INTEGRATION
   ==========================================================================
   Every "Detect" button below calls the FastAPI backend in ../backend
   (mounted at /api/*) and renders the ACTUAL model/heuristic output —
   nothing here is simulated or randomized.
   ========================================================================== */

/* ---- Shared fetch helpers -------------------------------------------- */
async function apiPostForm(url, formData) {
  const res = await fetch(url, { method: 'POST', body: formData });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const errJson = await res.json();
      if (errJson.detail) detail = errJson.detail;
    } catch (_) { /* response wasn't JSON */ }
    throw new Error(detail);
  }
  return res.json();
}

async function apiPostJson(url, obj) {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(obj),
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const errJson = await res.json();
      if (errJson.detail) detail = errJson.detail;
    } catch (_) { /* response wasn't JSON */ }
    throw new Error(detail);
  }
  return res.json();
}

/* Maps the normalized verdict enum to the exact wording BitMind itself
   uses for results: "AI Generated" / "Not AI Generated" (kept uppercase
   here to match this UI's existing badge/stat styling). */
function verdictLabel(verdict) {
  if (verdict === 'AI_GENERATED') return 'AI GENERATED';
  if (verdict === 'UNCERTAIN') return 'UNCERTAIN';
  return 'NOT AI GENERATED';
}

/* --------------------------------------------------------------------------
   RESULT MODAL — clean post-scan popup (badge + ring + confidence +
   similarity/media-type stats). Fed directly from the normalized BitMind
   response (services/detection_service.py) — confidence and similarity
   are always whatever BitMind actually returned for this file, never a
   hardcoded number.
   -------------------------------------------------------------------------- */
const RING_CIRCUMFERENCE = 615.75; // 2 * PI * 98, matches the SVG r=98

function openResultModal(data) {
  const overlay = document.getElementById('result-modal-overlay');
  if (!overlay) return;

  const verdict = data.verdict; // 'REAL' | 'AI_GENERATED' | 'UNCERTAIN'
  const confidence = typeof data.confidence === 'number' ? data.confidence : 0;
  const similarity = typeof data.details?.similarity === 'number' ? data.details.similarity * 100 : 0;

  const stateClass = verdict === 'AI_GENERATED' ? 'is-ai' : (verdict === 'UNCERTAIN' ? 'is-uncertain' : 'is-real');
  const realWord = data.media_type === 'text' ? 'HUMAN' : 'REAL';
  const ringWord = verdict === 'AI_GENERATED' ? 'AI' : (verdict === 'UNCERTAIN' ? 'UNSURE' : realWord);

  const badge = document.getElementById('result-modal-badge');
  const badgeText = document.getElementById('result-modal-badge-text');
  badge.className = `result-modal-badge ${stateClass}`;
  badgeText.innerText = verdictLabel(verdict).replace('AI GENERATED', 'AI Generated').replace('NOT AI GENERATED', 'Not AI Generated').replace('UNCERTAIN', 'Uncertain');

  const ringFill = document.getElementById('result-modal-ring-fill');
  ringFill.className = `result-modal-ring-fill ${stateClass}`;
  const offset = RING_CIRCUMFERENCE * (1 - Math.min(100, Math.max(0, confidence)) / 100);
  // Set a starting offset first (no fill) then animate to the real value on
  // the next frame so the ring visibly draws in rather than snapping.
  ringFill.style.transition = 'none';
  ringFill.style.strokeDashoffset = String(RING_CIRCUMFERENCE);
  requestAnimationFrame(() => {
    ringFill.style.transition = '';
    ringFill.style.strokeDashoffset = String(offset);
  });

  const ringWordEl = document.getElementById('result-modal-ring-word');
  ringWordEl.className = `result-modal-ring-word ${stateClass}`;
  ringWordEl.innerText = ringWord;

  document.getElementById('result-modal-ring-pct').innerText = confidence.toFixed(0);

  const similarityStat = document.getElementById('result-modal-similarity')?.closest('.result-modal-stat');
  if (data.media_type === 'text') {
    // Text results have no "similarity to known AI samples" concept —
    // show word count instead rather than a meaningless 0.0%.
    if (similarityStat) {
      similarityStat.querySelector('.result-modal-stat-label').innerText = 'WORD COUNT';
      similarityStat.querySelector('.result-modal-stat-value').innerHTML =
        `<span>${data.details?.word_count ?? '—'}</span>`;
      similarityStat.querySelector('.result-modal-stat-sub').innerText = 'Words analyzed';
    }
  } else {
    if (similarityStat) {
      similarityStat.querySelector('.result-modal-stat-label').innerText = 'SIMILARITY';
      similarityStat.querySelector('.result-modal-stat-value').innerHTML =
        `<span id="result-modal-similarity">${similarity.toFixed(1)}</span><span class="result-modal-stat-pct">%</span>`;
      similarityStat.querySelector('.result-modal-stat-sub').innerText = 'Match to known AI samples';
    }
  }

  document.getElementById('result-modal-media-type').innerText =
    data.media_type.charAt(0).toUpperCase() + data.media_type.slice(1);
  document.getElementById('result-modal-provider-sub').innerText = `Analyzed via ${data.provider} API`;

  overlay.classList.remove('hidden');
}

function closeResultModal() {
  const overlay = document.getElementById('result-modal-overlay');
  if (overlay) overlay.classList.add('hidden');
}

/* Sets a badge-status element's class + inner HTML from a verdict label.
   Accepts the legacy 'FAKE'/'REAL' convention as well as the BitMind
   normalized schema's 'AI_GENERATED' / 'REAL' / 'UNCERTAIN'. */
function setStatusBadge(el, label, confidence, fakeText, realText, uncertainText) {
  if (!el) return;
  const isFake = label === 'FAKE' || label === 'AI_GENERATED';
  const isUncertain = label === 'UNCERTAIN';
  // Text-only badge — the confidence number is already shown big and clear
  // inside the result ring right below, so it doesn't need to repeat here.

  if (isUncertain) {
    el.className = 'badge-status status-uncertain';
    el.innerHTML = `<i class="fa-solid fa-circle-question me-1"></i> ${uncertainText || 'UNCERTAIN'}`;
    return;
  }
  el.className = 'badge-status ' + (isFake ? 'status-danger' : 'status-human');
  const icon = isFake ? 'fa-triangle-exclamation' : 'fa-circle-check';
  el.innerHTML = `<i class="fa-solid ${icon} me-1"></i> ${isFake ? fakeText : realText}`;
}

/* Renders a list of Verdict.reasons strings as diagnostic chips */
function renderChips(container, reasons) {
  if (!container) return;
  container.innerHTML = '';
  (reasons || []).slice(0, 6).forEach((r) => {
    const chip = document.createElement('span');
    chip.className = 'chip';
    chip.innerHTML = `<i class="fa-solid fa-check me-1"></i> ${escapeHtml(r)}`;
    container.appendChild(chip);
  });
}

function escapeHtml(str) {
  const div = document.createElement('div');
  div.innerText = str;
  return div.innerHTML;
}

function initDashboardForensics() {
  // BitMind (the sole detection provider now — see backend/services/
  // bitmind_service.py) does not publish an audio-detection endpoint.
  // Rather than let someone upload a file and wait just to get a toast,
  // the audio badge says so up front. The Detect button still works and
  // will show the same honest message if clicked.
  const audioBadge = document.getElementById('badge-audio-status');
  if (audioBadge) {
    audioBadge.className = 'badge-status status-uncertain';
    audioBadge.innerHTML = '<i class="fa-solid fa-circle-info me-1"></i> AUDIO ANALYSIS UNAVAILABLE';
  }

  /* ------------------------------------------------
     CARD 1: IMAGE DETECTION
     ------------------------------------------------ */
  const dropZoneImg = document.getElementById('drop-zone-image');
  const fileInputImg = document.getElementById('file-input-image');
  const uploadBtnImg = document.getElementById('btn-upload-image');
  const webcamBtnImg = document.getElementById('btn-webcam-image');
  const sampleBtnImg = document.getElementById('btn-sample-image');
  const detectBtnImg = document.getElementById('btn-detect-image');
  const previewImgContainer = document.getElementById('preview-image-container');
  const imgPreviewTarget = document.getElementById('img-preview-target');
  const removeImgBtn = document.getElementById('btn-remove-img');
  const webcamViewport = document.getElementById('webcam-viewport-image');
  const closeWebcamBtn = document.getElementById('btn-close-webcam');
  const captureWebcamBtn = document.getElementById('btn-capture-webcam');
  const webcamVideoFeed = document.getElementById('webcam-video-feed');

  let selectedImageBlob = null; // File or Blob currently queued for analysis
  let webcamStream = null;

  if (uploadBtnImg && fileInputImg) {
    uploadBtnImg.addEventListener('click', () => fileInputImg.click());
  }

  if (fileInputImg) {
    fileInputImg.addEventListener('change', (e) => {
      const file = e.target.files[0];
      if (file) {
        selectedImageBlob = file;
        displayImagePreview(URL.createObjectURL(file));
      }
    });
  }

  if (dropZoneImg) {
    ['dragenter', 'dragover'].forEach((eventName) => {
      dropZoneImg.addEventListener(eventName, (e) => {
        e.preventDefault();
        dropZoneImg.classList.add('drag-over');
      });
    });

    ['dragleave', 'drop'].forEach((eventName) => {
      dropZoneImg.addEventListener(eventName, (e) => {
        e.preventDefault();
        dropZoneImg.classList.remove('drag-over');
      });
    });

    dropZoneImg.addEventListener('drop', (e) => {
      const file = e.dataTransfer.files[0];
      if (file && file.type.startsWith('image/')) {
        selectedImageBlob = file;
        displayImagePreview(URL.createObjectURL(file));
      }
    });
  }

  function displayImagePreview(src) {
    if (imgPreviewTarget && previewImgContainer) {
      imgPreviewTarget.src = src;
      previewImgContainer.classList.remove('hidden');
      webcamViewport?.classList.add('hidden');
      stopWebcam();
      showToast('Image loaded into forensic inspector preview', 'fa-image');
    }
  }

  if (removeImgBtn) {
    removeImgBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      previewImgContainer?.classList.add('hidden');
      if (fileInputImg) fileInputImg.value = '';
      selectedImageBlob = null;
    });
  }

  // Sample Image — fetches a real photo and runs it through real detection
  // (not a hardcoded fake result) so the "Load Sample" button is honest.
  if (sampleBtnImg) {
    sampleBtnImg.addEventListener('click', async () => {
      try {
        const sampleUrl = `https://picsum.photos/seed/aura${Date.now()}/640/480`;
        const res = await fetch(sampleUrl);
        if (!res.ok) throw new Error('Could not fetch sample image');
        const blob = await res.blob();
        selectedImageBlob = new File([blob], 'sample.jpg', { type: blob.type || 'image/jpeg' });
        displayImagePreview(URL.createObjectURL(selectedImageBlob));
      } catch (err) {
        showToast('Could not load a sample image — check your connection', 'fa-triangle-exclamation');
      }
    });
  }

  // Real webcam capture via getUserMedia (not a decorative fake avatar)
  async function startWebcam() {
    try {
      webcamStream = await navigator.mediaDevices.getUserMedia({ video: true });
      if (webcamVideoFeed) webcamVideoFeed.srcObject = webcamStream;
      showToast('Webcam feed active', 'fa-camera');
    } catch (err) {
      showToast('Could not access webcam — check browser permissions', 'fa-triangle-exclamation');
      webcamViewport?.classList.add('hidden');
    }
  }

  function stopWebcam() {
    if (webcamStream) {
      webcamStream.getTracks().forEach((t) => t.stop());
      webcamStream = null;
    }
  }

  if (webcamBtnImg && webcamViewport) {
    webcamBtnImg.addEventListener('click', () => {
      previewImgContainer?.classList.add('hidden');
      webcamViewport.classList.toggle('hidden');
      if (!webcamViewport.classList.contains('hidden')) {
        startWebcam();
      } else {
        stopWebcam();
      }
    });
  }

  if (closeWebcamBtn && webcamViewport) {
    closeWebcamBtn.addEventListener('click', () => {
      webcamViewport.classList.add('hidden');
      stopWebcam();
    });
  }

  if (captureWebcamBtn && webcamVideoFeed) {
    captureWebcamBtn.addEventListener('click', () => {
      const canvas = document.createElement('canvas');
      canvas.width = webcamVideoFeed.videoWidth || 640;
      canvas.height = webcamVideoFeed.videoHeight || 480;
      const ctx = canvas.getContext('2d');
      ctx.drawImage(webcamVideoFeed, 0, 0, canvas.width, canvas.height);
      canvas.toBlob((blob) => {
        if (!blob) return;
        selectedImageBlob = new File([blob], 'webcam-capture.jpg', { type: 'image/jpeg' });
        webcamViewport.classList.add('hidden');
        stopWebcam();
        displayImagePreview(URL.createObjectURL(selectedImageBlob));
      }, 'image/jpeg', 0.92);
    });
  }

  if (detectBtnImg) {
    detectBtnImg.addEventListener('click', () => {
      triggerScanAnimation(detectBtnImg, async () => {
        if (!selectedImageBlob) {
          showToast('Upload, capture, or load a sample image first', 'fa-circle-info');
          return;
        }
        const formData = new FormData();
        formData.append('file', selectedImageBlob);
        const data = await apiPostForm('/api/detect/image', formData);
        renderImageResult(data);
      });
    });
  }

  // Renders the normalized BitMind result:
  // { success, media_type, verdict, confidence, provider, processing_time, details, evidence }
  function renderImageResult(data) {
    const radialVal = document.getElementById('radial-img-val');
    const radialCircle = document.getElementById('radial-img-circle');
    const badgeStatus = document.getElementById('badge-img-status');
    const riskBar = document.getElementById('risk-bar-image');
    const detailMethod = document.getElementById('detail-img-method');
    const detailFacecount = document.getElementById('detail-img-facecount');
    const detailExif = document.getElementById('detail-img-exif');
    const chipsContainer = document.getElementById('diagnostic-chips-image');
    const faceGrid = document.getElementById('face-breakdown-image');

    const verdict = data.verdict; // 'REAL' | 'AI_GENERATED' | 'UNCERTAIN'
    const confidence = data.confidence; // 0-100

    if (radialVal) radialVal.innerText = `${confidence.toFixed(1)}%`;
    if (radialCircle) {
      const circumference = 263.8;
      const offset = circumference * (1 - Math.min(100, confidence) / 100);
      radialCircle.style.strokeDashoffset = String(offset);
    }
    setStatusBadge(badgeStatus, verdict, confidence, 'AI GENERATED', 'NOT AI GENERATED', 'UNCERTAIN');
    if (riskBar) riskBar.style.width = `${Math.min(100, confidence)}%`;

    if (detailMethod) detailMethod.innerText = `${data.provider} Detection API`;
    if (detailFacecount) detailFacecount.innerText = data.provider;
    if (detailExif) detailExif.innerText = `${data.processing_time.toFixed(2)}s`;

    renderChips(chipsContainer, data.evidence || []);

    // No annotated/overlay image comes back from BitMind — keep showing
    // the original uploaded preview as-is (don't overwrite it).

    // Per-face breakdown was a local-model-only feature; BitMind's result
    // is a single whole-image verdict, so this section is hidden now.
    if (faceGrid) {
      faceGrid.innerHTML = '';
      faceGrid.classList.add('hidden');
    }

    showToast(
      `Image Forensics Complete: ${verdictLabel(verdict)} (${confidence.toFixed(1)}%) via ${data.provider} in ${data.processing_time.toFixed(2)}s`,
      verdict === 'AI_GENERATED' ? 'fa-shield-virus' : 'fa-circle-check'
    );
    openResultModal(data);
  }

  /* ------------------------------------------------
     CARD 2: VIDEO DETECTION
     ------------------------------------------------ */
  const dropZoneVideo = document.getElementById('drop-zone-video');
  const fileInputVideo = document.getElementById('file-input-video');
  const uploadBtnVideo = document.getElementById('btn-upload-video');
  const sampleBtnVideo = document.getElementById('btn-sample-video');
  const cameraBtnVideo = document.getElementById('btn-camera-video');
  const detectBtnVideo = document.getElementById('btn-detect-video');
  const previewVideoContainer = document.getElementById('preview-video-container');
  const removeVideoBtn = document.getElementById('btn-remove-video');

  let selectedVideoBlob = null;

  if (uploadBtnVideo && fileInputVideo) {
    uploadBtnVideo.addEventListener('click', () => fileInputVideo.click());
  }

  if (fileInputVideo) {
    fileInputVideo.addEventListener('change', (e) => {
      const file = e.target.files[0];
      if (file) {
        selectedVideoBlob = file;
        previewVideoContainer?.classList.remove('hidden');
        showToast('Video clip loaded for frame keyframe analysis', 'fa-film');
      }
    });
  }

  if (dropZoneVideo) {
    ['dragenter', 'dragover'].forEach((eventName) => {
      dropZoneVideo.addEventListener(eventName, (e) => {
        e.preventDefault();
        dropZoneVideo.classList.add('drag-over');
      });
    });
    ['dragleave', 'drop'].forEach((eventName) => {
      dropZoneVideo.addEventListener(eventName, (e) => {
        e.preventDefault();
        dropZoneVideo.classList.remove('drag-over');
      });
    });
    dropZoneVideo.addEventListener('drop', (e) => {
      const file = e.dataTransfer.files[0];
      if (file && file.type.startsWith('video/')) {
        selectedVideoBlob = file;
        previewVideoContainer?.classList.remove('hidden');
        showToast('Video clip loaded for frame keyframe analysis', 'fa-film');
      }
    });
  }

  if (sampleBtnVideo) {
    sampleBtnVideo.addEventListener('click', () => {
      showToast('No bundled sample video in this build — please upload your own clip', 'fa-circle-info');
    });
  }

  if (cameraBtnVideo) {
    cameraBtnVideo.addEventListener('click', () => {
      showToast("Live stream analysis isn't available in this build — upload a video file instead", 'fa-circle-info');
    });
  }

  if (removeVideoBtn) {
    removeVideoBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      previewVideoContainer?.classList.add('hidden');
      if (fileInputVideo) fileInputVideo.value = '';
      selectedVideoBlob = null;
    });
  }

  if (detectBtnVideo) {
    detectBtnVideo.addEventListener('click', () => {
      triggerScanAnimation(detectBtnVideo, async () => {
        if (!selectedVideoBlob) {
          showToast('Upload a video clip first', 'fa-circle-info');
          return;
        }
        const formData = new FormData();
        formData.append('file', selectedVideoBlob);
        formData.append('num_frames', '8');
        const data = await apiPostForm('/api/detect/video', formData);
        renderVideoResult(data);
      });
    });
  }

  // Renders the normalized BitMind video result. BitMind returns one
  // whole-clip verdict (not per-frame data), so the frame timeline/gallery
  // — which was a local-model-only feature — is hidden rather than faked.
  function renderVideoResult(data) {
    const badgeStatus = document.getElementById('badge-video-status');
    const statFlagged = document.getElementById('stat-video-flagged');
    const statFlaggedSub = document.getElementById('stat-video-flagged-sub');
    const statConfidence = document.getElementById('stat-video-confidence');
    const statConfidenceSub = document.getElementById('stat-video-confidence-sub');
    const statDuration = document.getElementById('stat-video-duration');
    const statDurationSub = document.getElementById('stat-video-duration-sub');
    const chipsContainer = document.getElementById('diagnostic-chips-video');
    const timelineWrapper = document.querySelector('.timeline-wrapper');
    const frameGallery = document.getElementById('frame-gallery-video');

    const verdict = data.verdict; // 'REAL' | 'AI_GENERATED' | 'UNCERTAIN'
    const confidence = data.confidence; // 0-100

    setStatusBadge(badgeStatus, verdict, confidence, 'AI GENERATED', 'NOT AI GENERATED', 'UNCERTAIN');

    if (statFlagged) statFlagged.innerText = verdictLabel(verdict);
    if (statFlaggedSub) statFlaggedSub.innerText = `via ${data.provider}`;
    if (statConfidence) statConfidence.innerText = `${confidence.toFixed(1)}%`;
    if (statConfidenceSub) statConfidenceSub.innerText = 'Detection confidence';
    if (statDuration) statDuration.innerText = `${data.processing_time.toFixed(2)}s`;
    if (statDurationSub) statDurationSub.innerText = 'Analysis time';

    renderChips(chipsContainer, data.evidence || []);

    // Per-frame timeline/gallery were local-model-only features — hide them.
    if (timelineWrapper) timelineWrapper.classList.add('hidden');
    if (frameGallery) {
      frameGallery.innerHTML = '';
      frameGallery.classList.add('hidden');
    }

    showToast(
      `Video Forensics Complete: ${verdictLabel(verdict)} (${confidence.toFixed(1)}%) via ${data.provider}`,
      'fa-video'
    );
    openResultModal(data);
  }

  /* ------------------------------------------------
     CARD 3: AUDIO DETECTION & WAVE CANVAS
     ------------------------------------------------ */
  const uploadBtnAudio = document.getElementById('btn-upload-audio');
  const fileInputAudio = document.getElementById('file-input-audio');
  const micBtnAudio = document.getElementById('btn-mic-audio');
  const sampleBtnAudio = document.getElementById('btn-sample-audio');
  const detectBtnAudio = document.getElementById('btn-detect-audio');
  const audioWaveBox = document.getElementById('audio-wave-box');
  const waveformCanvas = document.getElementById('waveform-canvas');
  let isRecordingMic = false;
  let waveAnimId = null;
  let selectedAudioBlob = null;
  let mediaRecorder = null;
  let micStream = null;
  let recordedChunks = [];

  if (uploadBtnAudio && fileInputAudio) {
    uploadBtnAudio.addEventListener('click', () => fileInputAudio.click());
  }

  if (fileInputAudio) {
    fileInputAudio.addEventListener('change', (e) => {
      const file = e.target.files[0];
      if (file) {
        selectedAudioBlob = file;
        audioWaveBox?.classList.add('active');
        startWaveformAnimation();
        showToast('Audio track loaded for spectral voice inspection', 'fa-waveform');
      }
    });
  }

  if (sampleBtnAudio) {
    sampleBtnAudio.addEventListener('click', () => {
      showToast('No bundled sample audio in this build — please upload or record your own', 'fa-circle-info');
    });
  }

  // Real microphone recording via MediaRecorder (not a fake toggle)
  if (micBtnAudio) {
    micBtnAudio.addEventListener('click', async () => {
      isRecordingMic = !isRecordingMic;
      if (isRecordingMic) {
        try {
          micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
          recordedChunks = [];
          mediaRecorder = new MediaRecorder(micStream);
          mediaRecorder.ondataavailable = (e) => {
            if (e.data.size > 0) recordedChunks.push(e.data);
          };
          mediaRecorder.onstop = () => {
            const blob = new Blob(recordedChunks, { type: 'audio/webm' });
            selectedAudioBlob = new File([blob], 'mic-recording.webm', { type: 'audio/webm' });
            micStream?.getTracks().forEach((t) => t.stop());
            showToast('Recording captured — ready to analyze', 'fa-microphone-lines');
          };
          mediaRecorder.start();
          audioWaveBox?.classList.add('active');
          startWaveformAnimation();
          micBtnAudio.classList.add('btn-primary');
          micBtnAudio.classList.remove('btn-outline');
          showToast('Live Microphone Recording Active...', 'fa-circle-dot');
        } catch (err) {
          isRecordingMic = false;
          showToast('Could not access microphone — check browser permissions', 'fa-triangle-exclamation');
        }
      } else {
        if (mediaRecorder && mediaRecorder.state !== 'inactive') mediaRecorder.stop();
        audioWaveBox?.classList.remove('active');
        stopWaveformAnimation();
        micBtnAudio.classList.remove('btn-primary');
        micBtnAudio.classList.add('btn-outline');
        showToast('Microphone Recording Stopped', 'fa-stop');
      }
    });
  }

  function startWaveformAnimation() {
    if (!waveformCanvas) return;
    const ctx = waveformCanvas.getContext('2d');
    let step = 0;

    function renderWave() {
      ctx.clearRect(0, 0, waveformCanvas.width, waveformCanvas.height);
      ctx.beginPath();
      ctx.lineWidth = 2;
      ctx.strokeStyle = '#06B6D4';

      const width = waveformCanvas.width;
      const height = waveformCanvas.height;
      const centerY = height / 2;

      for (let x = 0; x < width; x += 4) {
        const sine = Math.sin((x + step) * 0.05) * 15;
        const sine2 = Math.cos((x + step * 2) * 0.08) * 10;
        const y = centerY + sine + sine2;

        if (x === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      step += 3;
      waveAnimId = requestAnimationFrame(renderWave);
    }

    renderWave();
  }

  function stopWaveformAnimation() {
    if (waveAnimId) cancelAnimationFrame(waveAnimId);
  }

  if (detectBtnAudio) {
    detectBtnAudio.addEventListener('click', () => {
      triggerScanAnimation(detectBtnAudio, async () => {
        if (!selectedAudioBlob) {
          showToast('Upload an audio file or record your voice first', 'fa-circle-info');
          return;
        }
        const formData = new FormData();
        formData.append('file', selectedAudioBlob);
        const data = await apiPostForm('/api/detect/audio', formData);
        renderAudioResult(data);
      });
    });
  }

  function renderAudioResult(data) {
    const badgeStatus = document.getElementById('badge-audio-status');
    const confVal = document.getElementById('metric-audio-confidence-val');
    const confFill = document.getElementById('metric-audio-confidence-fill');
    const flatVal = document.getElementById('metric-audio-flatness-val');
    const flatFill = document.getElementById('metric-audio-flatness-fill');
    const hfVal = document.getElementById('metric-audio-highfreq-val');
    const hfFill = document.getElementById('metric-audio-highfreq-fill');
    const chipsContainer = document.getElementById('diagnostic-chips-audio');
    const specImg = document.getElementById('audio-spectrogram-img');

    const v = data.verdict;
    setStatusBadge(badgeStatus, v.label, v.confidence, 'SYNTHETIC VOICE', 'LIKELY AUTHENTIC');

    if (confVal) confVal.innerText = v.is_heuristic
      ? `${v.confidence.toFixed(1)}% (Heuristic)`
      : `${v.confidence.toFixed(1)}%`;
    if (confFill) confFill.style.width = `${v.confidence}%`;

    const flatnessPct = Math.min(100, data.spectral_flatness * 100);
    if (flatVal) flatVal.innerText = data.spectral_flatness.toFixed(3);
    if (flatFill) flatFill.style.width = `${flatnessPct}%`;

    const hfPct = Math.min(100, data.high_freq_energy_ratio * 100);
    if (hfVal) hfVal.innerText = `${(data.high_freq_energy_ratio * 100).toFixed(1)}%`;
    if (hfFill) hfFill.style.width = `${hfPct}%`;

    renderChips(
      chipsContainer,
      v.is_heuristic
        ? ['⚠ Heuristic Result — not a trained AI model', ...v.reasons, ...data.metadata.reasons]
        : [...v.reasons, ...data.metadata.reasons]
    );

    if (specImg && data.spectrogram_image) {
      specImg.src = data.spectrogram_image;
      specImg.classList.remove('hidden');
    }

    showToast(`Voice Forensics Complete: ${v.label} (${v.confidence.toFixed(1)}%) in ${data.elapsed_sec}s`, 'fa-waveform');
  }

  /* ------------------------------------------------
     CARD 4: NEWS / TEXT CREDIBILITY DETECTION
     ------------------------------------------------ */
  const articleInput = document.getElementById('article-input');
  const charNumSpan = document.getElementById('char-num');
  const pasteArticleBtn = document.getElementById('btn-paste-article');
  const clearArticleBtn = document.getElementById('btn-clear-article');
  const sampleAiArticleBtn = document.getElementById('btn-sample-article-ai'); // now "Clickbait Sample"
  const sampleHumanArticleBtn = document.getElementById('btn-sample-article-human'); // now "Well-Sourced Sample"
  const detectBtnText = document.getElementById('btn-detect-text');

  if (articleInput && charNumSpan) {
    articleInput.addEventListener('input', () => {
      charNumSpan.innerText = articleInput.value.length.toLocaleString();
    });
  }

  if (clearArticleBtn && articleInput && charNumSpan) {
    clearArticleBtn.addEventListener('click', () => {
      articleInput.value = '';
      charNumSpan.innerText = '0';
      showToast('Article text area cleared', 'fa-trash');
    });
  }

  if (pasteArticleBtn && articleInput && charNumSpan) {
    pasteArticleBtn.addEventListener('click', async () => {
      try {
        const clip = await navigator.clipboard.readText();
        if (clip) {
          articleInput.value = clip;
          charNumSpan.innerText = clip.length.toLocaleString();
          showToast('Pasted clipboard text into inspection field', 'fa-paste');
        }
      } catch (err) {
        showToast('Clipboard access denied — paste manually with Ctrl/Cmd+V', 'fa-circle-info');
      }
    });
  }

  if (sampleAiArticleBtn && articleInput && charNumSpan) {
    sampleAiArticleBtn.addEventListener('click', () => {
      const sample = "In today's rapidly evolving digital landscape, it is important to note that artificial intelligence has become an increasingly significant force across numerous industries. Furthermore, organizations must carefully consider the multifaceted implications of these technological advancements. In conclusion, the integration of AI-driven solutions represents a pivotal opportunity for businesses seeking to enhance operational efficiency and drive sustainable growth.";
      articleInput.value = sample;
      charNumSpan.innerText = sample.length.toLocaleString();
      showToast('Loaded a sample AI-style paragraph (illustrative only)', 'fa-robot');
    });
  }

  if (sampleHumanArticleBtn && articleInput && charNumSpan) {
    sampleHumanArticleBtn.addEventListener('click', () => {
      const sample = "I almost didn't go to the concert. My car wouldn't start, so I ended up biking six miles in the rain, arriving soaked and twenty minutes late. Somehow that made it better — I remember laughing about it with a stranger in line who'd had an even worse commute, and we ended up sharing a seat for the whole first set.";
      articleInput.value = sample;
      charNumSpan.innerText = sample.length.toLocaleString();
      showToast('Loaded a sample human-style paragraph (illustrative only)', 'fa-pen-nib');
    });
  }

  if (detectBtnText) {
    detectBtnText.addEventListener('click', () => {
      triggerScanAnimation(detectBtnText, async () => {
        const textVal = articleInput?.value.trim() || '';
        if (!textVal) {
          showToast('Paste some text to analyze first', 'fa-circle-info');
          return;
        }
        if (textVal.length < 200) {
          showToast(`Please provide at least 200 characters for a reliable result (currently ${textVal.length}).`, 'fa-circle-info');
          return;
        }
        const data = await apiPostJson('/api/detect/text', { text: textVal });
        renderTextResult(data);
      });
    });
  }

  // Renders the normalized BitMind text result:
  // { success, media_type: 'text', verdict, confidence, provider,
  //   processing_time, details: { is_ai, raw_verdict, word_count }, evidence }
  function renderTextResult(data) {
    const badgeStatus = document.getElementById('badge-text-status');
    const wordCountVal = document.getElementById('perplexity-val');
    const wordCountSub = document.getElementById('perplexity-sub');
    const timeVal = document.getElementById('burstiness-val');
    const timeSub = document.getElementById('burstiness-sub');
    const chipsContainer = document.getElementById('diagnostic-chips-text');

    const verdict = data.verdict; // 'REAL' | 'AI_GENERATED' | 'UNCERTAIN'
    const confidence = data.confidence; // 0-100

    setStatusBadge(badgeStatus, verdict, confidence, 'AI GENERATED', 'HUMAN WRITTEN', 'UNCERTAIN');

    if (wordCountVal) wordCountVal.innerText = String(data.details?.word_count ?? '—');
    if (wordCountSub) wordCountSub.innerText = 'Words analyzed';
    if (timeVal) timeVal.innerText = `${data.processing_time.toFixed(2)}s`;
    if (timeSub) timeSub.innerText = `via ${data.provider}`;

    renderChips(chipsContainer, data.evidence || []);

    showToast(
      `Text Forensics Complete: ${verdictLabel(verdict).replace('NOT AI GENERATED', 'HUMAN WRITTEN')} (${confidence.toFixed(1)}%) via ${data.provider} in ${data.processing_time.toFixed(2)}s`,
      verdict === 'AI_GENERATED' ? 'fa-robot' : 'fa-pen-nib'
    );
    openResultModal(data);
  }

  /* Helper: Real Scanning State for Buttons — awaits the actual async
     detection call instead of a fake setTimeout delay. */
  async function triggerScanAnimation(button, asyncCallback) {
    const defaultSpan = button.querySelector('.btn-text-default');
    const scanningSpan = button.querySelector('.btn-text-scanning');

    if (defaultSpan) defaultSpan.classList.add('hidden');
    if (scanningSpan) scanningSpan.classList.remove('hidden');
    button.disabled = true;

    try {
      await asyncCallback();
    } catch (err) {
      console.error(err);
      showToast(err.message || 'Something went wrong — is the backend running?', 'fa-triangle-exclamation');
    } finally {
      if (defaultSpan) defaultSpan.classList.remove('hidden');
      if (scanningSpan) scanningSpan.classList.add('hidden');
      button.disabled = false;
    }
  }
}

/* ==========================================================================
   5. TEAM TR² EXPANDABLE DOSSIER CARD
   ========================================================================== */

function initTeamExpand() {
  const expandBtn = document.getElementById('btn-expand-team');
  const teamGrid = document.getElementById('team-expandable-grid');

  if (!expandBtn || !teamGrid) return;

  expandBtn.addEventListener('click', () => {
    const isExpanded = expandBtn.getAttribute('aria-expanded') === 'true';

    if (isExpanded) {
      expandBtn.setAttribute('aria-expanded', 'false');
      expandBtn.querySelector('.btn-expand-txt').innerText = 'Explore Team Dossier';
      teamGrid.classList.add('hidden-grid');
    } else {
      expandBtn.setAttribute('aria-expanded', 'true');
      expandBtn.querySelector('.btn-expand-txt').innerText = 'Collapse Team Dossier';
      teamGrid.classList.remove('hidden-grid');
      
      // Smooth Scroll down to view team cards
      setTimeout(() => {
        teamGrid.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }, 150);

      showToast('Expanded Team TR² Dossier', 'fa-users');
    }
  });
}

/* ==========================================================================
   6. MODAL DIALOGS & TOAST NOTIFICATION HELPER
   ========================================================================== */

function initModalsAndToasts() {
  // Docs Modal Trigger
  const docsNavTrigger = document.getElementById('nav-docs-trigger');
  const docsModal = document.getElementById('docs-modal');
  const closeDocsBtn = document.getElementById('btn-close-docs');
  const dismissDocsBtn = document.getElementById('btn-modal-dismiss');

  if (docsNavTrigger && docsModal) {
    docsNavTrigger.addEventListener('click', (e) => {
      e.preventDefault();
      docsModal.classList.remove('hidden');
    });
  }

  [closeDocsBtn, dismissDocsBtn].forEach(btn => {
    btn?.addEventListener('click', () => docsModal?.classList.add('hidden'));
  });

  // Contact Modal Trigger
  const contactNavTrigger = document.getElementById('nav-contact-trigger');
  const contactModal = document.getElementById('contact-modal');
  const closeContactBtn = document.getElementById('btn-close-contact');
  const contactForm = document.getElementById('contact-form-placeholder');

  if (contactNavTrigger && contactModal) {
    contactNavTrigger.addEventListener('click', (e) => {
      e.preventDefault();
      contactModal.classList.remove('hidden');
    });
  }

  closeContactBtn?.addEventListener('click', () => contactModal?.classList.add('hidden'));

  if (contactForm) {
    contactForm.addEventListener('submit', (e) => {
      e.preventDefault();
      contactModal?.classList.add('hidden');
      showToast('Inquiry Submitted (UI Mock Placeholder)!', 'fa-paper-plane');
      contactForm.reset();
    });
  }

  // Close modals on outside overlay click
  window.addEventListener('click', (e) => {
    if (e.target.classList.contains('modal-overlay')) {
      e.target.classList.add('hidden');
    }
  });
}

// Global Toast Helper
function showToast(message, iconClass = 'fa-circle-info') {
  const container = document.getElementById('toast-container');
  if (!container) return;

  const toast = document.createElement('div');
  toast.className = 'toast';
  toast.innerHTML = `
    <i class="fa-solid ${iconClass} toast-icon"></i>
    <span>${message}</span>
  `;

  container.appendChild(toast);

  setTimeout(() => {
    toast.style.opacity = '0';
    toast.style.transform = 'translateX(30px)';
    toast.style.transition = 'all 0.3s ease';
    setTimeout(() => toast.remove(), 300);
  }, 3500);
}

/* ==========================================================================
   7. MOBILE NAVIGATION & SMOOTH SCROLL
   ========================================================================== */

function initMobileNav() {
  const mobileBtn = document.getElementById('mobile-menu-toggle');
  const siteNav = document.querySelector('.site-nav');

  if (mobileBtn && siteNav) {
    mobileBtn.addEventListener('click', () => {
      const isVisible = siteNav.style.display === 'block';
      siteNav.style.display = isVisible ? 'none' : 'block';
    });
  }
}

function initSmoothScroll() {
  document.querySelectorAll('a[href^="#"]').forEach(anchor => {
    anchor.addEventListener('click', function (e) {
      const targetId = this.getAttribute('href');
      if (targetId && targetId !== '#') {
        const targetEl = document.querySelector(targetId);
        if (targetEl) {
          e.preventDefault();
          targetEl.scrollIntoView({ behavior: 'smooth' });
        }
      }
    });
  });
}
