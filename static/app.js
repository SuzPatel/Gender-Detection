(() => {
  'use strict';

  const MAX_FILE_BYTES = 10 * 1024 * 1024;
  const ALLOWED_TYPES = ['image/jpeg', 'image/png', 'image/webp', 'image/bmp'];

  const el = {
    statusPill: document.getElementById('statusPill'),
    statusText: document.getElementById('statusText'),
    tabUpload: document.getElementById('tabUpload'),
    tabCamera: document.getElementById('tabCamera'),
    panelUpload: document.getElementById('panelUpload'),
    panelCamera: document.getElementById('panelCamera'),
    dropzone: document.getElementById('dropzone'),
    fileInput: document.getElementById('fileInput'),
    dropzonePrompt: document.getElementById('dropzonePrompt'),
    previewContainer: document.getElementById('previewContainer'),
    previewImage: document.getElementById('previewImage'),
    previewMeta: document.getElementById('previewMeta'),
    predictBtn: document.getElementById('predictBtn'),
    predictBtnLabel: document.getElementById('predictBtnLabel'),
    clearBtn: document.getElementById('clearBtn'),
    cameraVideo: document.getElementById('cameraVideo'),
    cameraOverlay: document.getElementById('cameraOverlay'),
    cameraOverlayText: document.getElementById('cameraOverlayText'),
    captureCanvas: document.getElementById('captureCanvas'),
    startCameraBtn: document.getElementById('startCameraBtn'),
    captureBtn: document.getElementById('captureBtn'),
    latencyBadge: document.getElementById('latencyBadge'),
    stateEmpty: document.getElementById('stateEmpty'),
    stateLoading: document.getElementById('stateLoading'),
    stateError: document.getElementById('stateError'),
    stateSuccess: document.getElementById('stateSuccess'),
    errorMessage: document.getElementById('errorMessage'),
    retryBtn: document.getElementById('retryBtn'),
    resultLabel: document.getElementById('resultLabel'),
    cropPreview: document.getElementById('cropPreview'),
    faceStatusBadge: document.getElementById('faceStatusBadge'),
    confidencePill: document.getElementById('confidencePill'),
    probWomanVal: document.getElementById('probWomanVal'),
    probWomanBar: document.getElementById('probWomanBar'),
    probWomanTrack: document.getElementById('probWomanTrack'),
    probManVal: document.getElementById('probManVal'),
    probManBar: document.getElementById('probManBar'),
    probManTrack: document.getElementById('probManTrack'),
    metaRawScore: document.getElementById('metaRawScore'),
    metaInputTensor: document.getElementById('metaInputTensor'),
    metaOriginalSize: document.getElementById('metaOriginalSize'),
    metaThreshold: document.getElementById('metaThreshold'),
    specFormat: document.getElementById('specFormat'),
    specParams: document.getElementById('specParams'),
    specInput: document.getElementById('specInput'),
    specBackend: document.getElementById('specBackend'),
    layerList: document.getElementById('layerList'),
  };

  let selectedFile = null;
  let previewUrl = null;
  let lastSubmittedFile = null;
  let mediaStream = null;
  let isBusy = false;

  function setResultState(state, errorText = '') {
    el.stateEmpty.classList.toggle('is-hidden', state !== 'empty');
    el.stateLoading.classList.toggle('is-hidden', state !== 'loading');
    el.stateError.classList.toggle('is-hidden', state !== 'error');
    el.stateSuccess.classList.toggle('is-hidden', state !== 'success');

    if (state !== 'success') {
      el.latencyBadge.classList.add('is-hidden');
      el.cropPreview.classList.add('is-hidden');
      el.faceStatusBadge.classList.add('is-hidden');
    }

    if (state === 'error' && errorText) {
      el.errorMessage.textContent = errorText;
    }
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function formatPct(value) {
    return `${(value * 100).toFixed(1)}%`;
  }

  function revokePreviewUrl() {
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
      previewUrl = null;
    }
  }

  function setBusy(busy) {
    isBusy = busy;
    el.predictBtn.disabled = busy || !selectedFile;
    el.clearBtn.disabled = busy || !selectedFile;
    el.captureBtn.disabled = busy || !mediaStream;
    el.predictBtnLabel.textContent = busy ? 'Analyzing…' : 'Analyze Image';
  }

  function handleSelectedFile(file) {
    if (!file) return;

    const looksValidType = ALLOWED_TYPES.includes(file.type) || file.type.startsWith('image/');
    if (!looksValidType) {
      setResultState('error', 'Unsupported file type. Please choose a JPG, PNG, WebP, or BMP image.');
      return;
    }

    if (file.size > MAX_FILE_BYTES) {
      setResultState('error', 'File exceeds the 10 MB limit. Please upload a smaller image.');
      return;
    }

    revokePreviewUrl();
    selectedFile = file;
    previewUrl = URL.createObjectURL(file);

    el.previewImage.src = previewUrl;
    el.previewMeta.textContent = `${file.name} · ${formatBytes(file.size)}`;
    el.dropzonePrompt.classList.add('is-hidden');
    el.previewContainer.classList.remove('is-hidden');

    el.predictBtn.disabled = false;
    el.clearBtn.disabled = false;
    setResultState('empty');
  }

  function clearSelection() {
    revokePreviewUrl();
    selectedFile = null;
    lastSubmittedFile = null;
    el.fileInput.value = '';
    el.previewImage.removeAttribute('src');
    el.previewMeta.textContent = '';
    el.dropzonePrompt.classList.remove('is-hidden');
    el.previewContainer.classList.add('is-hidden');
    el.predictBtn.disabled = true;
    el.clearBtn.disabled = true;
    setResultState('empty');
  }

  function renderPrediction(data) {
    const womanProb = Number(data.probabilities.woman);
    const manProb = Number(data.probabilities.man);
    const womanPct = Math.round(womanProb * 100);
    const manPct = Math.round(manProb * 100);

    el.resultLabel.textContent = data.label;
    el.confidencePill.textContent = `${formatPct(data.confidence)} confidence`;

    el.probWomanVal.textContent = formatPct(womanProb);
    el.probManVal.textContent = formatPct(manProb);

    el.probWomanBar.style.width = `${(womanProb * 100).toFixed(1)}%`;
    el.probManBar.style.width = `${(manProb * 100).toFixed(1)}%`;

    el.probWomanBar.classList.toggle('is-top', data.label === 'Woman');
    el.probManBar.classList.toggle('is-top', data.label === 'Man');

    el.probWomanTrack.setAttribute('aria-valuenow', String(womanPct));
    el.probManTrack.setAttribute('aria-valuenow', String(manPct));

    el.metaRawScore.textContent = Number(data.raw_score).toFixed(4);
    el.metaInputTensor.textContent = `${data.input_size[0]} × ${data.input_size[1]} × 3`;
    el.metaOriginalSize.textContent = `${data.original_size[0]} × ${data.original_size[1]} px`;
    if (el.metaThreshold && data.threshold !== undefined) {
      el.metaThreshold.textContent = Number(data.threshold).toFixed(2);
    }

    if (data.crop_preview) {
      el.cropPreview.src = data.crop_preview;
      el.cropPreview.classList.remove('is-hidden');
    } else {
      el.cropPreview.classList.add('is-hidden');
    }

    if (data.face_detected) {
      const rotNote = data.rotation_applied ? ` · rotated ${data.rotation_applied}°` : '';
      el.faceStatusBadge.textContent = `Face cropped (${Math.round(data.face_confidence * 100)}%)${rotNote}`;
      el.faceStatusBadge.classList.remove('is-hidden', 'is-fallback');
    } else {
      el.faceStatusBadge.textContent = 'No face box found · full image';
      el.faceStatusBadge.classList.remove('is-hidden');
      el.faceStatusBadge.classList.add('is-fallback');
    }

    el.latencyBadge.textContent = `${Number(data.inference_ms).toFixed(1)} ms`;
    el.latencyBadge.classList.remove('is-hidden');

    setResultState('success');
  }

  async function runPrediction(file) {
    if (!file || isBusy) return;

    lastSubmittedFile = file;
    setBusy(true);
    setResultState('loading');

    const formData = new FormData();
    formData.append('file', file, file.name || 'capture.jpg');

    try {
      const response = await fetch('/api/predict', {
        method: 'POST',
        body: formData,
      });

      const payload = await response.json().catch(() => ({}));
      if (!response.ok) {
        const message = payload.detail || `Server returned status ${response.status}.`;
        throw new Error(message);
      }

      renderPrediction(payload);
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Unable to reach the inference server.';
      setResultState('error', message);
    } finally {
      setBusy(false);
    }
  }

  /* Tabs */
  function activateTab(mode) {
    const isUpload = mode === 'upload';
    el.tabUpload.classList.toggle('is-active', isUpload);
    el.tabUpload.setAttribute('aria-selected', String(isUpload));
    el.tabUpload.tabIndex = isUpload ? 0 : -1;

    el.tabCamera.classList.toggle('is-active', !isUpload);
    el.tabCamera.setAttribute('aria-selected', String(!isUpload));
    el.tabCamera.tabIndex = !isUpload ? 0 : -1;

    el.panelUpload.classList.toggle('is-hidden', !isUpload);
    el.panelCamera.classList.toggle('is-hidden', isUpload);

    if (isUpload && mediaStream) {
      stopCamera();
    }
  }

  /* Webcam */
  async function startCamera() {
    if (mediaStream) {
      stopCamera();
      return;
    }

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      el.cameraOverlayText.textContent = 'Webcam access is not supported in this browser.';
      return;
    }

    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
      el.cameraVideo.srcObject = mediaStream;
      el.cameraOverlay.classList.add('is-hidden');
      el.startCameraBtn.textContent = 'Stop Camera';
      el.captureBtn.disabled = isBusy;
    } catch (err) {
      const denied = err && err.name === 'NotAllowedError';
      el.cameraOverlayText.textContent = denied
        ? 'Camera permission was denied. Allow access in browser settings and retry.'
        : 'Unable to start webcam. Make sure a camera is connected and not in use.';
      setResultState('error', el.cameraOverlayText.textContent);
    }
  }

  function stopCamera() {
    if (mediaStream) {
      mediaStream.getTracks().forEach((track) => track.stop());
      mediaStream = null;
    }
    el.cameraVideo.srcObject = null;
    el.cameraOverlay.classList.remove('is-hidden');
    el.cameraOverlayText.textContent = 'Camera is off. Start webcam to capture a centered portrait.';
    el.startCameraBtn.textContent = 'Start Camera';
    el.captureBtn.disabled = true;
  }

  function captureAndAnalyze() {
    if (!mediaStream || !el.cameraVideo.videoWidth) return;

    const vw = el.cameraVideo.videoWidth;
    const vh = el.cameraVideo.videoHeight;

    // Send the full uncropped webcam frame; server-side YuNet detects and tightly crops the face.
    el.captureCanvas.width = vw;
    el.captureCanvas.height = vh;
    const ctx = el.captureCanvas.getContext('2d');
    if (!ctx) return;

    ctx.drawImage(el.cameraVideo, 0, 0, vw, vh);
    el.captureCanvas.toBlob(
      (blob) => {
        if (!blob) {
          setResultState('error', 'Failed to capture image from webcam.');
          return;
        }
        const file = new File([blob], 'webcam-capture.jpg', { type: 'image/jpeg' });
        runPrediction(file);
      },
      'image/jpeg',
      0.94
    );
  }

  /* Initial Server Metadata */
  async function loadServerStatus() {
    try {
      const [healthRes, infoRes] = await Promise.all([
        fetch('/api/health'),
        fetch('/api/model-info'),
      ]);

      if (!healthRes.ok) {
        throw new Error('Model not ready');
      }

      const health = await healthRes.json();
      el.statusPill.dataset.state = 'ready';
      el.statusText.textContent = 'Model Ready';

      if (infoRes.ok) {
        const info = await infoRes.json();
        el.specFormat.textContent = info.format || 'Keras 3';
        el.specParams.textContent = Number(info.parameters).toLocaleString();
        el.specInput.textContent = `${info.input_shape[0]} × ${info.input_shape[1]} ${info.color_space}`;
        el.specBackend.textContent = `Keras · ${String(info.runtime_backend || health.backend).toUpperCase()}`;

        if (Array.isArray(info.architecture)) {
          el.layerList.innerHTML = info.architecture
            .map(
              (item, idx) => `
              <li class="layer-item">
                <span class="layer-step">Stage ${idx + 1}</span>
                <span class="layer-name">${escapeHtml(item.layer)}</span>
                <span class="layer-detail">${escapeHtml(item.detail)}</span>
              </li>`
            )
            .join('');
        }
      }
    } catch {
      el.statusPill.dataset.state = 'error';
      el.statusText.textContent = 'Offline';
    }
  }

  function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = String(text ?? '');
    return div.innerHTML;
  }

  /* Event Wiring */
  el.tabUpload.addEventListener('click', () => activateTab('upload'));
  el.tabCamera.addEventListener('click', () => activateTab('camera'));

  [el.tabUpload, el.tabCamera].forEach((tab) => {
    tab.addEventListener('keydown', (event) => {
      if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') {
        event.preventDefault();
        const next = tab === el.tabUpload ? 'camera' : 'upload';
        activateTab(next);
        (next === 'camera' ? el.tabCamera : el.tabUpload).focus();
      }
    });
  });

  el.dropzone.addEventListener('click', () => el.fileInput.click());
  el.dropzone.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      el.fileInput.click();
    }
  });

  el.fileInput.addEventListener('change', (event) => {
    const file = event.target.files && event.target.files[0];
    if (file) handleSelectedFile(file);
  });

  ['dragenter', 'dragover'].forEach((evt) => {
    el.dropzone.addEventListener(evt, (event) => {
      event.preventDefault();
      el.dropzone.classList.add('is-dragover');
    });
  });

  ['dragleave', 'drop'].forEach((evt) => {
    el.dropzone.addEventListener(evt, (event) => {
      event.preventDefault();
      el.dropzone.classList.remove('is-dragover');
    });
  });

  el.dropzone.addEventListener('drop', (event) => {
    const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
    if (file) handleSelectedFile(file);
  });

  el.predictBtn.addEventListener('click', () => runPrediction(selectedFile));
  el.clearBtn.addEventListener('click', clearSelection);
  el.retryBtn.addEventListener('click', () => {
    if (lastSubmittedFile) {
      runPrediction(lastSubmittedFile);
    } else {
      setResultState('empty');
    }
  });

  el.startCameraBtn.addEventListener('click', startCamera);
  el.captureBtn.addEventListener('click', captureAndAnalyze);

  window.addEventListener('beforeunload', () => {
    stopCamera();
    revokePreviewUrl();
  });

  loadServerStatus();
})();

