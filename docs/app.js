/* Client-side Mel-Spectrogram Explorer + Dynamic Results Loader for GitHub Pages */

(function () {
  const TARGET_SR = 16000;
  const CLIP_SAMPLES = 16000;
  const N_FFT = 512; // Power-of-2 FFT (32 ms window at 16 kHz)
  const HOP = 160;   // 10 ms hop -> ~97 frames
  const N_MELS = 64;

  const waveCanvas = document.getElementById("waveCanvas");
  const melCanvas = document.getElementById("melCanvas");
  const demoStatus = document.getElementById("demoStatus");

  // --- Radix-2 Cooley-Tukey FFT (real input) ---
  function computePowerSpectrum(frame) {
    const N = frame.length;
    const re = new Float32Array(N);
    const im = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      const hann = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (N - 1)));
      re[i] = frame[i] * hann;
    }

    // Bit-reversal permutation
    let j = 0;
    for (let i = 0; i < N; i++) {
      if (i < j) {
        [re[i], re[j]] = [re[j], re[i]];
        [im[i], im[j]] = [im[j], im[i]];
      }
      let m = N >> 1;
      while (m >= 1 && j >= m) {
        j -= m;
        m >>= 1;
      }
      j += m;
    }

    for (let size = 2; size <= N; size <<= 1) {
      const half = size >> 1;
      const step = (-2 * Math.PI) / size;
      for (let i = 0; i < N; i += size) {
        for (let k = 0; k < half; k++) {
          const angle = step * k;
          const wr = Math.cos(angle);
          const wi = Math.sin(angle);
          const idx1 = i + k;
          const idx2 = idx1 + half;
          const tr = wr * re[idx2] - wi * im[idx2];
          const ti = wr * im[idx2] + wi * re[idx2];
          re[idx2] = re[idx1] - tr;
          im[idx2] = im[idx1] - ti;
          re[idx1] += tr;
          im[idx1] += ti;
        }
      }
    }

    const bins = N / 2 + 1;
    const power = new Float32Array(bins);
    for (let k = 0; k < bins; k++) {
      power[k] = re[k] * re[k] + im[k] * im[k];
    }
    return power;
  }

  function hzToMel(hz) {
    return 2595 * Math.log10(1 + hz / 700);
  }

  function melToHz(mel) {
    return 700 * (Math.pow(10, mel / 2595) - 1);
  }

  function buildMelFilterbank(sr, nFft, nMels, fMin = 20, fMax = 7600) {
    const bins = nFft / 2 + 1;
    const melMin = hzToMel(fMin);
    const melMax = hzToMel(fMax);
    const melPoints = new Float32Array(nMels + 2);
    for (let i = 0; i < nMels + 2; i++) {
      melPoints[i] = melMin + ((melMax - melMin) * i) / (nMels + 1);
    }
    const fftBins = Array.from(melPoints, (m) =>
      Math.floor(((nFft + 1) * melToHz(m)) / sr)
    );

    const bank = [];
    for (let m = 1; m <= nMels; m++) {
      const filter = new Float32Array(bins);
      const left = fftBins[m - 1];
      const center = fftBins[m];
      const right = fftBins[m + 1];
      for (let k = left; k < center; k++) {
        if (center > left) filter[k] = (k - left) / (center - left);
      }
      for (let k = center; k < right; k++) {
        if (right > center) filter[k] = (right - k) / (right - center);
      }
      bank.push(filter);
    }
    return bank;
  }

  const melBank = buildMelFilterbank(TARGET_SR, N_FFT, N_MELS);

  function magmaColor(norm) {
    const t = Math.max(0, Math.min(1, norm));
    // Smooth magma-inspired gradient
    const r = Math.round(255 * Math.min(1, Math.pow(t, 0.75) * 1.15));
    const g = Math.round(255 * Math.max(0, (t - 0.28) * 1.25));
    const b = Math.round(255 * (0.25 + 0.6 * Math.sin(Math.PI * t * 0.85)));
    return [r, Math.min(255, g), Math.min(255, b)];
  }

  function drawWaveformAndMel(samples) {
    // Standardize to 16,000 samples (zero-pad or center-crop)
    const fixed = new Float32Array(CLIP_SAMPLES);
    if (samples.length <= CLIP_SAMPLES) {
      fixed.set(samples, 0);
    } else {
      const start = Math.floor((samples.length - CLIP_SAMPLES) / 2);
      fixed.set(samples.subarray(start, start + CLIP_SAMPLES), 0);
    }

    // Draw Waveform
    const wCtx = waveCanvas.getContext("2d");
    const W = waveCanvas.width;
    const H = waveCanvas.height;
    wCtx.fillStyle = "#050814";
    wCtx.fillRect(0, 0, W, H);
    wCtx.strokeStyle = "#334155";
    wCtx.beginPath();
    wCtx.moveTo(0, H / 2);
    wCtx.lineTo(W, H / 2);
    wCtx.stroke();

    wCtx.strokeStyle = "#38bdf8";
    wCtx.lineWidth = 1.6;
    wCtx.beginPath();
    const step = Math.floor(fixed.length / W);
    for (let x = 0; x < W; x++) {
      let minV = 1, maxV = -1;
      for (let k = 0; k < step; k++) {
        const v = fixed[x * step + k];
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      }
      const y1 = ((1 - maxV) * 0.5) * H;
      const y2 = ((1 - minV) * 0.5) * H;
      wCtx.moveTo(x, y1);
      wCtx.lineTo(x, y2);
    }
    wCtx.stroke();

    // Compute Log-Mel Spectrogram
    const numFrames = Math.floor((CLIP_SAMPLES - N_FFT) / HOP) + 1;
    const melSpec = [];
    let minDb = Infinity;
    let maxDb = -Infinity;

    for (let t = 0; t < numFrames; t++) {
      const offset = t * HOP;
      const frame = fixed.subarray(offset, offset + N_FFT);
      const pow = computePowerSpectrum(frame);
      const col = new Float32Array(N_MELS);
      for (let m = 0; m < N_MELS; m++) {
        let energy = 1e-10;
        const filt = melBank[m];
        for (let k = 0; k < filt.length; k++) {
          energy += pow[k] * filt[k];
        }
        const db = 10 * Math.log10(energy);
        col[m] = db;
        if (db < minDb) minDb = db;
        if (db > maxDb) maxDb = db;
      }
      melSpec.push(col);
    }

    const dynFloor = Math.max(minDb, maxDb - 80);
    const mCtx = melCanvas.getContext("2d");
    const MW = melCanvas.width;
    const MH = melCanvas.height;
    const cellW = MW / numFrames;
    const cellH = MH / N_MELS;

    for (let t = 0; t < numFrames; t++) {
      for (let m = 0; m < N_MELS; m++) {
        const norm = (melSpec[t][m] - dynFloor) / Math.max(1e-5, maxDb - dynFloor);
        const [r, g, b] = magmaColor(norm);
        mCtx.fillStyle = `rgb(${r},${g},${b})`;
        mCtx.fillRect(
          Math.floor(t * cellW),
          Math.floor(MH - (m + 1) * cellH),
          Math.ceil(cellW),
          Math.ceil(cellH)
        );
      }
    }
  }

  function synthesizeSampleCommand() {
    const out = new Float32Array(CLIP_SAMPLES);
    // Synthesize a speech-like formant sweep ("yes"-like rising vowel + fricative tail)
    for (let i = 0; i < CLIP_SAMPLES; i++) {
      const t = i / TARGET_SR;
      const env = t > 0.12 && t < 0.72 ? Math.sin(Math.PI * ((t - 0.12) / 0.6)) : 0.03;
      const f1 = 350 + 450 * t;
      const f2 = 1100 + 1300 * t;
      const voiced = 0.5 * Math.sin(2 * Math.PI * f1 * t) + 0.3 * Math.sin(2 * Math.PI * f2 * t);
      const fricative = t > 0.55 && t < 0.78 ? (Math.random() * 2 - 1) * 0.25 : 0;
      out[i] = Math.max(-1, Math.min(1, env * voiced + fricative));
    }
    drawWaveformAndMel(out);
    demoStatus.textContent = "Rendered synthesized command-like formant sweep (16 kHz, 64 Mel bins).";
  }

  async function resampleTo16k(audioBuffer) {
    const offline = new OfflineAudioContext(1, Math.ceil(audioBuffer.duration * TARGET_SR), TARGET_SR);
    const src = offline.createBufferSource();
    src.buffer = audioBuffer;
    src.connect(offline.destination);
    src.start(0);
    const rendered = await offline.startRendering();
    return rendered.getChannelData(0);
  }

  document.getElementById("btnSynth").addEventListener("click", synthesizeSampleCommand);

  document.getElementById("audioFileInput").addEventListener("change", async (evt) => {
    const file = evt.target.files[0];
    if (!file) return;
    demoStatus.textContent = `Decoding ${file.name}...`;
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const buf = await file.arrayBuffer();
    const decoded = await ctx.decodeAudioData(buf);
    const mono16k = await resampleTo16k(decoded);
    drawWaveformAndMel(mono16k);
    demoStatus.textContent = `Rendered "${file.name}" -> standardized 16 kHz (16,000 samples, 64 Mel bins).`;
  });

  document.getElementById("btnRecord").addEventListener("click", async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const recorder = new MediaRecorder(stream);
      const chunks = [];
      demoStatus.textContent = "Recording 1.2s clip... speak a command word (e.g., 'yes', 'stop', 'go')!";
      recorder.ondataavailable = (e) => chunks.push(e.data);
      recorder.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(chunks);
        const decoded = await ctx.decodeAudioData(await blob.arrayBuffer());
        const mono16k = await resampleTo16k(decoded);
        drawWaveformAndMel(mono16k);
        demoStatus.textContent = "Microphone capture complete -> rendered 16 kHz Log-Mel Spectrogram.";
      };
      recorder.start();
      setTimeout(() => recorder.stop(), 1200);
    } catch (err) {
      demoStatus.textContent = "Microphone unavailable or permission denied (" + err.message + ").";
    }
  });

  // Render initial demo spectrogram on page load
  synthesizeSampleCommand();

  // --- Load real experiment metrics JSONs from assets/ ---
  async function loadResults() {
    try {
      const t2Res = await fetch("assets/task2_cnn_results.json");
      if (t2Res.ok) {
        const t2 = await t2Res.json();
        document.getElementById("kpiCnnAcc").textContent = (t2.test_accuracy * 100).toFixed(2) + "%";
        document.getElementById("kpiCnnSize").textContent = t2.model_size_mb.toFixed(2) + " MB";
        document.getElementById("kpiCnnParams").textContent =
          t2.parameters.trainable_params.toLocaleString() + " params";
        if (t2.latency_single) {
          document.getElementById("kpiCnnLat").textContent =
            t2.latency_single.per_sample_latency_ms.toFixed(2) + " ms";
        }
      }
    } catch (_) {}

    try {
      const t4Res = await fetch("assets/task4_augmentation_results.json");
      if (t4Res.ok) {
        const t4 = await t4Res.json();
        const tbody = document.getElementById("task4TableBody");
        tbody.innerHTML = "";
        for (const [name, row] of Object.entries(t4.snr_results)) {
          const tr = document.createElement("tr");
          tr.innerHTML = `
            <td><strong>${name}</strong></td>
            <td>${(row.clean * 100).toFixed(2)}%</td>
            <td>${(row.snr_20db * 100).toFixed(2)}%</td>
            <td>${(row.snr_10db * 100).toFixed(2)}%</td>
            <td>${(row.snr_5db * 100).toFixed(2)}%</td>
            <td>${(row.snr_0db * 100).toFixed(2)}%</td>
          `;
          tbody.appendChild(tr);
        }
      }
    } catch (_) {}

    try {
      const t5Res = await fetch("assets/task5_baseline_benchmark.json");
      if (t5Res.ok) {
        const t5 = await t5Res.json();
        const tbody = document.getElementById("task5TableBody");
        tbody.innerHTML = "";
        for (const row of t5.benchmark_table) {
          const tr = document.createElement("tr");
          tr.innerHTML = `
            <td><strong>${row.model}</strong></td>
            <td>${Number(row.total_params).toLocaleString()}</td>
            <td>${Number(row.model_size_mb).toFixed(2)} MB</td>
            <td>${Number(row.per_sample_latency_ms).toFixed(2)} ms</td>
            <td>${(Number(row.clean_acc) * 100).toFixed(2)}%</td>
            <td>${(Number(row.noisy_10db_acc) * 100).toFixed(2)}%</td>
          `;
          tbody.appendChild(tr);
        }
        const w2vRow = t5.benchmark_table.find((r) => r.model.includes("Wav2Vec"));
        if (w2vRow) {
          document.getElementById("kpiW2vAcc").textContent = (w2vRow.clean_acc * 100).toFixed(2) + "%";
        }
      }
    } catch (_) {}
  }

  loadResults();
})();
