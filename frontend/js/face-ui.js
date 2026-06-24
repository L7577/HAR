/**
 * Face analysis UI controller.
 *
 * Two-phase flow:
 *   1. Detection: snapshot → keypoint analysis → skin report → exercise recommendations
 *   2. Training:  real-time FaceMesh → exercise analyzer → rep counting + quality
 */

(function () {
    'use strict';

    // ── DOM ──────────────────────────────────────────────────
    const facePanel       = document.getElementById('face-panel');
    const detectSection   = document.getElementById('face-detect-controls');
    const trainSection    = document.getElementById('face-train-controls');
    const faceVideo       = document.getElementById('face-video');
    const faceCanvas      = document.getElementById('face-overlay');
    const detectBtn       = document.getElementById('face-detect-btn');
    const detectResultEl  = document.getElementById('face-detect-result');
    const recListEl       = document.getElementById('face-rec-list');
    const exerciseSelect  = document.getElementById('face-exercise-select');
    const startTrainBtn   = document.getElementById('face-start-train-btn');
    const backBtn         = document.getElementById('face-back-btn');
    const faceResetBtn    = document.getElementById('face-reset-btn');
    const exerciseNameEl  = document.getElementById('face-exercise-name');
    const phaseEl         = document.getElementById('face-phase');
    const repCountEl      = document.getElementById('face-rep-count');
    const displacementEl  = document.getElementById('face-displacement');
    const symmetryEl      = document.getElementById('face-symmetry');
    const holdEl          = document.getElementById('face-hold');
    const faceFlipBtn     = document.getElementById('face-flip-btn');
    const alertsContainer = document.getElementById('face-alerts');

    // ── State ────────────────────────────────────────────────
    let faceLandmarker = null;
    let analyzer = null;
    let animFrameId = null;
    let stream = null;
    let facingMode = 'user';  // 'user' = front camera, 'environment' = rear
    let detectionKps = null;

    const EXERCISE_NAMES = {
        mouth_twist: '扭嘴练习', puff_cheek: '鼓腮练习', eye_squint: '眯眼放松',
    };

    // ── Face Landmarker ──────────────────────────────────────
    async function initFaceLandmarker() {
        if (faceLandmarker) return faceLandmarker;
        const filesetResolver = await window.FilesetResolver.forVisionTasks(
            'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm'
        );
        faceLandmarker = await window.FaceLandmarker.createFromOptions(filesetResolver, {
            baseOptions: {
                modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task',
                delegate: 'GPU',
            },
            runningMode: 'VIDEO',
            numFaces: 1,
        });
        return faceLandmarker;
    }

    // ── Camera ───────────────────────────────────────────────
    async function startFaceCamera() {
        if (stream) return;
        await openCamera(facingMode);
        drawPreviewLoop();
    }

    async function openCamera(mode) {
        // Stop any existing stream
        if (stream) {
            stream.getTracks().forEach(t => t.stop());
            stream = null;
        }
        try {
            stream = await navigator.mediaDevices.getUserMedia({
                video: { width: 1280, height: 720, facingMode: { exact: mode } },
            });
        } catch (_) {
            // Fall back to any camera if exact mode fails
            stream = await navigator.mediaDevices.getUserMedia({
                video: { width: 1280, height: 720 },
            });
        }
        faceVideo.srcObject = stream;
        await faceVideo.play();
        faceCanvas.width = faceVideo.videoWidth;
        faceCanvas.height = faceVideo.videoHeight;
    }

    // Flip camera button
    faceFlipBtn.addEventListener('click', async () => {
        facingMode = facingMode === 'user' ? 'environment' : 'user';
        await openCamera(facingMode);
    });

    function stopFaceCamera() {
        stopTracking();
        if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
        faceVideo.srcObject = null;
    }

    // ── Live preview (FaceMesh overlay only, no analysis) ────
    function drawPreviewLoop() {
        const ctx = faceCanvas.getContext('2d');
        function draw() {
            if (!stream || facePanel.style.display === 'none') return;
            if (faceVideo.readyState >= 2 && faceLandmarker) {
                const result = faceLandmarker.detectForVideo(faceVideo, performance.now());
                ctx.clearRect(0, 0, faceCanvas.width, faceCanvas.height);
                if (result.faceLandmarks && result.faceLandmarks.length > 0) {
                    drawFullFaceMesh(result.faceLandmarks[0], ctx, faceCanvas.width, faceCanvas.height);
                }
            }
            requestAnimationFrame(draw);
        }
        requestAnimationFrame(draw);
    }

    // ── Detection ────────────────────────────────────────────
    detectBtn.addEventListener('click', async () => {
        if (!faceLandmarker) return;
        detectBtn.disabled = true;
        detectBtn.textContent = '分析中...';

        // Capture keypoints from current frame
        const result = faceLandmarker.detectForVideo(faceVideo, performance.now());
        if (!result.faceLandmarks || result.faceLandmarks.length === 0) {
            detectResultEl.innerHTML = '<p style="color:#ff6666">未检测到面部，请正对摄像头</p>';
            detectBtn.disabled = false;
            detectBtn.textContent = '拍照检测';
            return;
        }

        detectionKps = result.faceLandmarks[0];

        // Run keypoint-based skin analysis (browser-side, no server needed)
        const report = analyzeSkinFromKeypoints(detectionKps);

        // Display results
        detectResultEl.innerHTML = renderDetectionReport(report);

        // Generate and display recommendations
        const plans = generateRecommendations(report);
        renderRecommendations(plans);

        // Auto-fill exercise selector
        if (plans.length > 0) {
            const firstPlan = plans[0];
            exerciseSelect.value = firstPlan.exercise_id;
        }

        detectBtn.textContent = '重新检测';
        detectBtn.disabled = false;
    });

    function analyzeSkinFromKeypoints(kps) {
        const sym = HarFaceEngine.bilateralSymmetry(kps, [
            [33, 263], [133, 362],   // eye corners
            [61, 291],               // mouth corners
            [65, 295],               // brow peaks
            [116, 345],              // cheeks
            [64, 294],               // nose wings
            [147, 377],              // marionette area
        ]);
        const mouthWidth = HarFaceEngine.mouthWidth(kps);
        const leftEAR = HarFaceEngine.eyeRatio(kps, 'left');
        const rightEAR = HarFaceEngine.eyeRatio(kps, 'right');
        const eyeSym = Math.min(leftEAR, rightEAR) / Math.max(leftEAR, rightEAR);
        const cheekL = HarFaceEngine.cheekRadial(kps, 'left');
        const cheekR = HarFaceEngine.cheekRadial(kps, 'right');

        return {
            symmetry: sym,                      // 0-1
            eye_asymmetry: 1 - eyeSym,          // 0-1
            mouth_width: mouthWidth,            // normalized
            cheek_asymmetry: Math.abs(cheekL - cheekR) / Math.max(cheekL, cheekR),
            // Overall skin health score (higher symmetry = better)
            overall: Math.round(sym * 100),
        };
    }

    function renderDetectionReport(report) {
        const grade = report.overall >= 85 ? '优秀' : report.overall >= 70 ? '良好' : '需改善';
        const color = report.overall >= 85 ? '#00ff00' : report.overall >= 70 ? '#ffcc00' : '#ff6666';
        const issues = [];
        if (report.symmetry < 0.85) issues.push('面部对称性偏低');
        if (report.eye_asymmetry > 0.1) issues.push('眼周肌肉不平衡');
        if (report.cheek_asymmetry > 0.15) issues.push('面颊肌肉不平衡');

        return `
            <div class="detect-summary" style="text-align:center;margin-bottom:16px">
                <div style="font-size:48px;color:${color};font-weight:bold">${report.overall}</div>
                <div style="color:${color}">面部综合评分 · ${grade}</div>
            </div>
            <div class="detect-details">
                <div class="detect-row"><span>面部对称度</span><span>${(report.symmetry*100).toFixed(0)}%</span></div>
                <div class="detect-row"><span>眼周对称度</span><span>${((1-report.eye_asymmetry)*100).toFixed(0)}%</span></div>
                <div class="detect-row"><span>面颊对称度</span><span>${((1-report.cheek_asymmetry)*100).toFixed(0)}%</span></div>
            </div>
            ${issues.length > 0 ? '<div class="detect-issues"><p>⚠️ ' + issues.join(' · ') + '</p></div>' : ''}
        `;
    }

    function generateRecommendations(report) {
        const plans = [];
        if (report.symmetry < 0.85) {
            plans.push({ exercise_id: 'mouth_twist', name: '扭嘴练习', target: '法令纹 / 面部对称', sets: 2, reps: 10 });
            plans.push({ exercise_id: 'puff_cheek', name: '鼓腮练习', target: '法令纹 / 面颊松弛', sets: 3, reps: 15 });
        }
        if (report.eye_asymmetry > 0.1) {
            plans.push({ exercise_id: 'eye_squint', name: '眯眼放松', target: '鱼尾纹 / 眼周肌肉', sets: 3, reps: 15 });
        }
        if (report.symmetry >= 0.85 && report.eye_asymmetry <= 0.1 && report.cheek_asymmetry <= 0.15) {
            plans.push({ exercise_id: 'mouth_twist', name: '扭嘴练习', target: '日常保养', sets: 2, reps: 10 });
            plans.push({ exercise_id: 'eye_squint', name: '眯眼放松', target: '日常保养', sets: 2, reps: 10 });
        }
        return plans;
    }

    function renderRecommendations(plans) {
        recListEl.innerHTML = plans.map((p, i) => `
            <div class="rec-item" style="border-left:3px solid #00ff00;padding:8px 12px;margin:6px 0;background:#1a1a3e">
                <strong>${p.name}</strong>
                <span style="float:right;color:#888">${p.target}</span>
                <br><small>${p.sets}组 × ${p.reps}次</small>
            </div>
        `).join('');
        return plans;
    }

    // ── Training ─────────────────────────────────────────────
    startTrainBtn.addEventListener('click', () => {
        detectSection.style.display = 'none';
        trainSection.style.display = 'block';
        startFaceTracking(exerciseSelect.value);
    });

    backBtn.addEventListener('click', () => {
        stopTracking();
        trainSection.style.display = 'none';
        detectSection.style.display = 'block';
        if (analyzer) analyzer.reset();
    });

    function getAnalyzerClass(type) {
        switch (type) {
            case 'mouth_twist': return HarFaceEngine.MouthTwistAnalyzer;
            case 'puff_cheek': return HarFaceEngine.PuffCheekAnalyzer;
            case 'eye_squint': return HarFaceEngine.EyeSquintAnalyzer;
            default: return null;
        }
    }

    function updateStats(state, metrics) {
        phaseEl.textContent = state.phase || '--';
        repCountEl.textContent = state.rep_count || 0;
        displacementEl.textContent = state.displacement != null
            ? (state.displacement * 100).toFixed(1) + '%' : '--';
        if (metrics) {
            symmetryEl.textContent = metrics.symmetry != null
                ? (metrics.symmetry * 100).toFixed(0) + '%' : '--';
            holdEl.textContent = state.hold_frames != null
                ? state.hold_frames + '帧' + (state.is_holding ? ' ✓' : '') : '--';
        }
    }

    function showAlerts(alerts) {
        if (!alerts || alerts.length === 0) { alertsContainer.style.display = 'none'; return; }
        alertsContainer.style.display = 'block';
        alertsContainer.innerHTML = alerts.map(a => `<div class="alert-item">${a}</div>`).join('');
    }

    async function startFaceTracking(exerciseType) {
        await initFaceLandmarker();
        if (analyzer) analyzer.reset();
        analyzer = new (getAnalyzerClass(exerciseType))();
        exerciseNameEl.textContent = EXERCISE_NAMES[exerciseType] || exerciseType;

        const ctx = faceCanvas.getContext('2d');
        let lastTime = performance.now();

        async function processFrame() {
            const now = performance.now();
            const dt = (now - lastTime) / 1000;
            lastTime = now;
            if (faceVideo.readyState >= 2 && faceLandmarker && analyzer) {
                const result = faceLandmarker.detectForVideo(faceVideo, now);
                if (result.faceLandmarks && result.faceLandmarks.length > 0) {
                    const kps = result.faceLandmarks[0];
                    const state = analyzer.process(kps, dt);
                    updateStats(state, state.metrics);
                    showAlerts(state.alerts);
                    drawFullFaceMesh(kps, ctx, faceCanvas.width, faceCanvas.height);
                }
            }
            animFrameId = requestAnimationFrame(processFrame);
        }
        animFrameId = requestAnimationFrame(processFrame);
    }

    function stopTracking() {
        if (animFrameId) { cancelAnimationFrame(animFrameId); animFrameId = null; }
        if (analyzer) analyzer.reset();
    }

    faceResetBtn.addEventListener('click', () => {
        if (analyzer) analyzer.reset();
        repCountEl.textContent = '0';
        alertsContainer.style.display = 'none';
    });

    // ── Full FaceMesh drawing (for both detection + training) ─
    function drawFullFaceMesh(kps, ctx, w, h) {
        ctx.clearRect(0, 0, w, h);
        if (!kps) return;
        ctx.strokeStyle = '#00ff00';
        ctx.lineWidth = 1;
        ctx.fillStyle = '#00ff00';

        // Face oval
        const oval = [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,
                      400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,
                      54,103,67,109];
        drawContour(ctx, kps, oval, w, h);

        // Lips
        const lipsOuter = [61,146,91,181,84,17,314,405,321,375,291,409,270,269,267,0,37,39,40,185];
        drawContourClosed(ctx, kps, lipsOuter, w, h);

        // Left eye
        const leftEye = [33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246];
        drawContourClosed(ctx, kps, leftEye, w, h);
        // Right eye
        const rightEye = [362,382,381,380,374,373,390,249,263,466,388,387,386,385,384,398];
        drawContourClosed(ctx, kps, rightEye, w, h);

        // Key points (mouth corners, cheeks)
        const keyPts = [61,291,116,345,64,294];
        for (const i of keyPts) {
            const kp = kps[i];
            if (!kp || kp.visibility === 0) continue;
            ctx.beginPath();
            ctx.arc(kp.x * w, kp.y * h, 3, 0, Math.PI * 2);
            ctx.fill();
        }
    }

    function drawContour(ctx, kps, indices, w, h) {
        ctx.beginPath();
        let first = true;
        for (const i of indices) {
            const kp = kps[i]; if (!kp) continue;
            if (first) { ctx.moveTo(kp.x*w, kp.y*h); first = false; }
            else ctx.lineTo(kp.x*w, kp.y*h);
        }
        ctx.stroke();
    }
    function drawContourClosed(ctx, kps, indices, w, h) {
        ctx.beginPath();
        let first = true;
        for (const i of indices) {
            const kp = kps[i]; if (!kp) continue;
            if (first) { ctx.moveTo(kp.x*w, kp.y*h); first = false; }
            else ctx.lineTo(kp.x*w, kp.y*h);
        }
        ctx.closePath();
        ctx.stroke();
    }

    // ── Mode switching (called from app.js) ──────────────────
    window.showFaceMode = async function () {
        facePanel.style.display = 'block';
        detectSection.style.display = 'block';
        trainSection.style.display = 'none';
        await initFaceLandmarker();
        await startFaceCamera();
    };

    window.hideFaceMode = function () {
        stopFaceCamera();
        facePanel.style.display = 'none';
    };
})();
