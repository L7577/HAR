/**
 * Face training UI controller.
 *
 * Manages camera + FaceMesh → exercise analyzer → stats display.
 */

(function () {
    'use strict';

    // DOM elements
    const facePanel = document.getElementById('face-panel');
    const faceVideo = document.getElementById('face-video');
    const faceOverlay = document.getElementById('face-overlay');
    const faceCanvas = faceOverlay;
    const exerciseSelect = document.getElementById('face-exercise-select');
    const faceResetBtn = document.getElementById('face-reset-btn');
    const exerciseNameEl = document.getElementById('face-exercise-name');
    const phaseEl = document.getElementById('face-phase');
    const repCountEl = document.getElementById('face-rep-count');
    const displacementEl = document.getElementById('face-displacement');
    const symmetryEl = document.getElementById('face-symmetry');
    const holdEl = document.getElementById('face-hold');
    const alertsContainer = document.getElementById('face-alerts');

    // State
    let faceLandmarker = null;
    let analyzer = null;
    let animFrameId = null;
    let stream = null;
    const EXERCISE_NAMES = {
        mouth_twist: '扭嘴练习',
        puff_cheek: '鼓腮练习',
        eye_squint: '眯眼放松',
    };

    function getAnalyzerClass(type) {
        switch (type) {
            case 'mouth_twist': return HarFaceEngine.MouthTwistAnalyzer;
            case 'puff_cheek': return HarFaceEngine.PuffCheekAnalyzer;
            case 'eye_squint': return HarFaceEngine.EyeSquintAnalyzer;
            default: return null;
        }
    }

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

    function createAnalyzer(type) {
        const Cls = getAnalyzerClass(type);
        if (!Cls) return null;
        return new Cls();
    }

    function updateStats(state, metrics) {
        phaseEl.textContent = state.phase || '--';
        repCountEl.textContent = state.rep_count || 0;
        displacementEl.textContent = state.displacement != null
            ? (state.displacement * 100).toFixed(1) + '%'
            : '--';
        if (metrics) {
            symmetryEl.textContent = metrics.symmetry != null
                ? (metrics.symmetry * 100).toFixed(0) + '%'
                : '--';
            holdEl.textContent = state.hold_frames != null
                ? state.hold_frames + '帧' + (state.is_holding ? ' ✓' : '')
                : '--';
        }
    }

    function showAlerts(alerts) {
        if (!alerts || alerts.length === 0) {
            alertsContainer.style.display = 'none';
            return;
        }
        alertsContainer.style.display = 'block';
        alertsContainer.innerHTML = alerts.map(a => `<div class="alert-item">${a}</div>`).join('');
    }

    function drawFaceMesh(kps, ctx, w, h) {
        ctx.clearRect(0, 0, w, h);
        if (!kps) return;
        ctx.strokeStyle = '#00ff00';
        ctx.lineWidth = 1;
        ctx.fillStyle = '#00ff00';

        // Draw lips outline (KP 61, 146, 91, 181, ...)
        const lipsOutline = [
            61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
            291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
        ];
        // Draw eye contours
        const leftEye = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246];
        const rightEye = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398];

        function drawContour(indices) {
            ctx.beginPath();
            let first = true;
            for (const i of indices) {
                const kp = kps[i];
                if (!kp || kp.visibility === 0) continue;
                const px = kp.x * w;
                const py = kp.y * h;
                if (first) { ctx.moveTo(px, py); first = false; }
                else ctx.lineTo(px, py);
            }
            ctx.closePath();
            ctx.stroke();
        }

        drawContour(lipsOutline);
        drawContour(leftEye);
        drawContour(rightEye);

        // Draw key dots for tracked features
        const keyPoints = [
            HarFaceEngine.KP.LEFT_MOUTH_CORNER, HarFaceEngine.KP.RIGHT_MOUTH_CORNER,
            HarFaceEngine.KP.LEFT_CHEEK, HarFaceEngine.KP.RIGHT_CHEEK,
        ];
        for (const i of keyPoints) {
            const kp = kps[i];
            if (!kp || kp.visibility === 0) continue;
            ctx.beginPath();
            ctx.arc(kp.x * w, kp.y * h, 3, 0, Math.PI * 2);
            ctx.fill();
        }
    }

    async function startFaceCamera() {
        if (stream) return;
        stream = await navigator.mediaDevices.getUserMedia({
            video: { width: 640, height: 480, facingMode: 'user' },
        });
        faceVideo.srcObject = stream;
        await faceVideo.play();
        // Set canvas size to match video
        faceCanvas.width = faceVideo.videoWidth;
        faceCanvas.height = faceVideo.videoHeight;
    }

    function stopFaceCamera() {
        if (animFrameId) { cancelAnimationFrame(animFrameId); animFrameId = null; }
        if (stream) {
            stream.getTracks().forEach(t => t.stop());
            stream = null;
        }
        faceVideo.srcObject = null;
    }

    async function startFaceTracking(exerciseType) {
        await initFaceLandmarker();
        if (analyzer) analyzer.reset();
        analyzer = createAnalyzer(exerciseType);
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
                    drawFaceMesh(kps, ctx, faceCanvas.width, faceCanvas.height);
                }
            }
            animFrameId = requestAnimationFrame(processFrame);
        }
        animFrameId = requestAnimationFrame(processFrame);
    }

    // Mode switching
    window.showFaceMode = async function () {
        facePanel.style.display = 'block';
        await startFaceCamera();
        startFaceTracking(exerciseSelect.value);
    };

    window.hideFaceMode = function () {
        stopFaceCamera();
        facePanel.style.display = 'none';
    };

    // Exercise selector
    exerciseSelect.addEventListener('change', () => {
        if (facePanel.style.display !== 'none') {
            stopFaceTracking();
            startFaceTracking(exerciseSelect.value);
        }
    });

    function stopFaceTracking() {
        if (animFrameId) { cancelAnimationFrame(animFrameId); animFrameId = null; }
        if (analyzer) analyzer.reset();
    }

    // Reset button
    faceResetBtn.addEventListener('click', () => {
        if (analyzer) analyzer.reset();
        repCountEl.textContent = '0';
        alertsContainer.style.display = 'none';
    });
})();
