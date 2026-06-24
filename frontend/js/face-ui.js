/**
 * Face mode — detection → recommendation → training.
 * Single camera view with canvas overlay for FaceMesh.
 */

(function () {
    'use strict';

    const facePanel    = document.getElementById('face-panel');
    const faceVideo    = document.getElementById('face-video');
    const faceCanvas   = document.getElementById('face-overlay');
    const detectBtn    = document.getElementById('face-detect-btn');
    const flipBtn      = document.getElementById('face-flip-btn');
    const detectResult = document.getElementById('face-detect-result');
    const recList      = document.getElementById('face-rec-list');
    const trainStart   = document.getElementById('face-train-start');
    const trainStats   = document.getElementById('face-train-stats');
    const exerciseSel  = document.getElementById('face-exercise-select');
    const startBtn     = document.getElementById('face-start-train-btn');
    const backBtn      = document.getElementById('face-back-btn');
    const resetBtn     = document.getElementById('face-reset-btn');
    const exerciseName = document.getElementById('face-exercise-name');
    const phaseEl      = document.getElementById('face-phase');
    const repEl        = document.getElementById('face-rep-count');
    const dispEl       = document.getElementById('face-displacement');
    const symEl        = document.getElementById('face-symmetry');
    const holdEl       = document.getElementById('face-hold');
    const alertsEl     = document.getElementById('face-alerts');

    let faceLandmarker = null;
    let analyzer = null;
    let stream = null;
    let facingMode = 'user';
    let animFrameId = null;
    let isTraining = false;
    let detectDone = false;
    let latestKps = null;  // cached from main loop, used by detect

    // ── Init FaceLandmarker ──────────────────────────────────
    async function initLandmarker() {
        if (faceLandmarker) return faceLandmarker;
        const wasm = await window.FilesetResolver.forVisionTasks(
            'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm');
        faceLandmarker = await window.FaceLandmarker.createFromOptions(wasm, {
            baseOptions: {
                modelAssetPath: '/models/face_landmarker.task',
                delegate: 'GPU',
            },
            runningMode: 'VIDEO',
            numFaces: 1,
        });
        return faceLandmarker;
    }

    // ── Camera ───────────────────────────────────────────────
    async function openCamera(mode) {
        if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
        try {
            stream = await navigator.mediaDevices.getUserMedia({
                video: { width: 640, height: 480, facingMode: { exact: mode } },
                audio: false,
            });
        } catch (_) {
            stream = await navigator.mediaDevices.getUserMedia({
                video: { width: 640, height: 480 },
                audio: false,
            });
        }
        faceVideo.srcObject = stream;
        await faceVideo.play();
    }

    flipBtn.onclick = async () => {
        facingMode = facingMode === 'user' ? 'environment' : 'user';
        await openCamera(facingMode);
    };

    // ── Drawing ──────────────────────────────────────────────
    function drawMesh(kps) {
        const ctx = faceCanvas.getContext('2d');
        const w = faceCanvas.width;
        const h = faceCanvas.height;
        ctx.clearRect(0, 0, w, h);
        if (!kps) return;
        ctx.strokeStyle = '#00ff00';
        ctx.lineWidth = 1.5;
        ctx.fillStyle = '#00ff00';

        function toPx(kp) { return [kp.x * w, kp.y * h]; }
        function poly(indices, close) {
            ctx.beginPath();
            let i = 0;
            for (const idx of indices) {
                const [px, py] = toPx(kps[idx]);
                i++ === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
            }
            if (close) ctx.closePath();
            ctx.stroke();
        }
        // Face outline
        poly([10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109], false);
        // Lips
        poly([61,146,91,181,84,17,314,405,321,375,291,409,270,269,267,0,37,39,40,185], true);
        // Eyes
        poly([33,7,163,144,145,153,154,156,133,173,157,158,159,160,161,246], true);
        poly([362,382,381,380,374,373,390,249,263,466,388,387,386,385,384,398], true);
        // Dots on key landmarks
        for (const i of [61,291,116,345,64,294,33,263]) {
            const [px, py] = toPx(kps[i]);
            ctx.beginPath(); ctx.arc(px, py, 2.5, 0, Math.PI*2); ctx.fill();
        }
    }

    // ── Detection (uses cached kps from main loop, no API call) ─
    // Inline face geometry — avoids dependency on har-face-engine.js load order
    function _faceSymmetry(kps, pairs) {
        if (!pairs.length) return 1;
        const midline = kps[168].x;
        let sum = 0;
        for (const [l, r] of pairs) {
            const ld = Math.abs(kps[l].x - midline);
            const rd = Math.abs(kps[r].x - midline);
            const max = Math.max(ld, rd);
            sum += max > 1e-9 ? Math.min(ld, rd) / max : 1;
        }
        return sum / pairs.length;
    }
    function _eyeRatio(kps, side) {
        const oi = side === 'left' ? [133,33,159,145] : [362,263,386,374];
        const v = Math.hypot(kps[oi[2]].x-kps[oi[3]].x, kps[oi[2]].y-kps[oi[3]].y);
        const h = Math.hypot(kps[oi[0]].x-kps[oi[1]].x, kps[oi[0]].y-kps[oi[1]].y);
        return h > 1e-9 ? v/h : 0;
    }
    function _cheekRadial(kps, side) {
        const i = side === 'left' ? 116 : 345;
        const midX = (kps[168].x + kps[1].x) / 2;
        const ref = Math.hypot(kps[168].x-kps[1].x, kps[168].y-kps[1].y);
        return ref > 1e-9 ? Math.abs(kps[i].x - midX) / ref : 0;
    }

    function doDetect() {
        if (!latestKps) {
            detectResult.innerHTML = '<p style="color:#ff6666">尚未检测到面部，请正对摄像头</p>';
            return;
        }
        detectBtn.textContent = '分析中...';

        const kps = latestKps;
        const sym = _faceSymmetry(kps, [
            [33,263],[133,362],[61,291],[65,295],[116,345],[64,294],[147,377],
        ]);
        const eyeL = _eyeRatio(kps, 'left');
        const eyeR = _eyeRatio(kps, 'right');
        const eyeAsym = 1 - Math.min(eyeL,eyeR)/Math.max(eyeL,eyeR);
        const cheekL = _cheekRadial(kps, 'left');
        const cheekR = _cheekRadial(kps, 'right');
        const cheekAsym = Math.abs(cheekL-cheekR)/Math.max(cheekL,cheekR,0.01);
        const overall = Math.round(sym * 100);
        const grade = overall >= 85 ? '优秀' : overall >= 70 ? '良好' : '需改善';
        const color = overall >= 85 ? '#00ff00' : overall >= 70 ? '#ffcc00' : '#ff6666';

        detectResult.innerHTML = `
            <div style="text-align:center;padding:8px">
                <div style="font-size:42px;color:${color};font-weight:bold">${overall}</div>
                <div style="color:${color}">综合评分 · ${grade}</div>
            </div>
            <div style="font-size:0.85rem;color:#aaa;padding:4px 12px">
                <div>面部对称 ${(sym*100).toFixed(0)}% · 眼周对称 ${((1-eyeAsym)*100).toFixed(0)}%</div>
            </div>`;

        // Recommend
        const plans = [];
        if (sym < 0.85) {
            plans.push({eid:'mouth_twist',name:'扭嘴',area:'法令纹',sets:2,reps:10});
            plans.push({eid:'puff_cheek',name:'鼓腮',area:'法令纹/面颊',sets:3,reps:15});
        }
        if (eyeAsym > 0.1) {
            plans.push({eid:'eye_squint',name:'眯眼',area:'鱼尾纹/眼周',sets:3,reps:15});
        }
        if (plans.length === 0) {
            plans.push({eid:'mouth_twist',name:'扭嘴',area:'日常保养',sets:2,reps:10});
            plans.push({eid:'eye_squint',name:'眯眼',area:'日常保养',sets:2,reps:10});
        }

        recList.innerHTML = plans.map(p => `
            <div style="border-left:3px solid #00ff00;padding:6px 10px;margin:4px 0;background:#1a1a3e">
                <b>${p.name}</b> <span style="color:#888;float:right">${p.area}</span>
                <br><small>${p.sets}组 × ${p.reps}次</small>
            </div>`).join('');

        // Set exercise selector
        exerciseSel.innerHTML = plans.map(p =>
            `<option value="${p.eid}">${p.name} (${p.area})</option>`).join('');

        trainStart.style.display = 'block';
        detectDone = true;
        detectBtn.textContent = '📷 重新检测';
    }

    detectBtn.onclick = doDetect;

    // ── Training ─────────────────────────────────────────────
    function getAnalyzer(type) {
        switch(type) {
            case 'mouth_twist': return new HarFaceEngine.MouthTwistAnalyzer();
            case 'puff_cheek': return new HarFaceEngine.PuffCheekAnalyzer();
            case 'eye_squint': return new HarFaceEngine.EyeSquintAnalyzer();
        }
    }

    startBtn.onclick = () => {
        const type = exerciseSel.value;
        analyzer = getAnalyzer(type);
        if (!analyzer) return;
        isTraining = true;
        document.getElementById('face-detect-bar').style.display = 'none';
        detectResult.style.display = 'none';
        recList.style.display = 'none';
        trainStart.style.display = 'none';
        trainStats.style.display = 'block';
        exerciseName.textContent = exerciseSel.options[exerciseSel.selectedIndex].text;
        repEl.textContent = '0';
        alertsEl.style.display = 'none';
    };

    backBtn.onclick = () => {
        isTraining = false;
        if (analyzer) analyzer.reset();
        analyzer = null;
        document.getElementById('face-detect-bar').style.display = 'flex';
        detectResult.style.display = 'block';
        recList.style.display = 'block';
        trainStats.style.display = 'none';
        if (detectDone) trainStart.style.display = 'block';
    };

    resetBtn.onclick = () => {
        if (analyzer) analyzer.reset();
        repEl.textContent = '0';
        alertsEl.style.display = 'none';
    };

    // ── Main loop ────────────────────────────────────────────
    function mainLoop() {
        const ctx = faceCanvas.getContext('2d');
        let lastTime = performance.now();

        function frame() {
            animFrameId = requestAnimationFrame(frame);
            if (facePanel.style.display === 'none') return;
            if (!faceLandmarker || faceVideo.readyState < 2) return;

            // Sync canvas size to container
            const container = faceCanvas.parentElement;
            if (container) {
                const rw = container.clientWidth;
                const vw = faceVideo.videoWidth || 640;
                const vh = faceVideo.videoHeight || 480;
                const rh = Math.round(rw * vh / vw);
                if (faceCanvas.width !== rw || faceCanvas.height !== rh) {
                    faceCanvas.width = rw;
                    faceCanvas.height = rh;
                }
            }

            const now = performance.now();
            const result = faceLandmarker.detectForVideo(faceVideo, now);
            if (!result.faceLandmarks || result.faceLandmarks.length === 0) return;

            const kps = result.faceLandmarks[0];
            latestKps = kps;  // cache for detection button

            if (isTraining && analyzer) {
                const dt = (now - lastTime) / 1000;
                lastTime = now;
                const state = analyzer.process(kps, dt);
                phaseEl.textContent = state.phase || '--';
                repEl.textContent = state.rep_count || 0;
                dispEl.textContent = (state.displacement * 100).toFixed(1) + '%';
                if (state.metrics) {
                    symEl.textContent = (state.metrics.symmetry * 100).toFixed(0) + '%';
                    holdEl.textContent = state.hold_frames ? state.hold_frames + '帧' : '--';
                }
                if (state.alerts && state.alerts.length) {
                    alertsEl.style.display = 'block';
                    alertsEl.innerHTML = state.alerts.map(a => `<div class="alert">${a}</div>`).join('');
                } else {
                    alertsEl.style.display = 'none';
                }
            }

            drawMesh(kps);
        }
        animFrameId = requestAnimationFrame(frame);
    }

    // ── Mode entry/exit ──────────────────────────────────────
    window.showFaceMode = async function () {
        facePanel.style.display = 'block';
        trainStats.style.display = 'none';
        trainStart.style.display = 'none';
        document.getElementById('face-detect-bar').style.display = 'flex';
        detectResult.style.display = 'block';
        recList.style.display = 'block';
        detectResult.innerHTML = '<p style="color:#888">⏳ 加载模型...</p>';

        try {
            await initLandmarker();
            detectResult.innerHTML = '<p style="color:#888">📷 启动摄像头...</p>';
            await openCamera(facingMode);
            detectResult.innerHTML = '<p style="color:#888">✅ 就绪，点击「拍照检测」</p>';
        } catch (e) {
            detectResult.innerHTML = '<p style="color:#ff6666">❌ 初始化失败: ' + e.message + '</p>';
            console.error('Face init error:', e);
        }
        mainLoop();
    };

    window.hideFaceMode = function () {
        isTraining = false;
        if (animFrameId) { cancelAnimationFrame(animFrameId); animFrameId = null; }
        if (analyzer) analyzer.reset();
        analyzer = null;
        if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
        facePanel.style.display = 'none';
    };
})();
