/**
 * HAR Face Engine JS — Browser-side face exercise analysis.
 *
 * Port of engine-py face analysis for in-browser real-time use.
 * All classes exposed via window.HarFaceEngine.
 *
 * Usage:
 *   const analyzer = new HarFaceEngine.MouthTwistAnalyzer();
 *   const kps = faceLandmarkerResult.faceLandmarks[0]; // 468 keypoints
 *   const result = analyzer.process(kps, dt);
 */

// ---------- Face Geometry (ported from face_metrics.py) ----------

const KP = {
    LEFT_MOUTH_CORNER: 61, RIGHT_MOUTH_CORNER: 291,
    LEFT_EYE_INNER: 133, LEFT_EYE_OUTER: 33, LEFT_EYE_UPPER: 159, LEFT_EYE_LOWER: 145,
    RIGHT_EYE_INNER: 362, RIGHT_EYE_OUTER: 263, RIGHT_EYE_UPPER: 386, RIGHT_EYE_LOWER: 374,
    LEFT_CHEEK: 116, RIGHT_CHEEK: 345,
    LEFT_BROW_PEAK: 65, RIGHT_BROW_PEAK: 295, MID_EYEBROW: 168,
    NOSE_BRIDGE: 168, NOSE_TIP: 1,
};

function _vec(kp) { return [kp.x, kp.y, kp.z]; }
function _norm(v) { return Math.sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]); }
function _dist(a, b) { return _norm([a[0]-b[0], a[1]-b[1], a[2]-b[2]]); }

function _refDist(kps) {
    return _dist(_vec(kps[KP.NOSE_BRIDGE]), _vec(kps[KP.NOSE_TIP]));
}

function mouthWidth(kps) {
    const raw = _dist(_vec(kps[KP.LEFT_MOUTH_CORNER]), _vec(kps[KP.RIGHT_MOUTH_CORNER]));
    const ref = _refDist(kps);
    return ref > 1e-9 ? raw / ref : 0;
}

function eyeRatio(kps, side) {
    const inner = side === 'left' ? KP.LEFT_EYE_INNER : KP.RIGHT_EYE_INNER;
    const outer = side === 'left' ? KP.LEFT_EYE_OUTER : KP.RIGHT_EYE_OUTER;
    const upper = side === 'left' ? KP.LEFT_EYE_UPPER : KP.RIGHT_EYE_UPPER;
    const lower = side === 'left' ? KP.LEFT_EYE_LOWER : KP.RIGHT_EYE_LOWER;
    const v = _dist(_vec(kps[upper]), _vec(kps[lower]));
    const h = _dist(_vec(kps[inner]), _vec(kps[outer]));
    return h > 1e-9 ? v / h : 0;
}

function cheekRadial(kps, side) {
    const idx = side === 'left' ? KP.LEFT_CHEEK : KP.RIGHT_CHEEK;
    const cheek = _vec(kps[idx]);
    const mid = [
        (_vec(kps[KP.NOSE_BRIDGE])[0] + _vec(kps[KP.NOSE_TIP])[0]) / 2,
        (_vec(kps[KP.NOSE_BRIDGE])[1] + _vec(kps[KP.NOSE_TIP])[1]) / 2,
        0
    ];
    const raw = Math.abs(cheek[0] - mid[0]);
    const ref = _refDist(kps);
    return ref > 1e-9 ? raw / ref : 0;
}

function mouthCornerDisplacement(kps, reference, side) {
    const idx = side === 'left' ? KP.LEFT_MOUTH_CORNER : KP.RIGHT_MOUTH_CORNER;
    const ref = _refDist(kps);
    if (ref < 1e-9) return { horizontal: 0, vertical: 0 };
    return {
        horizontal: (kps[idx].x - reference[idx].x) / ref,
        vertical: (kps[idx].y - reference[idx].y) / ref,
    };
}

function bilateralSymmetry(kps, pairs) {
    if (!pairs.length) return 1;
    const midline = kps[KP.NOSE_BRIDGE].x;
    let sum = 0;
    for (const [l, r] of pairs) {
        const ld = Math.abs(kps[l].x - midline);
        const rd = Math.abs(kps[r].x - midline);
        const max = Math.max(ld, rd);
        sum += max > 1e-9 ? Math.min(ld, rd) / max : 1;
    }
    return sum / pairs.length;
}

// ---------- Pipeline (ported from face_pipeline.py) ----------

class ThresholdDetector {
    constructor(threshold = 0.04, deadZone = 0.01) {
        this.threshold = threshold;
        this.deadZone = deadZone;
        this.active = false;
        this.repCount = 0;
    }
    update(displacement) {
        const absD = Math.abs(displacement);
        let phase, repDone = false;
        if (!this.active) {
            if (absD >= this.threshold) { this.active = true; phase = 'active'; }
            else phase = 'ready';
        } else {
            if (absD <= this.deadZone) {
                this.active = false;
                this.repCount++;
                repDone = true;
                phase = 'return';
            } else phase = 'active';
        }
        return { phase, repCount: this.repCount, displacement: absD, repCompleted: repDone };
    }
    reset() { this.active = false; this.repCount = 0; }
}

class HoldTimer {
    constructor(targetMin = 0.03, targetMax = 0.08, minFrames = 15) {
        this.targetMin = targetMin;
        this.targetMax = targetMax;
        this.minFrames = minFrames;
        this.holdFrames = 0;
    }
    update(value) {
        const inZone = value >= this.targetMin && value <= this.targetMax;
        if (inZone) this.holdFrames++;
        else this.holdFrames = 0;
        return {
            holdFrames: this.holdFrames,
            isHolding: this.holdFrames >= this.minFrames,
            holdComplete: this.holdFrames >= this.minFrames,
        };
    }
    reset() { this.holdFrames = 0; }
}

class RepCounter {
    constructor(minROM = 0.03) {
        this.minROM = minROM;
        this.repCount = 0;
        this.moving = false;
        this.returning = false;
        this.peak = 0;
        this.prev = 0;
    }
    update(value) {
        const absV = Math.abs(value);
        if (!this.moving && !this.returning) {
            if (absV > this.minROM) {
                this.moving = true;
                this.peak = absV;
                this.prev = absV;
                return { phase: 'moving', repCount: this.repCount, displacement: absV };
            }
            return { phase: 'idle', repCount: this.repCount, displacement: absV };
        }
        if (this.moving) {
            if (absV > this.peak) this.peak = absV;
            if (absV < this.prev && this.peak > this.minROM) {
                this.returning = true;
                this.moving = false;
            }
            this.prev = absV;
            if (!this.returning)
                return { phase: 'moving', repCount: this.repCount, displacement: absV };
        }
        if (this.returning) {
            if (absV <= this.minROM) {
                if (this.peak > this.minROM * 1.5) this.repCount++;
                this.moving = false; this.returning = false;
                this.peak = 0; this.prev = 0;
                return { phase: 'idle', repCount: this.repCount, displacement: absV, repCompleted: true };
            }
            return { phase: 'returning', repCount: this.repCount, displacement: absV };
        }
        return { phase: 'idle', repCount: this.repCount, displacement: absV };
    }
    reset() { this.repCount = 0; this.moving = false; this.returning = false; this.peak = 0; this.prev = 0; }
}

// ---------- Exercise Analyzers ----------

const EXERCISE_QUALITY = {
    MOUTH_TWIST: { targetDisp: 0.04, targetHold: null, symThreshold: 0.8 },
    PUFF_CHEEK:  { targetDisp: 0.04, targetHold: 3000, symThreshold: 0.8 },
    EYE_SQUINT:  { targetDisp: 0.03, targetHold: null, symThreshold: 0.85 },
};

class MouthTwistAnalyzer {
    constructor() {
        this.detector = new ThresholdDetector(0.04, 0.01);
        this.reference = null;
        this.symThreshold = 0.8;
    }
    calculateMetrics(kps) {
        if (!this.reference) this.reference = kps.map(k => ({...k}));
        const left = mouthCornerDisplacement(kps, this.reference, 'left');
        const right = mouthCornerDisplacement(kps, this.reference, 'right');
        const sym = bilateralSymmetry(kps, [[KP.LEFT_MOUTH_CORNER, KP.RIGHT_MOUTH_CORNER]]);
        return {
            left_h: left.horizontal, right_h: right.horizontal,
            avg_displacement: Math.abs(left.horizontal + right.horizontal) / 2,
            symmetry: sym,
        };
    }
    updateState(metrics) {
        const s = this.detector.update(metrics.avg_displacement);
        return { phase: s.phase, rep_count: this.detector.repCount, displacement: s.displacement };
    }
    alerts(metrics, state) {
        const r = [];
        if (metrics.symmetry < this.symThreshold) r.push('嘴部动作不对称');
        if (state.phase === 'active' && metrics.avg_displacement < 0.03) r.push('扭动幅度大一些');
        return r;
    }
    process(kps) {
        const metrics = this.calculateMetrics(kps);
        const state = this.updateState(metrics);
        const alertList = this.alerts(metrics, state);
        return { ...state, metrics, alerts: alertList };
    }
    reset() { this.detector.reset(); this.reference = null; }
}

class PuffCheekAnalyzer {
    constructor() {
        this.detector = new ThresholdDetector(0.04, 0.01);
        this.holdTimer = new HoldTimer(0.03, 0.15, 15);
        this.reference = null;
        this.symThreshold = 0.8;
    }
    calculateMetrics(kps) {
        if (!this.reference) this.reference = kps.map(k => ({...k}));
        const lr = cheekRadial(kps, 'left');
        const rr = cheekRadial(kps, 'right');
        const refLR = cheekRadial(this.reference, 'left');
        const refRR = cheekRadial(this.reference, 'right');
        const sym = bilateralSymmetry(kps, [
            [KP.LEFT_CHEEK, KP.RIGHT_CHEEK],
            [KP.LEFT_MOUTH_CORNER, KP.RIGHT_MOUTH_CORNER],
        ]);
        return {
            left_radial: lr, right_radial: rr,
            left_expansion: Math.max(0, lr - refLR),
            right_expansion: Math.max(0, rr - refRR),
            avg_expansion: (Math.max(0, lr - refLR) + Math.max(0, rr - refRR)) / 2,
            symmetry: sym,
        };
    }
    updateState(metrics) {
        const ds = this.detector.update(metrics.avg_expansion);
        const hs = this.holdTimer.update(metrics.avg_expansion);
        return {
            phase: ds.phase, rep_count: this.detector.repCount,
            displacement: ds.displacement,
            hold_frames: hs.holdFrames, is_holding: hs.isHolding, hold_complete: hs.holdComplete,
        };
    }
    alerts(metrics, state) {
        const r = [];
        if (metrics.symmetry < this.symThreshold) r.push('鼓腮不对称，弱侧多用力');
        if (state.phase === 'active' && !state.is_holding && metrics.avg_expansion < 0.03)
            r.push('鼓气力度大一些');
        return r;
    }
    process(kps) {
        const metrics = this.calculateMetrics(kps);
        const state = this.updateState(metrics);
        const alertList = this.alerts(metrics, state);
        return { ...state, metrics, alerts: alertList };
    }
    reset() { this.detector.reset(); this.holdTimer.reset(); this.reference = null; }
}

class EyeSquintAnalyzer {
    constructor() {
        this.counter = new RepCounter(0.02);
        this.baselineLeft = null;
        this.baselineRight = null;
        this.symThreshold = 0.85;
    }
    calculateMetrics(kps) {
        const le = eyeRatio(kps, 'left');
        const re = eyeRatio(kps, 'right');
        if (this.baselineLeft === null) { this.baselineLeft = le; this.baselineRight = re; }
        const sym = bilateralSymmetry(kps, [
            [KP.LEFT_EYE_INNER, KP.RIGHT_EYE_INNER],
            [KP.LEFT_EYE_OUTER, KP.RIGHT_EYE_OUTER],
        ]);
        return {
            left_eye_ratio: le, right_eye_ratio: re,
            left_close: Math.max(0, this.baselineLeft - le),
            right_close: Math.max(0, this.baselineRight - re),
            avg_close: (Math.max(0, this.baselineLeft - le) + Math.max(0, this.baselineRight - re)) / 2,
            symmetry: sym,
        };
    }
    updateState(metrics) {
        const s = this.counter.update(metrics.avg_close);
        return { phase: s.phase, rep_count: this.counter.repCount, displacement: s.displacement };
    }
    alerts(metrics, state) {
        const r = [];
        if (metrics.symmetry < this.symThreshold) r.push('双眼用力不均匀');
        if (state.phase === 'moving' && metrics.avg_close < 0.015) r.push('眼睛再眯紧一些');
        return r;
    }
    process(kps) {
        const metrics = this.calculateMetrics(kps);
        const state = this.updateState(metrics);
        const alertList = this.alerts(metrics, state);
        return { ...state, metrics, alerts: alertList };
    }
    reset() { this.counter.reset(); this.baselineLeft = null; this.baselineRight = null; }
}

// Export
if (typeof window !== 'undefined') {
    window.HarFaceEngine = {
        // Geometry
        mouthWidth, eyeRatio, cheekRadial, mouthCornerDisplacement, bilateralSymmetry,
        // Pipeline
        ThresholdDetector, HoldTimer, RepCounter,
        // Analyzers
        MouthTwistAnalyzer, PuffCheekAnalyzer, EyeSquintAnalyzer,
        // Constants
        KP, EXERCISE_QUALITY,
    };
}
/**
 * Face mode — detection → recommendation → training.
 * Single camera view with canvas overlay for FaceMesh.
 */

(function () {
    'use strict';

    const facePanel    = document.getElementById('face-panel');
    if (!facePanel) { console.warn('face-ui: face-panel not found, exiting'); return; }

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

    if (flipBtn) flipBtn.onclick = async () => {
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

    if (detectBtn) detectBtn.onclick = doDetect;

    // ── Training ─────────────────────────────────────────────
    function getAnalyzer(type) {
        switch(type) {
            case 'mouth_twist': return new HarFaceEngine.MouthTwistAnalyzer();
            case 'puff_cheek': return new HarFaceEngine.PuffCheekAnalyzer();
            case 'eye_squint': return new HarFaceEngine.EyeSquintAnalyzer();
        }
    }

    if (startBtn) startBtn.onclick = () => {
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

    if (backBtn) backBtn.onclick = () => {
        isTraining = false;
        if (analyzer) analyzer.reset();
        analyzer = null;
        document.getElementById('face-detect-bar').style.display = 'flex';
        detectResult.style.display = 'block';
        recList.style.display = 'block';
        trainStats.style.display = 'none';
        if (detectDone) trainStart.style.display = 'block';
    };

    if (resetBtn) resetBtn.onclick = () => {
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
