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
