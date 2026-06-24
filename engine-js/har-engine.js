/**
 * HAR Engine JS — Browser-side action analysis engine.
 *
 * Provides the same analysis algorithms as engine-py,
 * ported to JavaScript for in-browser real-time use.
 * All classes are exposed via window.HarEngine for non-module script access.
 *
 * Usage:
 *   const analyzer = new HarEngine.SquatAnalyzer();
 *   const result = analyzer.process(keypoints, dt);
 */

// ---------- Angle Calculation ----------

/**
 * Calculate angle ABC in degrees (angle at vertex B).
 * @param {number[]} a - Point A [x, y, z]
 * @param {number[]} b - Point B (vertex) [x, y, z]
 * @param {number[]} c - Point C [x, y, z]
 * @returns {number} Angle in degrees.
 */
function vectorAngle(a, b, c) {
    const ba = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    const bc = [c[0] - b[0], c[1] - b[1], c[2] - b[2]];
    const dot = ba[0] * bc[0] + ba[1] * bc[1] + ba[2] * bc[2];
    const normBA = Math.sqrt(ba[0] * ba[0] + ba[1] * ba[1] + ba[2] * ba[2]);
    const normBC = Math.sqrt(bc[0] * bc[0] + bc[1] * bc[1] + bc[2] * bc[2]);
    if (normBA < 1e-9 || normBC < 1e-9) return 180.0;
    const cos = Math.max(-1, Math.min(1, dot / (normBA * normBC)));
    return Math.acos(cos) * (180 / Math.PI);
}

/**
 * Midpoint of two points.
 */
function midpoint(a, b) {
    return [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
}

/**
 * Torso deviation from vertical axis.
 * @param {number[]} midShoulder
 * @param {number[]} midHip
 * @returns {number} Angle in degrees from vertical.
 */
function torsoAngleFromVertical(midShoulder, midHip) {
    const vertical = [0, -1, 0];  // MediaPipe: y=0 is top
    const torso = [midShoulder[0] - midHip[0], midShoulder[1] - midHip[1], midShoulder[2] - midHip[2]];
    const norm = Math.sqrt(torso[0] * torso[0] + torso[1] * torso[1] + torso[2] * torso[2]);
    if (norm < 1e-9) return 0;
    const cos = Math.max(-1, Math.min(1, (torso[0] * vertical[0] + torso[1] * vertical[1] + torso[2] * vertical[2]) / norm));
    return Math.acos(cos) * (180 / Math.PI);
}

/**
 * Check if knee projects forward past toes (poor form).
 * Assumes side-view camera.
 * @param {number[]} knee
 * @param {number[]} ankle
 * @param {number[]} footIndex
 * @returns {boolean}
 */
function kneeOverToes(knee, ankle, footIndex) {
    return knee[0] > footIndex[0];
}

// ---------- EMA Filter ----------

class EMAFilter {
    constructor(alpha = 0.5) {
        if (alpha <= 0 || alpha > 1) throw new Error("alpha must be in (0, 1]");
        this.alpha = alpha;
        this.value = null;
    }

    update(v) {
        if (this.value === null) {
            this.value = v;
        } else {
            this.value = this.alpha * v + (1 - this.alpha) * this.value;
        }
        return this.value;
    }

    reset() {
        this.value = null;
    }
}

// ---------- Keypoint Smoother ----------

class KeypointSmoother {
    constructor(alpha = 0.3) {
        this.alpha = alpha;
        this.smoothed = null;
    }

    update(keypoints) {
        if (!this.smoothed) {
            this.smoothed = keypoints.map(kp => ({ ...kp }));
            return this.smoothed;
        }
        const a = this.alpha;
        this.smoothed = keypoints.map((kp, i) => ({
            x: a * kp.x + (1 - a) * this.smoothed[i].x,
            y: a * kp.y + (1 - a) * this.smoothed[i].y,
            z: a * kp.z + (1 - a) * this.smoothed[i].z,
            visibility: kp.visibility,
        }));
        return this.smoothed;
    }

    reset() {
        this.smoothed = null;
    }
}

// ---------- State Machine ----------

class StateMachine {
    static THRESHOLD_STANDING = 125;
    static THRESHOLD_BOTTOM = 100;

    constructor(hysteresisFrames = 2, warmupFrames = 10) {
        this.hysteresisFrames = hysteresisFrames;
        this.warmupFrames = warmupFrames;
        this.state = "standing";
        this.repCount = 0;
        this.buffer = [];
        this.warmup = 0;
    }

    _nextState(kneeAngle) {
        const tStand = StateMachine.THRESHOLD_STANDING;
        const tBottom = StateMachine.THRESHOLD_BOTTOM;
        const s = this.state;

        if (s === 'standing' && kneeAngle <= tStand) return 'descending';
        if (s === 'descending') {
            if (kneeAngle <= tBottom) return 'bottom';
            if (kneeAngle >= tStand) return 'standing';
        }
        if (s === 'bottom' && kneeAngle > tBottom) return 'ascending';
        if (s === 'ascending') {
            if (kneeAngle >= tStand) return 'standing';
            if (kneeAngle <= tBottom) return 'bottom';
        }
        return null;
    }

    update(kneeAngle) {
        const candidate = this._nextState(kneeAngle);
        this.buffer.push(candidate);
        this.warmup++;

        if (this.buffer.length >= this.hysteresisFrames) {
            if (this.buffer.length > this.hysteresisFrames) {
                this.buffer.shift();
            }
            const first = this.buffer[0];
            if (first !== null && this.buffer.every(s => s === first)) {
                if (this.state === 'ascending' && this.warmup > this.warmupFrames) {
                    if (first === 'standing' || first === 'bottom') {
                        this.repCount++;
                    }
                }
                this.state = first;
            }
        }
        return this.state;
    }

    reset() {
        this.state = "standing";
        this.repCount = 0;
        this.buffer = [];
        this.warmup = 0;
    }
}

// ---------- Squat Analyzer ----------

const KP = {
    LEFT_SHOULDER: 11, RIGHT_SHOULDER: 12,
    LEFT_HIP: 23, RIGHT_HIP: 24,
    LEFT_KNEE: 25, RIGHT_KNEE: 26,
    LEFT_ANKLE: 27, RIGHT_ANKLE: 28,
    LEFT_FOOT_INDEX: 31, RIGHT_FOOT_INDEX: 32,
};

const QUALITY = {
    GOOD_DEPTH_MAX: 100,
    OK_DEPTH_MAX: 110,
    GOOD_TORSO_MAX: 10,
    OK_TORSO_MAX: 20,
};

class SquatAnalyzer {
    constructor() {
        this.kpSmoother = new KeypointSmoother(0.3);
        this.leftKneeEMA = new EMAFilter(0.7);
        this.rightKneeEMA = new EMAFilter(0.7);
        this.torsoEMA = new EMAFilter(0.7);
        this.stateMachine = new StateMachine(2, 10);
        this.repData = [];
        this.completedReps = [];
        this.timeline = [];
        this.skipCount = 0;
        this.repCount = 0;
    }

    get requiredKeypoints() {
        return [
            KP.LEFT_SHOULDER, KP.RIGHT_SHOULDER,
            KP.LEFT_HIP, KP.RIGHT_HIP,
            KP.LEFT_KNEE, KP.RIGHT_KNEE,
            KP.LEFT_ANKLE, KP.RIGHT_ANKLE,
            KP.LEFT_FOOT_INDEX, KP.RIGHT_FOOT_INDEX,
        ];
    }

    _checkKeypointsValid(keypoints) {
        const essential = [KP.LEFT_HIP, KP.RIGHT_HIP, KP.LEFT_KNEE, KP.RIGHT_KNEE];
        return essential.every(i => keypoints[i] && keypoints[i].visibility > 0.5);
    }

    calculateAngles(keypoints) {
        const lHip = [keypoints[KP.LEFT_HIP].x, keypoints[KP.LEFT_HIP].y, keypoints[KP.LEFT_HIP].z];
        const rHip = [keypoints[KP.RIGHT_HIP].x, keypoints[KP.RIGHT_HIP].y, keypoints[KP.RIGHT_HIP].z];
        const lKnee = [keypoints[KP.LEFT_KNEE].x, keypoints[KP.LEFT_KNEE].y, keypoints[KP.LEFT_KNEE].z];
        const rKnee = [keypoints[KP.RIGHT_KNEE].x, keypoints[KP.RIGHT_KNEE].y, keypoints[KP.RIGHT_KNEE].z];
        const lAnkle = [keypoints[KP.LEFT_ANKLE].x, keypoints[KP.LEFT_ANKLE].y, keypoints[KP.LEFT_ANKLE].z];
        const rAnkle = [keypoints[KP.RIGHT_ANKLE].x, keypoints[KP.RIGHT_ANKLE].y, keypoints[KP.RIGHT_ANKLE].z];
        const lShoulder = [keypoints[KP.LEFT_SHOULDER].x, keypoints[KP.LEFT_SHOULDER].y, keypoints[KP.LEFT_SHOULDER].z];
        const rShoulder = [keypoints[KP.RIGHT_SHOULDER].x, keypoints[KP.RIGHT_SHOULDER].y, keypoints[KP.RIGHT_SHOULDER].z];

        const leftKnee = vectorAngle(lHip, lKnee, lAnkle);
        const rightKnee = vectorAngle(rHip, rKnee, rAnkle);
        const ms = midpoint(lShoulder, rShoulder);
        const mh = midpoint(lHip, rHip);
        const torso = torsoAngleFromVertical(ms, mh);

        return {
            left_knee: Math.round(leftKnee * 10) / 10,
            right_knee: Math.round(rightKnee * 10) / 10,
            torso: Math.round(torso * 10) / 10,
        };
    }

    alerts(angles, state) {
        const result = [];
        const avgKnee = (angles.left_knee + angles.right_knee) / 2;

        if (state === 'descending' || state === 'bottom') {
            if (angles.torso > QUALITY.GOOD_TORSO_MAX) result.push('腰背挺直');
        }
        if (state === 'bottom') {
            if (avgKnee > QUALITY.GOOD_DEPTH_MAX) result.push('蹲深一些');
        }
        return result;
    }

    /**
     * Process one frame of keypoints and return analysis result.
     * @param {Array} keypoints - Array of 33 {x, y, z, visibility} objects.
     * @param {number} dt - Time delta in seconds since last frame.
     * @returns {object} { state, repCount, angles, alerts }
     */
    process(keypoints, dt) {
        if (!this._checkKeypointsValid(keypoints)) {
            return {
                state: this.stateMachine.state,
                repCount: this.stateMachine.repCount,
                angles: null,
                alerts: ['请正对摄像头'],
            };
        }

        // Smooth keypoints
        const smoothed = this.kpSmoother.update(keypoints);

        // Calculate angles (raw — no EMA; KeypointSmoother is sufficient)
        const angles = this.calculateAngles(smoothed);

        // State machine — use straighter leg (max) for asymmetric stance/camera
        const bestKnee = Math.max(angles.left_knee, angles.right_knee);
        const state = this.stateMachine.update(bestKnee);

        // Track rep completion
        if (this.stateMachine.repCount > this.repCount) {
            this.repCount = this.stateMachine.repCount;
            this.repData = [];
        }

        // Accumulate rep data
        this.repData.push({
            avg_knee: (angles.left_knee + angles.right_knee) / 2,
            left_knee: angles.left_knee,
            right_knee: angles.right_knee,
            torso: angles.torso,
        });

        // Alerts
        const alertList = this.alerts(angles, state);

        return {
            state,
            repCount: this.repCount,
            angles,
            alerts: alertList,
        };
    }

    reset() {
        this.kpSmoother.reset();
        this.leftKneeEMA.reset();
        this.rightKneeEMA.reset();
        this.torsoEMA.reset();
        this.stateMachine.reset();
        this.repData = [];
        this.completedReps = [];
        this.timeline = [];
        this.skipCount = 0;
        this.repCount = 0;
    }
}

// Export as global for non-module usage
if (typeof window !== 'undefined') {
    window.HarEngine = {
        vectorAngle,
        midpoint,
        torsoAngleFromVertical,
        kneeOverToes,
        EMAFilter,
        KeypointSmoother,
        StateMachine,
        SquatAnalyzer,
    };
}
