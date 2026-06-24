/**
 * Canvas renderer — draws skeleton overlay and angle annotations.
 */

window.Renderer = (() => {
    let canvas = null;
    let ctx = null;

    // MediaPipe pose connections for drawing skeleton
    const CONNECTIONS = [
        [11, 12], [11, 23], [12, 24], [23, 24],  // upper body
        [23, 25], [24, 26], [25, 27], [26, 28],  // legs
        [11, 13], [12, 14], [13, 15], [14, 16],  // arms
    ];

    // Keypoints to label with angle values
    const ANGLE_LABELS = {
        leftKnee: { vertex: 25, points: [23, 27], color: '#00ff00' },
        rightKnee: { vertex: 26, points: [24, 28], color: '#00ff00' },
    };

    function init(canvasEl, videoEl) {
        canvas = canvasEl;
        ctx = canvas.getContext('2d');
        videoEl.addEventListener('loadedmetadata', () => {
            canvas.width = videoEl.videoWidth;
            canvas.height = videoEl.videoHeight;
        });
    }

    function clear() {
        if (ctx) {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
        }
    }

    function draw(keypoints, angles) {
        if (!ctx || !keypoints || keypoints.length < 33) return;

        const w = canvas.width;
        const h = canvas.height;
        clear();

        ctx.strokeStyle = '#00ff00';
        ctx.lineWidth = 2;
        ctx.fillStyle = '#00ff00';

        // Draw connections
        for (const [a, b] of CONNECTIONS) {
            const p1 = keypoints[a];
            const p2 = keypoints[b];
            if (!p1 || !p2 || p1.visibility < 0.5 || p2.visibility < 0.5) continue;

            ctx.beginPath();
            ctx.moveTo(p1.x * w, p1.y * h);
            ctx.lineTo(p2.x * w, p2.y * h);
            ctx.stroke();
        }

        // Draw keypoints
        for (const kp of keypoints) {
            if (!kp || kp.visibility < 0.5) continue;
            ctx.beginPath();
            ctx.arc(kp.x * w, kp.y * h, 4, 0, Math.PI * 2);
            ctx.fill();
        }

        // Draw angle annotations
        if (angles) {
            ctx.font = '14px monospace';
            ctx.fillStyle = '#00ff00';

            // Left knee angle
            const lk = keypoints[25];
            if (lk && lk.visibility > 0.5) {
                ctx.fillText(
                    `${angles.left_knee || '--'}°`,
                    lk.x * w + 10, lk.y * h - 10
                );
            }

            // Right knee angle
            const rk = keypoints[26];
            if (rk && rk.visibility > 0.5) {
                ctx.fillText(
                    `${angles.right_knee || '--'}°`,
                    rk.x * w + 10, rk.y * h - 10
                );
            }
        }
    }

    return { init, draw, clear };
})();
