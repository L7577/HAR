/**
 * Camera module — getUserMedia + MediaPipe Pose.
 *
 * Dependencies: @mediapipe/tasks-vision (loaded via CDN in index.html)
 */

window.Camera = (() => {
    let poseLandmarker = null;
    let lastVideoTime = -1;
    let onPoseCallback = null;
    let animationFrameId = null;
    let videoElement = null;

    /**
     * Initialize camera and MediaPipe pose detection.
     * @param {HTMLVideoElement} video - Video element to use.
     * @param {function} onPose - Callback receiving keypoints array each frame.
     * @param {object} options
     * @param {number} options.sampleRate - Pose detection FPS (default 10).
     */
    async function init(video, onPose, options = {}) {
        const sampleRate = options.sampleRate || 10;
        videoElement = video;
        onPoseCallback = onPose;

        // Get camera
        const stream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: 'user', width: 640, height: 480 },
            audio: false,
        });
        video.srcObject = stream;
        video.play();

        // Initialize MediaPipe
        const vision = await window.FilesetResolver.forVisionTasks(
            'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm'
        );
        poseLandmarker = await window.PoseLandmarker.createFromOptions(vision, {
            baseOptions: {
                modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task',
                delegate: 'GPU',
            },
            runningMode: 'VIDEO',
            numPoses: 1,
            minPoseDetectionConfidence: 0.5,
            minPosePresenceConfidence: 0.5,
            minTrackingConfidence: 0.5,
        });

        // Start detection loop
        const frameInterval = 1000 / sampleRate;
        let lastDetectTime = 0;

        function detectLoop() {
            animationFrameId = requestAnimationFrame(detectLoop);
            const now = Date.now();

            if (now - lastDetectTime < frameInterval) return;
            if (video.readyState < 2) return;
            if (video.currentTime === lastVideoTime) return;

            lastDetectTime = now;
            lastVideoTime = video.currentTime;

            const result = poseLandmarker.detectForVideo(video, performance.now());
            if (result.landmarks && result.landmarks.length > 0) {
                const keypoints = result.landmarks[0].map(lm => ({
                    x: lm.x,
                    y: lm.y,
                    z: lm.z,
                    visibility: lm.visibility || 1.0,
                }));
                if (onPoseCallback) onPoseCallback(keypoints);
            }
        }

        detectLoop();
    }

    function stop() {
        if (animationFrameId) {
            cancelAnimationFrame(animationFrameId);
            animationFrameId = null;
        }
        if (videoElement && videoElement.srcObject) {
            videoElement.srcObject.getTracks().forEach(t => t.stop());
        }
        poseLandmarker = null;
        onPoseCallback = null;
    }

    return { init, stop };
})();
