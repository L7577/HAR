/**
 * Main application — wires camera, engine, renderer, and UI together.
 */
(() => {
    const { SquatAnalyzer } = window.HarEngine;
    // State
    let analyzer = new SquatAnalyzer();
    let mode = 'realtime'; // 'realtime' | 'upload'
    let lastTimestamp = 0;

    // DOM elements
    const videoEl = document.getElementById('video');
    const canvasEl = document.getElementById('overlay');
    const modeBtns = document.querySelectorAll('.mode-btn');
    const resetBtn = document.getElementById('reset-btn');
    const uploadInput = document.getElementById('upload-input');
    const uploadBtn = document.getElementById('upload-btn');

    // Initialize canvas
    Renderer.init(canvasEl, videoEl);

    // Mode switching
    modeBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            const newMode = btn.dataset.mode;
            modeBtns.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            UI.showMode(newMode);
            if (newMode === 'realtime') {
                stopFaceIfNeeded(mode);
                mode = newMode;
                startRealtime();
            } else if (newMode === 'face') {
                stopRealtime();
                mode = newMode;
                // Face mode is activated by UI.showMode → showFaceMode
            } else {
                stopRealtime();
                stopFaceIfNeeded(mode);
                mode = newMode;
            }
        });
    });

    function stopFaceIfNeeded(prevMode) {
        if (prevMode === 'face' && typeof hideFaceMode === 'function') {
            hideFaceMode();
        }
    }

    // Reset button
    if (resetBtn) {
        resetBtn.addEventListener('click', () => {
            analyzer.reset();
            lastTimestamp = 0;
            UI.updateStats('standing', 0, null, []);
            Renderer.clear();
        });
    }

    // Upload
    if (uploadBtn) {
        uploadBtn.addEventListener('click', async () => {
            const file = uploadInput?.files?.[0];
            if (!file) return alert('请选择视频文件');

            try {
                uploadBtn.disabled = true;
                UI.setUploadProgress(10);
                const { task_id } = await API.uploadVideo(file, 'squat');
                UI.setUploadProgress(30);

                const status = await API.pollUntilComplete(task_id);
                if (status.status === 'completed') {
                    UI.setUploadProgress(100);
                    const report = await API.getReport(task_id);
                    UI.showReport(report);
                } else {
                    alert('分析失败，请重试');
                }
            } catch (e) {
                alert('上传或分析出错: ' + e.message);
            } finally {
                uploadBtn.disabled = false;
            }
        });
    }

    // Pose callback
    function onPose(keypoints) {
        if (mode !== 'realtime') return;

        const now = performance.now();
        const dt = lastTimestamp ? (now - lastTimestamp) / 1000 : 0.033;
        lastTimestamp = now;

        const result = analyzer.process(keypoints, dt);
        UI.updateStats(result.state, result.repCount, result.angles, result.alerts);
        Renderer.draw(keypoints, result.angles);
    }

    function startRealtime() {
        analyzer.reset();
        lastTimestamp = 0;
        Camera.init(videoEl, onPose, { sampleRate: 10 });
    }

    function stopRealtime() {
        Camera.stop();
    }

    // Start in realtime mode
    UI.showMode('realtime');
    startRealtime();
})();
