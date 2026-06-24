/**
 * Face mode — camera + FaceMesh → detection → training.
 * Step 1: camera + mesh overlay (this file)
 * Step 2: + detection button
 * Step 3: + training mode
 */
(function () {
    'use strict';

    var panel   = document.getElementById('face-panel');
    var video   = document.getElementById('face-video');
    var canvas  = document.getElementById('face-overlay');
    var detectBtn = document.getElementById('face-detect-btn');
    var flipBtn   = document.getElementById('face-flip-btn');
    var resultEl  = document.getElementById('face-detect-result');
    var recEl     = document.getElementById('face-rec-list');
    var trainStart = document.getElementById('face-train-start');
    var trainStats = document.getElementById('face-train-stats');
    var exSel      = document.getElementById('face-exercise-select');
    var startBtn   = document.getElementById('face-start-train-btn');
    var backBtn    = document.getElementById('face-back-btn');
    var resetBtn   = document.getElementById('face-reset-btn');
    var exName     = document.getElementById('face-exercise-name');
    var phaseEl    = document.getElementById('face-phase');
    var repEl      = document.getElementById('face-rep-count');
    var dispEl     = document.getElementById('face-displacement');
    var symEl      = document.getElementById('face-symmetry');
    var holdEl     = document.getElementById('face-hold');
    var alertsEl   = document.getElementById('face-alerts');

    if (!panel || !video || !canvas) {
        console.warn('face-ui: required elements missing');
        return;
    }

    var fl = null;          // FaceLandmarker
    var stream = null;
    var facing = 'user';
    var rid = null;         // requestAnimationFrame id
    var analyzer = null;
    var training = false;
    var latestKps = null;

    // ── FaceMesh drawing ─────────────────────────────────────
    function draw(kps) {
        var ctx = canvas.getContext('2d');
        var w = canvas.width, h = canvas.height;
        ctx.clearRect(0, 0, w, h);
        if (!kps) return;
        ctx.strokeStyle = '#00ff00';
        ctx.lineWidth = 1.5;

        function px(k) { return [k.x * w, k.y * h]; }
        function poly(ix, close) {
            ctx.beginPath();
            for (var i = 0; i < ix.length; i++) {
                var p = px(kps[ix[i]]);
                i === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1]);
            }
            if (close) ctx.closePath();
            ctx.stroke();
        }
        // Face oval
        poly([10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109], false);
        // Lips
        poly([61,146,91,181,84,17,314,405,321,375,291,409,270,269,267,0,37,39,40,185], true);
        // Eyes
        poly([33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246], true);
        poly([362,382,381,380,374,373,390,249,263,466,388,387,386,385,384,398], true);
        // Dots
        ctx.fillStyle = '#00ff00';
        [61,291,33,263,1].forEach(function(i) {
            var p = px(kps[i]);
            ctx.beginPath(); ctx.arc(p[0], p[1], 2, 0, Math.PI*2); ctx.fill();
        });
    }

    // ── Camera ───────────────────────────────────────────────
    async function openCam(mode) {
        if (stream) { stream.getTracks().forEach(function(t){t.stop()}); stream = null; }
        try {
            stream = await navigator.mediaDevices.getUserMedia({
                video: { width:640, height:480, facingMode:{exact:mode} }, audio: false
            });
        } catch(e) {
            stream = await navigator.mediaDevices.getUserMedia({
                video: { width:640, height:480 }, audio: false
            });
        }
        video.srcObject = stream;
        await video.play();
    }

    // ── Model ────────────────────────────────────────────────
    async function initFL() {
        if (fl) return fl;
        var wasm = await FilesetResolver.forVisionTasks(
            'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm');
        fl = await FaceLandmarker.createFromOptions(wasm, {
            baseOptions: { modelAssetPath: '/models/face_landmarker.task', delegate: 'GPU' },
            runningMode: 'VIDEO', numFaces: 1
        });
        return fl;
    }

    // ── Main loop ────────────────────────────────────────────
    function loop() {
        function frame() {
            rid = requestAnimationFrame(frame);
            if (panel.style.display === 'none') return;
            if (!fl || video.readyState < 2) return;

            // Sync canvas
            var cw = canvas.parentElement.clientWidth;
            var vw = video.videoWidth || 640;
            var vh = video.videoHeight || 480;
            var ch = Math.round(cw * vh / vw);
            if (canvas.width !== cw || canvas.height !== ch) {
                canvas.width = cw; canvas.height = ch;
            }

            var result = fl.detectForVideo(video, performance.now());
            if (!result.faceLandmarks || !result.faceLandmarks.length) return;
            latestKps = result.faceLandmarks[0];
            draw(latestKps);
        }
        rid = requestAnimationFrame(frame);
    }

    function stopLoop() {
        if (rid) { cancelAnimationFrame(rid); rid = null; }
    }

    // ── Face geometry (inlined for detection) ─────────────────
    function faceSym(kps, pairs) {
        var mid = kps[168].x, sum = 0;
        for (var i = 0; i < pairs.length; i++) {
            var ld = Math.abs(kps[pairs[i][0]].x - mid);
            var rd = Math.abs(kps[pairs[i][1]].x - mid);
            var mx = Math.max(ld, rd);
            sum += mx > 1e-9 ? Math.min(ld, rd) / mx : 1;
        }
        return sum / pairs.length;
    }
    function eyeR(kps, side) {
        var o = side === 'left' ? [133,33,159,145] : [362,263,386,374];
        var v = Math.hypot(kps[o[2]].x-kps[o[3]].x, kps[o[2]].y-kps[o[3]].y);
        var h = Math.hypot(kps[o[0]].x-kps[o[1]].x, kps[o[0]].y-kps[o[1]].y);
        return h > 1e-9 ? v/h : 0;
    }
    function cheekR(kps, side) {
        var i = side === 'left' ? 116 : 345;
        var mx = (kps[168].x + kps[1].x) / 2;
        var ref = Math.hypot(kps[168].x-kps[1].x, kps[168].y-kps[1].y);
        return ref > 1e-9 ? Math.abs(kps[i].x - mx) / ref : 0;
    }

    // ── Detection ────────────────────────────────────────────
    function doDetect() {
        if (!latestKps) { resultEl.innerHTML = '<p style="color:#f66">未检测到面部</p>'; return; }
        detectBtn.textContent = '分析中...';
        var sym = faceSym(latestKps, [[33,263],[133,362],[61,291],[65,295],[116,345],[64,294],[147,377]]);
        var eL = eyeR(latestKps, 'left'), eR = eyeR(latestKps, 'right');
        var cL = cheekR(latestKps, 'left'), cR = cheekR(latestKps, 'right');
        var overall = Math.round(sym * 100);
        var grade = overall >= 85 ? '优秀' : overall >= 70 ? '良好' : '需改善';
        var color = overall >= 85 ? '#0f0' : overall >= 70 ? '#fc0' : '#f66';
        resultEl.innerHTML = '<div style="text-align:center;padding:8px"><div style="font-size:42px;color:'+color+';font-weight:bold">'+overall+'</div><div style="color:'+color+'">'+grade+'</div></div>';

        var plans = [];
        if (sym < 0.85) {
            plans.push({eid:'mouth_twist',name:'扭嘴',area:'法令纹',sets:2,reps:10});
            plans.push({eid:'puff_cheek',name:'鼓腮',area:'面颊',sets:3,reps:15});
        }
        if (Math.abs(eL-eR)/Math.max(eL,eR) > 0.1) {
            plans.push({eid:'eye_squint',name:'眯眼',area:'鱼尾纹',sets:3,reps:15});
        }
        if (!plans.length) {
            plans.push({eid:'mouth_twist',name:'扭嘴',area:'日常保养',sets:2,reps:10});
            plans.push({eid:'eye_squint',name:'眯眼',area:'日常保养',sets:2,reps:10});
        }
        recEl.innerHTML = plans.map(function(p){ return '<div style="border-left:3px solid #0f0;padding:6px 10px;margin:4px 0;background:#1a1a3e"><b>'+p.name+'</b> <span style="color:#888;float:right">'+p.area+'</span><br><small>'+p.sets+'组×'+p.reps+'次</small></div>'; }).join('');
        exSel.innerHTML = plans.map(function(p){ return '<option value="'+p.eid+'">'+p.name+' ('+p.area+')</option>'; }).join('');
        trainStart.style.display = 'block';
        detectBtn.textContent = '📷 重新检测';
    }

    if (detectBtn) detectBtn.onclick = doDetect;

    // ── Training ─────────────────────────────────────────────
    if (startBtn) startBtn.onclick = function() {
        var type = exSel.value, A, HF = window.HarFaceEngine;
        if (!HF) { alert('HarFaceEngine not loaded'); return; }
        if (type === 'mouth_twist') A = new HF.MouthTwistAnalyzer();
        else if (type === 'puff_cheek') A = new HF.PuffCheekAnalyzer();
        else if (type === 'eye_squint') A = new HF.EyeSquintAnalyzer();
        if (!A) return;
        analyzer = A; training = true;
        document.getElementById('face-detect-bar').style.display = 'none';
        resultEl.style.display = 'none'; recEl.style.display = 'none';
        trainStart.style.display = 'none'; trainStats.style.display = 'block';
        exName.textContent = exSel.options[exSel.selectedIndex].text;
        repEl.textContent = '0'; alertsEl.style.display = 'none';
    };

    if (backBtn) backBtn.onclick = function() {
        training = false;
        if (analyzer) analyzer.reset();
        analyzer = null;
        document.getElementById('face-detect-bar').style.display = 'flex';
        resultEl.style.display = 'block'; recEl.style.display = 'block';
        trainStats.style.display = 'none';
        trainStart.style.display = 'block';
    };

    if (resetBtn) resetBtn.onclick = function() {
        if (analyzer) analyzer.reset();
        repEl.textContent = '0'; alertsEl.style.display = 'none';
    };

    if (flipBtn) flipBtn.onclick = async function() {
        facing = facing === 'user' ? 'environment' : 'user';
        await openCam(facing);
    };

    // ── Mode entry/exit ──────────────────────────────────────
    window.showFaceMode = async function() {
        panel.style.display = 'block';
        trainStats.style.display = 'none';
        trainStart.style.display = 'none';
        if (document.getElementById('face-detect-bar'))
            document.getElementById('face-detect-bar').style.display = 'flex';
        resultEl.style.display = 'block';
        recEl.style.display = 'block';
        resultEl.innerHTML = '<p style="color:#888">⏳ 加载模型...</p>';

        try {
            await initFL();
            resultEl.innerHTML = '<p style="color:#888">📷 启动摄像头...</p>';
            await openCam(facing);
            resultEl.innerHTML = '<p style="color:#888">✅ 就绪，点击「拍照检测」</p>';
            loop();
        } catch(e) {
            resultEl.innerHTML = '<p style="color:#f66">❌ 初始化失败: ' + e.message + '</p>';
        }
    };

    window.hideFaceMode = function() {
        training = false;
        stopLoop();
        if (analyzer) analyzer.reset();
        analyzer = null;
        if (stream) { stream.getTracks().forEach(function(t){t.stop()}); stream = null; }
        panel.style.display = 'none';
    };
})();
