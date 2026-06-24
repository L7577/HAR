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

            if (training && analyzer) {
                var st = analyzer.process(latestKps);
                phaseEl.textContent = st.phase || '--';
                repEl.textContent = st.rep_count || 0;
                dispEl.textContent = (st.displacement * 100).toFixed(1) + '%';
                if (st.metrics) {
                    symEl.textContent = (st.metrics.symmetry * 100).toFixed(0) + '%';
                    holdEl.textContent = st.hold_frames ? st.hold_frames + '帧' : '--';
                }
                if (st.alerts && st.alerts.length) {
                    alertsEl.style.display = 'block';
                    alertsEl.innerHTML = st.alerts.map(function(a){return'<div class="alert">'+a+'</div>';}).join('');
                } else { alertsEl.style.display = 'none'; }
            }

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

    // ── Detection → backend API ──────────────────────────────
    function doDetect() {
        if (!latestKps) { resultEl.innerHTML = '<p style="color:#f66">未检测到面部</p>'; return; }
        detectBtn.textContent = '分析中...';
        detectBtn.disabled = true;

        // Capture frame to base64
        var snapCanvas = document.createElement('canvas');
        snapCanvas.width = video.videoWidth || 640;
        snapCanvas.height = video.videoHeight || 480;
        var sctx = snapCanvas.getContext('2d');
        sctx.drawImage(video, 0, 0);
        var frameB64 = snapCanvas.toDataURL('image/jpeg', 0.8);

        // Build keypoints array
        var kpsArr = [];
        for (var i = 0; i < latestKps.length; i++) {
            var k = latestKps[i];
            kpsArr.push({x: k.x, y: k.y, z: k.z || 0, visibility: k.visibility != null ? k.visibility : 1.0});
        }

        // Call backend
        fetch('/api/face/detect', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({frame: frameB64, keypoints: kpsArr}),
        })
        .then(function(r) { return r.json(); })
        .then(function(report) {
            if (report.detail) throw new Error(report.detail);
            renderReport(report);
            detectBtn.textContent = '📷 重新检测';
            detectBtn.disabled = false;
        })
        .catch(function(e) {
            resultEl.innerHTML = '<p style="color:#f66">❌ 分析失败: ' + e.message + '</p>';
            detectBtn.textContent = '📷 拍照检测';
            detectBtn.disabled = false;
        });
    }

    function renderReport(report) {
        var color = report.overall_score >= 85 ? '#0f0' : report.overall_score >= 70 ? '#fc0' : '#f66';
        var grade = report.overall_score >= 85 ? '优秀' : report.overall_score >= 70 ? '良好' : '需改善';

        // Group regions by concern
        var regionNames = {
            'nasolabial_left':'左法令纹','nasolabial_right':'右法令纹',
            'crow_feet_left':'左鱼尾纹','crow_feet_right':'右鱼尾纹',
            'glabella':'眉间纹','forehead':'抬头纹',
            'under_eye_left':'左眼下','under_eye_right':'右眼下',
            'marionette_left':'左嘴角纹','marionette_right':'右嘴角纹',
            'cheek_texture':'面颊毛孔','nose_texture':'鼻部毛孔'
        };
        var rows = '';
        for (var i = 0; i < report.regions.length; i++) {
            var r = report.regions[i];
            var rc = r.score < 25 ? '#0f0' : r.score < 45 ? '#fc0' : '#f66';
            rows += '<div style="display:flex;justify-content:space-between;padding:2px 8px"><span>'+(regionNames[r.region]||r.region)+'</span><span style="color:'+rc+'">'+r.score.toFixed(0)+' <small>'+r.grade+'</small></span></div>';
        }

        resultEl.innerHTML =
            '<div style="text-align:center;padding:8px">'+
            '<div style="font-size:42px;color:'+color+';font-weight:bold">'+report.overall_score.toFixed(0)+'</div>'+
            '<div style="color:'+color+'">'+grade+' · 皮肤年龄指数 '+report.skin_age_index+'</div>'+
            '<div style="margin-top:8px;font-size:0.8rem;color:#aaa">'+
            '对称度 '+(report.symmetry_score||0).toFixed(0)+'% · 肤色均匀度 '+(report.skin_tone_uniformity||0).toFixed(0)+'%'+
            '</div>'+
            '<div style="margin-top:8px;text-align:left;font-size:0.85rem">'+rows+'</div>'+
            '</div>';

        // Recommendations
        if (report.recommendations && report.recommendations.length) {
            recEl.innerHTML = report.recommendations.map(function(p){
                return '<div style="border-left:3px solid #0f0;padding:6px 10px;margin:4px 0;background:#1a1a3e"><b>'+p.display_name+'</b> <span style="color:#888;float:right">'+p.target_area+'</span><br><small>'+p.sets+'组×'+p.reps_per_set+'次'+(p.hold_seconds?' 保持'+p.hold_seconds+'秒':'')+'</small></div>';
            }).join('');
            exSel.innerHTML = report.recommendations.map(function(p){
                return '<option value="'+p.exercise_id+'">'+p.display_name+' ('+p.target_area+')</option>';
            }).join('');
            trainStart.style.display = 'block';
        }
    }

    if (detectBtn) detectBtn.onclick = doDetect;

    // ── Inline analyzer classes (no external dependency) ──────
    function Thresholder(thresh, dead) {
        this.thresh = thresh || 0.04; this.dead = dead || 0.01;
        this.active = false; this.count = 0;
    }
    Thresholder.prototype.update = function(v) {
        var a = Math.abs(v), phase, done = false;
        if (!this.active) { if (a >= this.thresh) { this.active = true; phase = 'active'; } else phase = 'ready'; }
        else { if (a <= this.dead) { this.active = false; this.count++; done = true; phase = 'return'; } else phase = 'active'; }
        return { phase: phase, rep_count: this.count, displacement: a, repCompleted: done };
    };
    Thresholder.prototype.reset = function() { this.active = false; this.count = 0; };

    function MouthTwist() { this.det = new Thresholder(0.04, 0.01); this.ref = null; }
    MouthTwist.prototype.calc = function(kps) {
        if (!this.ref) this.ref = kps.map(function(k){ return {x:k.x,y:k.y}; });
    var r = _refD(kps), lh=0, rh=0;
    if (r>1e-9) { lh=(kps[61].x-this.ref[61].x)/r; rh=(kps[291].x-this.ref[291].x)/r; }
    // Symmetry: mouth corners distance from midline
    var mid = kps[168].x, ld=Math.abs(kps[61].x-mid), rd=Math.abs(kps[291].x-mid);
    var sym = Math.max(ld,rd)>1e-9 ? Math.min(ld,rd)/Math.max(ld,rd) : 1;
    return { left_h:lh, right_h:rh, avg_disp: Math.abs(lh+rh)/2, symmetry: sym };
    };
    MouthTwist.prototype.upd = function(m) { var s=this.det.update(m.avg_disp); return {phase:s.phase,rep_count:this.det.count,displacement:s.displacement}; };
    MouthTwist.prototype.alerts = function(m,s) { var a=[]; if(m.symmetry<0.8)a.push('嘴部动作不对称'); if(s.phase==='active'&&m.avg_disp<0.03)a.push('扭动幅度大一些'); return a; };
    MouthTwist.prototype.process = function(kps) { var m=this.calc(kps),s=this.upd(m); return {phase:s.phase,rep_count:s.rep_count,displacement:s.displacement,metrics:m,alerts:this.alerts(m,s)}; };
    MouthTwist.prototype.reset = function() { this.det.reset(); this.ref = null; };

    function PuffCheek() { this.det = new Thresholder(0.04, 0.01); this.ref = null; this.hf = 0; }
    PuffCheek.prototype.calc = function(kps) {
        if (!this.ref) this.ref = kps.map(function(k){ return {x:k.x,y:k.y}; });
    var midX = (kps[168].x+kps[1].x)/2, r = _refD(kps);
    var lr = r>1e-9 ? Math.abs(kps[116].x-midX)/r : 0;
    var rr = r>1e-9 ? Math.abs(kps[345].x-midX)/r : 0;
    var rlr = _refD(this.ref)>1e-9 ? Math.abs(this.ref[116].x-(this.ref[168].x+this.ref[1].x)/2)/_refD(this.ref) : 0;
    var rrr = _refD(this.ref)>1e-9 ? Math.abs(this.ref[345].x-(this.ref[168].x+this.ref[1].x)/2)/_refD(this.ref) : 0;
    var le=Math.max(0,lr-rlr), re=Math.max(0,rr-rrr);
    var mid=kps[168].x, ld=Math.abs(kps[116].x-mid), rd=Math.abs(kps[345].x-mid);
    var sym=Math.max(ld,rd)>1e-9?Math.min(ld,rd)/Math.max(ld,rd):1;
    return { left_exp:le, right_exp:re, avg_exp:(le+re)/2, symmetry:sym };
    };
    PuffCheek.prototype.upd = function(m) { var s=this.det.update(m.avg_exp); return {phase:s.phase,rep_count:this.det.count,displacement:s.displacement,hold_frames:0,is_holding:false}; };
    PuffCheek.prototype.alerts = function(m,s) { var a=[]; if(m.symmetry<0.8)a.push('鼓腮不对称'); if(s.phase==='active'&&m.avg_exp<0.03)a.push('鼓气大一些'); return a; };
    PuffCheek.prototype.process = function(kps) { var m=this.calc(kps),s=this.upd(m); return {phase:s.phase,rep_count:s.rep_count,displacement:s.displacement,metrics:m,alerts:this.alerts(m,s)}; };
    PuffCheek.prototype.reset = function() { this.det.reset(); this.ref = null; };

    function EyeSquint() { this.counter = {count:0,moving:false,returning:false,peak:0,prev:0}; this.bl=null; this.br=null; }
    EyeSquint.prototype.calc = function(kps) {
        function ear(side) { var o=side==='left'?[133,33,159,145]:[362,263,386,374]; var v=Math.hypot(kps[o[2]].x-kps[o[3]].x,kps[o[2]].y-kps[o[3]].y); var h=Math.hypot(kps[o[0]].x-kps[o[1]].x,kps[o[0]].y-kps[o[1]].y); return h>1e-9?v/h:0; }
    var le=ear('left'), re=ear('right');
    if (this.bl===null) { this.bl=le; this.br=re; }
    var mid=kps[168].x, ld=Math.abs(kps[133].x-mid), rd=Math.abs(kps[362].x-mid);
    var sym=Math.max(ld,rd)>1e-9?Math.min(ld,rd)/Math.max(ld,rd):1;
    return { left_er:le, right_er:re, left_close:Math.max(0,this.bl-le), right_close:Math.max(0,this.br-re), avg_close:(Math.max(0,this.bl-le)+Math.max(0,this.br-re))/2, symmetry:sym };
    };
    EyeSquint.prototype.upd = function(m) {
        var c=this.counter, v=m.avg_close;
        if (!c.moving && !c.returning) { if (v>0.02) { c.moving=true; c.peak=v; c.prev=v; } return {phase:c.moving?'moving':'idle',rep_count:c.count,displacement:v}; }
        if (c.moving) { if (v>c.peak) c.peak=v; if (v<c.prev&&c.peak>0.02) { c.returning=true; c.moving=false; } c.prev=v; if (!c.returning) return {phase:'moving',rep_count:c.count,displacement:v}; }
        if (v<=0.02) { if (c.peak>0.03) c.count++; c.moving=false; c.returning=false; c.peak=0; c.prev=0; return {phase:'idle',rep_count:c.count,displacement:v}; }
        return {phase:'returning',rep_count:c.count,displacement:v};
    };
    EyeSquint.prototype.alerts = function(m,s) { var a=[]; if(m.symmetry<0.85)a.push('双眼用力不均匀'); if(s.phase==='moving'&&m.avg_close<0.015)a.push('再眯紧一些'); return a; };
    EyeSquint.prototype.process = function(kps) { var m=this.calc(kps),s=this.upd(m); return {phase:s.phase,rep_count:s.rep_count,displacement:s.displacement,metrics:m,alerts:this.alerts(m,s)}; };
    EyeSquint.prototype.reset = function() { this.counter = {count:0,moving:false,returning:false,peak:0,prev:0}; this.bl=null; this.br=null; };

    function _refD(kps) { return Math.hypot(kps[168].x-kps[1].x, kps[168].y-kps[1].y); }

    // ── Training ─────────────────────────────────────────────
    if (startBtn) startBtn.onclick = function() {
        var type = exSel.value, A;
        if (type === 'mouth_twist') A = new MouthTwist();
        else if (type === 'puff_cheek') A = new PuffCheek();
        else if (type === 'eye_squint') A = new EyeSquint();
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
