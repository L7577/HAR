/**
 * UI controller — updates DOM with analysis results.
 */

window.UI = (() => {
    function updateStats(state, repCount, angles, alerts) {
        const stateEl = document.getElementById('state-display');
        const countEl = document.getElementById('rep-count');
        const leftKneeEl = document.getElementById('left-knee-angle');
        const rightKneeEl = document.getElementById('right-knee-angle');
        const torsoEl = document.getElementById('torso-angle');
        const alertsEl = document.getElementById('alerts');

        if (stateEl) stateEl.textContent = state || '--';
        if (countEl) countEl.textContent = repCount || 0;
        if (leftKneeEl && angles) leftKneeEl.textContent = `${angles.left_knee || '--'}°`;
        if (rightKneeEl && angles) rightKneeEl.textContent = `${angles.right_knee || '--'}°`;
        if (torsoEl && angles) torsoEl.textContent = `${angles.torso || '--'}°`;

        if (alertsEl) {
            if (alerts && alerts.length > 0) {
                alertsEl.innerHTML = alerts.map(a => `<div class="alert">⚠ ${a}</div>`).join('');
                alertsEl.style.display = 'block';
            } else {
                alertsEl.style.display = 'none';
            }
        }
    }

    function showMode(mode) {
        const realtimePanel = document.getElementById('realtime-panel');
        const uploadPanel = document.getElementById('upload-panel');
        const facePanel = document.getElementById('face-panel');
        if (mode === 'face') {
            if (realtimePanel) realtimePanel.style.display = 'none';
            if (uploadPanel) uploadPanel.style.display = 'none';
            if (typeof showFaceMode === 'function') showFaceMode();
        } else {
            if (typeof hideFaceMode === 'function') hideFaceMode();
            if (mode === 'realtime') {
                if (realtimePanel) realtimePanel.style.display = 'block';
                if (uploadPanel) uploadPanel.style.display = 'none';
            } else {
                if (realtimePanel) realtimePanel.style.display = 'none';
                if (uploadPanel) uploadPanel.style.display = 'block';
            }
        }
    }

    function setUploadProgress(percent) {
        const bar = document.getElementById('progress-bar');
        if (bar) bar.style.width = `${percent}%`;
    }

    function showReport(report) {
        const reportEl = document.getElementById('report-content');
        if (!reportEl) return;

        const s = report.summary;
        reportEl.innerHTML = `
            <h3>分析完成</h3>
            <p>总次数: ${report.total_reps}</p>
            <p>优秀: ${s.good_reps} | 深度不足: ${s.shallow_reps} | 姿态不佳: ${s.poor_form_reps}</p>
            <p>平均深度: ${s.avg_depth}°</p>
            <div class="rep-list">
                ${report.reps.map((r, i) => `
                    <div class="rep-item ${r.grade}">
                        <span>#${r.rep_number}</span>
                        <span>深度: ${r.depth_angle}°</span>
                        <span>躯干: ${r.torso_deviation}°</span>
                        <span class="grade">${r.grade === 'good' ? '✓ 优秀' : r.grade === 'shallow' ? '△ 深度不足' : '✗ 姿态不佳'}</span>
                        ${r.alerts.length ? `<span class="alerts">${r.alerts.join(', ')}</span>` : ''}
                    </div>
                `).join('')}
            </div>
        `;
    }

    return { updateStats, showMode, setUploadProgress, showReport };
})();
