/**
 * API client — communicates with backend REST API.
 */

window.API = (() => {
    const BASE_URL = window.HAR_CONFIG?.backendUrl || '';

    async function uploadVideo(file, exercise = 'squat') {
        const formData = new FormData();
        formData.append('file', file);
        const resp = await fetch(`${BASE_URL}/api/upload?exercise=${encodeURIComponent(exercise)}`, {
            method: 'POST',
            body: formData,
        });
        if (!resp.ok) {
            const err = await resp.json().catch(() => ({ detail: resp.statusText }));
            throw new Error(err.detail || 'Upload failed');
        }
        return resp.json();
    }

    async function getTaskStatus(taskId) {
        const resp = await fetch(`${BASE_URL}/api/task/${encodeURIComponent(taskId)}`);
        if (!resp.ok) throw new Error('Failed to get task status');
        return resp.json();
    }

    async function getReport(taskId) {
        const resp = await fetch(`${BASE_URL}/api/report/${encodeURIComponent(taskId)}`);
        if (!resp.ok) throw new Error('Failed to get report');
        return resp.json();
    }

    async function pollUntilComplete(taskId, intervalMs = 1000) {
        while (true) {
            const status = await getTaskStatus(taskId);
            if (status.status === 'completed' || status.status === 'failed') {
                return status;
            }
            await new Promise(r => setTimeout(r, intervalMs));
        }
    }

    return { uploadVideo, getTaskStatus, getReport, pollUntilComplete };
})();
