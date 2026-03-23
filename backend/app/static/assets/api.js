async function parseJson(response) {
    if (!response.ok) {
        const payload = await response.json().catch(() => ({ detail: 'Request failed' }));
        const message = typeof payload.detail === 'string' ? payload.detail : 'Request failed';
        throw new Error(message);
    }
    return response.json();
}
export async function getHealth() {
    console.log('[FlowGuard UI] Fetching health status');
    const response = await fetch('/api/v1/health');
    return parseJson(response);
}
export async function getSchema() {
    console.log('[FlowGuard UI] Fetching schema');
    const response = await fetch('/api/v1/schema');
    return parseJson(response);
}
export async function getModelStatus() {
    console.log('[FlowGuard UI] Fetching model status');
    const response = await fetch('/api/v1/model-status');
    return parseJson(response);
}
export async function trainModel(file, contamination) {
    console.log('[FlowGuard UI] Uploading training dataset');
    const body = new FormData();
    body.append('file', file);
    body.append('contamination', String(contamination));
    const response = await fetch('/api/v1/train', {
        method: 'POST',
        body,
    });
    return parseJson(response);
}
export async function scoreCsv(file) {
    console.log('[FlowGuard UI] Uploading scoring dataset');
    const body = new FormData();
    body.append('file', file);
    const response = await fetch('/api/v1/score', {
        method: 'POST',
        body,
    });
    return parseJson(response);
}
export async function scoreRecord(record) {
    console.log('[FlowGuard UI] Sending single event for scoring');
    const response = await fetch('/api/v1/score-record', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify({ record }),
    });
    return parseJson(response);
}
