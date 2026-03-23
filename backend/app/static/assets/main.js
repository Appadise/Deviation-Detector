import { getHealth, getModelStatus, getSchema, scoreCsv, scoreRecord, trainModel } from './api';
import { renderFeatureImportance, renderModelMeta, renderPreviewTable, renderRecordResult, renderSchemaTable, renderSummaryCards, setMessage } from './render';
const appStatus = document.querySelector('#appStatus');
const modelStatusBadge = document.querySelector('#modelStatusBadge');
const trainForm = document.querySelector('#trainForm');
const trainFile = document.querySelector('#trainFile');
const contaminationInput = document.querySelector('#contamination');
const trainButton = document.querySelector('#trainButton');
const trainMessage = document.querySelector('#trainMessage');
const trainCards = document.querySelector('#trainCards');
const scoreForm = document.querySelector('#scoreForm');
const scoreFile = document.querySelector('#scoreFile');
const scoreButton = document.querySelector('#scoreButton');
const scoreMessage = document.querySelector('#scoreMessage');
const scoreCards = document.querySelector('#scoreCards');
const previewBody = document.querySelector('#previewBody');
const schemaBody = document.querySelector('#schemaBody');
const modelMetaList = document.querySelector('#modelMetaList');
const modelMetrics = document.querySelector('#modelMetrics');
const downloadLatest = document.querySelector('#downloadLatest');
const recordForm = document.querySelector('#recordForm');
const recordInput = document.querySelector('#recordInput');
const recordMessage = document.querySelector('#recordMessage');
const recordResult = document.querySelector('#recordResult');
const defaultRecordPayload = {
    timestamp: '2026-03-14T10:25:00Z',
    entity_type: 'item',
    entity_id: 'ITEM-9001-1',
    product_id: 'ITEM-9001-1',
    sku: 'SKU-LAPTOP',
    parcel_id: 'PAR-9001',
    order_id: 'ORD-9001',
    event_type: 'packed',
    location: 'BERLIN_SORT',
    carrier: 'DHL',
    route_code: 'R-DE-01',
    operator_id: 'OP-100',
    warehouse_id: 'WH-01',
    quantity: 1,
    expected_quantity: 1,
    weight: 1.7,
    expected_weight: 1.7,
    order_value: 980,
    scan_confidence: 0.97,
    customer_segment: 'enterprise'
};
let latestPreview = [];
let latestMetadata;
function setLoading(button, loading, loadingLabel, defaultLabel) {
    button.disabled = loading;
    button.textContent = loading ? loadingLabel : defaultLabel;
}
function updateModelStatus(metadata, ready) {
    latestMetadata = metadata;
    const modelReady = ready ?? Boolean(metadata?.model_ready);
    modelStatusBadge.textContent = modelReady ? 'Trained locally' : 'Not trained';
    renderModelMeta(modelMetaList, metadata);
    renderFeatureImportance(modelMetrics, metadata);
}
function applyPreview(rows) {
    latestPreview = rows;
    renderPreviewTable(previewBody, latestPreview);
}
function enableDownload(url) {
    if (url) {
        downloadLatest.href = url;
        downloadLatest.classList.remove('disabled');
        downloadLatest.setAttribute('aria-disabled', 'false');
    }
    else {
        downloadLatest.href = '#';
        downloadLatest.classList.add('disabled');
        downloadLatest.setAttribute('aria-disabled', 'true');
    }
}
async function boot() {
    console.log('[FlowGuard UI] Boot sequence started');
    recordInput.value = JSON.stringify(defaultRecordPayload, null, 2);
    applyPreview([]);
    try {
        const [health, schemaResponse, modelStatus] = await Promise.all([getHealth(), getSchema(), getModelStatus()]);
        appStatus.textContent = `${health.status.toUpperCase()} · v${health.version}`;
        renderSchemaTable(schemaBody, schemaResponse.schema.reference);
        updateModelStatus(modelStatus.metadata ?? schemaResponse.model_metadata, modelStatus.model_ready);
    }
    catch (error) {
        const message = error instanceof Error ? error.message : 'Application initialization failed';
        appStatus.textContent = 'Offline';
        setMessage(trainMessage, message, true);
        setMessage(scoreMessage, message, true);
    }
}
trainForm.addEventListener('submit', async (event) => {
    event.preventDefault();
    if (!trainFile.files?.[0]) {
        setMessage(trainMessage, 'Please choose a training CSV file.', true);
        return;
    }
    const contamination = Number(contaminationInput.value || '0.05');
    setLoading(trainButton, true, 'Training…', 'Train local model');
    setMessage(trainMessage, 'Uploading training file and fitting the local model.');
    try {
        const response = await trainModel(trainFile.files[0], contamination);
        setMessage(trainMessage, response.message);
        const metrics = response.metadata.supervised_metrics ?? {};
        renderSummaryCards(trainCards, [
            { label: 'Rows trained', value: String(response.metadata.rows_trained ?? '—') },
            { label: 'Mode', value: String(response.metadata.label_mode ?? '—') },
            { label: 'Threshold', value: typeof response.metadata.anomaly_threshold === 'number' ? response.metadata.anomaly_threshold.toFixed(4) : '—' },
            { label: 'Precision', value: typeof metrics.precision === 'number' ? metrics.precision.toFixed(4) : '—' },
            { label: 'Recall', value: typeof metrics.recall === 'number' ? metrics.recall.toFixed(4) : '—' },
            { label: 'F1', value: typeof metrics.f1 === 'number' ? metrics.f1.toFixed(4) : '—' },
        ]);
        updateModelStatus(response.metadata, true);
        applyPreview(response.preview);
        enableDownload(undefined);
    }
    catch (error) {
        const message = error instanceof Error ? error.message : 'Training failed';
        setMessage(trainMessage, message, true);
    }
    finally {
        setLoading(trainButton, false, 'Training…', 'Train local model');
    }
});
scoreForm.addEventListener('submit', async (event) => {
    event.preventDefault();
    if (!scoreFile.files?.[0]) {
        setMessage(scoreMessage, 'Please choose a scoring CSV file.', true);
        return;
    }
    setLoading(scoreButton, true, 'Scoring…', 'Score dataset');
    setMessage(scoreMessage, 'Scoring the uploaded dataset with the local model.');
    try {
        const response = await scoreCsv(scoreFile.files[0]);
        setMessage(scoreMessage, response.message);
        renderSummaryCards(scoreCards, [
            { label: 'Rows scored', value: String(response.rows_scored) },
            { label: 'Anomalies', value: String(response.anomaly_count) },
            { label: 'Anomaly rate', value: response.anomaly_rate.toFixed(4) },
            { label: 'Average risk', value: response.average_risk_score.toFixed(4) },
        ]);
        applyPreview(response.preview);
        enableDownload(response.download_url);
    }
    catch (error) {
        const message = error instanceof Error ? error.message : 'Scoring failed';
        setMessage(scoreMessage, message, true);
    }
    finally {
        setLoading(scoreButton, false, 'Scoring…', 'Score dataset');
    }
});
recordForm.addEventListener('submit', async (event) => {
    event.preventDefault();
    setMessage(recordMessage, 'Scoring the provided event locally.');
    renderRecordResult(recordResult);
    try {
        const payload = JSON.parse(recordInput.value);
        const response = await scoreRecord(payload);
        setMessage(recordMessage, response.message);
        renderRecordResult(recordResult, response.record);
    }
    catch (error) {
        const message = error instanceof Error ? error.message : 'Record scoring failed';
        setMessage(recordMessage, message, true);
    }
});
void boot();
