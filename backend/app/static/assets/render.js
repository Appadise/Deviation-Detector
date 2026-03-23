function formatValue(value) {
    if (typeof value === 'number') {
        return Number.isInteger(value) ? String(value) : value.toFixed(4);
    }
    if (value === null || value === undefined || value === '') {
        return '—';
    }
    return String(value);
}
export function setMessage(element, message, isError = false) {
    element.textContent = message;
    element.style.color = isError ? '#8b0000' : '#5a5a5a';
}
export function renderSummaryCards(element, summary) {
    element.innerHTML = summary
        .map((item) => `
        <article class="summary-card">
          <span class="label">${item.label}</span>
          <strong class="value">${item.value}</strong>
        </article>
      `)
        .join('');
}
export function renderSchemaTable(element, fields) {
    element.innerHTML = fields
        .map((field) => `
        <tr>
          <td>${field.name}</td>
          <td>${field.required ? 'Yes' : 'No'}</td>
          <td>${field.type}</td>
          <td>${field.description}</td>
        </tr>
      `)
        .join('');
}
export function renderPreviewTable(element, rows) {
    if (rows.length === 0) {
        element.innerHTML = `
      <tr>
        <td colspan="10">No rows to display yet.</td>
      </tr>
    `;
        return;
    }
    element.innerHTML = rows
        .map((row) => `
        <tr>
          <td>${formatValue(row.timestamp)}</td>
          <td>${formatValue(row.entity_type)}</td>
          <td>${formatValue(row.entity_id)}</td>
          <td>${formatValue(row.parcel_id)}</td>
          <td>${formatValue(row.event_type)}</td>
          <td>${formatValue(row.location)}</td>
          <td>${formatValue(row.route_code)}</td>
          <td>${typeof row.risk_score === 'number' ? row.risk_score.toFixed(4) : '—'}</td>
          <td><span class="risk-badge">${formatValue(row.risk_band)}</span></td>
          <td>${formatValue(row.reason_summary)}</td>
        </tr>
      `)
        .join('');
}
export function renderModelMeta(element, metadata) {
    if (!metadata || !metadata.model_ready) {
        element.innerHTML = '<div class="meta-row"><span>Status</span><strong>No trained model available</strong></div>';
        return;
    }
    const rows = [
        { label: 'Trained at', value: formatValue(metadata.trained_at) },
        { label: 'Rows trained', value: formatValue(metadata.rows_trained) },
        { label: 'Label mode', value: formatValue(metadata.label_mode) },
        { label: 'Anomaly threshold', value: formatValue(metadata.anomaly_threshold) },
        { label: 'Expected anomaly rate', value: formatValue(metadata.contamination) },
    ];
    element.innerHTML = rows
        .map((row) => `
        <div class="meta-row">
          <span>${row.label}</span>
          <strong>${row.value}</strong>
        </div>
      `)
        .join('');
}
export function renderFeatureImportance(element, metadata) {
    const metrics = metadata?.supervised_metrics ?? {};
    const importance = metadata?.feature_importance ?? [];
    const metricEntries = Object.entries(metrics)
        .map(([key, value]) => `
        <div class="feature-pill">
          <span>${key}</span>
          <strong>${value.toFixed(4)}</strong>
        </div>
      `)
        .join('');
    const importanceEntries = importance
        .slice(0, 8)
        .map((item) => `
        <div class="feature-pill">
          <span>${item.feature}</span>
          <strong>${item.importance.toFixed(4)}</strong>
        </div>
      `)
        .join('');
    if (!metricEntries && !importanceEntries) {
        element.innerHTML = '<div class="feature-pill"><span>Mode</span><strong>Anomaly only</strong></div>';
        return;
    }
    element.innerHTML = `${metricEntries}${importanceEntries}`;
}
export function renderRecordResult(element, record) {
    if (!record) {
        element.innerHTML = '';
        return;
    }
    const entries = Object.entries(record)
        .map(([key, value]) => `
        <div class="meta-row">
          <span>${key}</span>
          <strong>${formatValue(value)}</strong>
        </div>
      `)
        .join('');
    element.innerHTML = `<article class="result-card">${entries}</article>`;
}
