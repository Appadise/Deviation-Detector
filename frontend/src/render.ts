import type {
  AvailableDimension,
  CaseSummary,
  DisplayColumn,
  FeedbackItem,
  ModelMetadata,
  RouteSummary,
  RunSummary,
  SchemaField,
  ScoredPreviewRow,
  TrainingReviewItem,
  ValidationSummary,
} from './types.js'
import {
  formatCoveragePercent,
  getAvailableDimensionCoverage,
  getAvailableDimensionName,
  getDisplayColumnKey,
  getDisplayColumnLabel,
  isAvailableDimensionEnabled,
} from './types.js'

type DiagnosticSeverity = 'good' | 'warning' | 'critical'

interface DiagnosticItem {
  severity: DiagnosticSeverity
  title: string
  detail: string
}

interface TrainingDiagnosticBundle {
  statusLabel: string
  statusSeverity: DiagnosticSeverity
  items: DiagnosticItem[]
  recommendations: string[]
}

interface ColumnDef {
  key: string
  label: string
}

function escapeHtml(value: string): string {
  return value
    .split('&').join('&amp;')
    .split('<').join('&lt;')
    .split('>').join('&gt;')
    .split('"').join('&quot;')
    .split("'").join('&#39;')
}

function asRecord(value: unknown): Record<string, unknown> {
  if (value && typeof value === 'object' && !Array.isArray(value)) {
    return value as Record<string, unknown>
  }
  return {}
}

function readValue(value: unknown, key: string): unknown {
  if (!value || typeof value !== 'object') {
    return undefined
  }
  return (value as Record<string, unknown>)[key]
}

function asNumber(value: unknown): number | undefined {
  if (typeof value === 'number' && Number.isFinite(value)) {
    return value
  }
  if (typeof value === 'string') {
    const parsed = Number(value)
    if (Number.isFinite(parsed)) {
      return parsed
    }
  }
  return undefined
}

function asBoolean(value: unknown): boolean | undefined {
  if (typeof value === 'boolean') {
    return value
  }
  if (typeof value === 'string') {
    const normalized = value.trim().toLowerCase()
    if (normalized === 'true') {
      return true
    }
    if (normalized === 'false') {
      return false
    }
  }
  return undefined
}

function isMeaningfulValue(value: unknown): boolean {
  if (value === null || value === undefined) {
    return false
  }
  if (typeof value === 'number') {
    return Number.isFinite(value)
  }
  if (typeof value === 'boolean') {
    return true
  }
  const text = String(value).trim().toLowerCase()
  return text !== '' && text !== 'unknown' && text !== 'none' && text !== 'null' && text !== 'nan' && text !== 'no_parcel' && text !== '—'
}

function formatNumber(value: number, digits = 4): string {
  return Number.isInteger(value) ? String(value) : value.toFixed(digits)
}

function formatValue(value: unknown, digits = 4): string {
  if (value === null || value === undefined) {
    return '—'
  }
  if (typeof value === 'number') {
    return formatNumber(value, digits)
  }
  if (typeof value === 'boolean') {
    return value ? 'Yes' : 'No'
  }
  const text = String(value).trim()
  return text.length > 0 ? text : '—'
}

function formatCellValue(key: string, value: unknown): string {
  if (!isMeaningfulValue(value)) {
    return '—'
  }

  if (
    key === 'risk_score' ||
    key === 'max_risk_score' ||
    key === 'average_risk_score' ||
    key === 'peer_mean_risk'
  ) {
    const numeric = asNumber(value)
    return numeric === undefined ? '—' : formatNumber(numeric, 4)
  }

  if (key === 'peer_z_score') {
    const numeric = asNumber(value)
    return numeric === undefined ? '—' : formatNumber(numeric, 2)
  }

  if (key === 'anomaly_rate' || key === 'predicted_positive_rate' || key === 'coverage') {
    const numeric = asNumber(value)
    return numeric === undefined ? '—' : formatCoveragePercent(numeric)
  }

  return formatValue(value)
}

function severityStyle(severity: DiagnosticSeverity): string {
  if (severity === 'critical') {
    return 'border:1px solid #d32f2f;background:#fff5f5;color:#7a1111;border-radius:16px;padding:14px;'
  }
  if (severity === 'warning') {
    return 'border:1px solid #c9a227;background:#fffdf4;color:#6f5600;border-radius:16px;padding:14px;'
  }
  return 'border:1px solid #1f1f1f;background:#ffffff;color:#1f1f1f;border-radius:16px;padding:14px;'
}

function prettyKey(key: string): string {
  const mapped: Record<string, string> = {
    timestamp: 'Timestamp',
    event_type: 'Event',
    case_id: 'Case ID',
    entity_id: 'Entity ID',
    entity_type: 'Entity type',
    product_id: 'Product ID',
    sku: 'SKU',
    parcel_id: 'Parcel ID',
    order_id: 'Order ID',
    operator_id: 'Actor',
    warehouse_id: 'System',
    location: 'Location',
    carrier: 'Carrier',
    route_code: 'Route',
    risk_score: 'Risk',
    risk_band: 'Band',
    confidence_level: 'Confidence',
    anomaly_type: 'Type',
    reason_summary: 'Reason',
    recommended_action: 'Recommended action',
    assigned_label: 'Label',
    order_value: 'Value',
    label: 'Label',
    created_at: 'Created at',
  }

  if (mapped[key]) {
    return mapped[key]
  }

  return key
    .split('_')
    .filter((part) => part.length > 0)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(' ')
}

function getValidationSummary(metadata?: ModelMetadata): ValidationSummary {
  const raw = asRecord(metadata?.validation_summary ?? metadata?.validation_details)
  return {
    metric_basis: typeof raw.metric_basis === 'string' ? raw.metric_basis : undefined,
    train_cases: asNumber(raw.train_cases),
    validation_cases: asNumber(raw.validation_cases),
    validation_positive_cases: asNumber(raw.validation_positive_cases),
    validation_negative_cases: asNumber(raw.validation_negative_cases),
    holdout_detected: asBoolean(raw.holdout_detected),
    predicted_positive_rate: asNumber(raw.predicted_positive_rate),
    precision: asNumber(raw.precision),
    recall: asNumber(raw.recall),
    f1: asNumber(raw.f1),
    roc_auc: asNumber(raw.roc_auc),
    pr_auc: asNumber(raw.pr_auc),
    threshold_precision: asNumber(raw.threshold_precision),
    threshold_recall: asNumber(raw.threshold_recall),
    threshold_f1: asNumber(raw.threshold_f1),
    threshold_predicted_positive_rate: asNumber(raw.threshold_predicted_positive_rate),
  }
}

function hasSupervisedSignals(metadata?: ModelMetadata): boolean {
  if (!metadata) {
    return false
  }

  const metrics = asRecord(metadata.supervised_metrics)
  const validation = getValidationSummary(metadata)

  return (
    metadata.label_mode === 'hybrid' ||
    metadata.label_mode === 'supervised' ||
    asNumber(metrics.precision) !== undefined ||
    asNumber(metrics.recall) !== undefined ||
    asNumber(metrics.f1) !== undefined ||
    validation.precision !== undefined ||
    validation.recall !== undefined ||
    validation.f1 !== undefined
  )
}

function resolveLabelsDetected(metadata?: ModelMetadata): boolean {
  if (!metadata) {
    return false
  }
  if (typeof metadata.has_labels === 'boolean') {
    return metadata.has_labels
  }
  if (typeof metadata.label_profile?.has_labels === 'boolean') {
    return metadata.label_profile.has_labels
  }
  if (typeof metadata.label_profile?.detected === 'boolean') {
    return metadata.label_profile.detected
  }
  return hasSupervisedSignals(metadata)
}

function resolveBinarySupervision(metadata?: ModelMetadata): boolean {
  if (!metadata) {
    return false
  }
  if (typeof metadata.binary_supervision === 'boolean') {
    return metadata.binary_supervision
  }
  if (typeof metadata.label_profile?.binary_supported === 'boolean') {
    return metadata.label_profile.binary_supported
  }
  if (typeof metadata.label_profile?.is_binary === 'boolean') {
    return metadata.label_profile.is_binary
  }
  return hasSupervisedSignals(metadata)
}

function resolveMetricBasis(metadata?: ModelMetadata, validationSummary?: ValidationSummary): string {
  if (typeof metadata?.metric_basis === 'string' && metadata.metric_basis.trim().length > 0) {
    return metadata.metric_basis
  }
  if (validationSummary?.metric_basis) {
    return validationSummary.metric_basis
  }
  const supervisedMetrics = asRecord(metadata?.supervised_metrics)
  const metricBasis = supervisedMetrics.metric_basis
  if (typeof metricBasis === 'string' && metricBasis.trim().length > 0) {
    return metricBasis
  }
  return 'normal_baseline_only'
}

function resolveDetectedDimensions(metadata?: ModelMetadata): AvailableDimension[] {
  if (Array.isArray(metadata?.available_dimensions) && metadata.available_dimensions.length > 0) {
    return metadata.available_dimensions
  }

  const fallback = metadata?.detected_dimensions ?? []
  return fallback.map((item) => ({
    key: item.key ?? item.label ?? item.name,
    label: item.label ?? item.name ?? item.key,
    coverage: item.coverage,
    available: typeof item.coverage === 'number' ? item.coverage > 0 : false,
  }))
}

function getConfiguredDisplayColumns(metadata?: ModelMetadata): ColumnDef[] {
  const configured = metadata?.display_columns ?? []
  const columns: ColumnDef[] = []

  configured.forEach((item: DisplayColumn) => {
    const key = getDisplayColumnKey(item)
    const label = getDisplayColumnLabel(item)
    if (key !== 'unknown') {
      columns.push({ key, label })
    }
  })

  return columns
}

function hasAnyValueForKey(rows: object[], key: string): boolean {
  return rows.some((row) => isMeaningfulValue(readValue(row, key)))
}

function uniqueColumns(columns: ColumnDef[]): ColumnDef[] {
  const seen = new Set<string>()
  const result: ColumnDef[] = []

  columns.forEach((column) => {
    if (!seen.has(column.key)) {
      seen.add(column.key)
      result.push(column)
    }
  })

  return result
}

function buildPreviewColumns(rows: ScoredPreviewRow[], metadata?: ModelMetadata): ColumnDef[] {
  const configured = getConfiguredDisplayColumns(metadata).filter((column) => hasAnyValueForKey(rows, column.key))
  const preferred: ColumnDef[] = [
    { key: 'timestamp', label: 'Timestamp' },
    { key: 'event_type', label: 'Event' },
    { key: 'case_id', label: 'Case ID' },
    { key: 'entity_id', label: 'Entity ID' },
    { key: 'entity_type', label: 'Entity type' },
    { key: 'product_id', label: 'Product ID' },
    { key: 'sku', label: 'SKU' },
    { key: 'parcel_id', label: 'Parcel ID' },
    { key: 'order_id', label: 'Order ID' },
    { key: 'operator_id', label: 'Actor' },
    { key: 'risk_score', label: 'Risk' },
    { key: 'risk_band', label: 'Band' },
    { key: 'reason_summary', label: 'Reason' },
    { key: 'assigned_label', label: 'Label' },
  ].filter((column) => hasAnyValueForKey(rows, column.key))

  const fallback: ColumnDef[] = []
  rows.forEach((row) => {
    Object.keys(row).forEach((key) => {
      if (hasAnyValueForKey(rows, key)) {
        fallback.push({ key, label: prettyKey(key) })
      }
    })
  })

  const result = configured.length > 0 ? configured : preferred.length > 0 ? preferred : fallback
  return uniqueColumns(result).slice(0, 14)
}

function buildCaseColumns(rows: CaseSummary[]): ColumnDef[] {
  const preferred: ColumnDef[] = [
    { key: 'case_id', label: 'Case ID' },
    { key: 'entity_id', label: 'Entity ID' },
    { key: 'entity_type', label: 'Entity type' },
    { key: 'parcel_id', label: 'Parcel ID' },
    { key: 'order_id', label: 'Order ID' },
    { key: 'priority', label: 'Priority' },
    { key: 'anomaly_type', label: 'Type' },
    { key: 'max_risk_score', label: 'Max risk' },
    { key: 'anomaly_event_count', label: 'Anomaly events' },
    { key: 'confidence_level', label: 'Confidence' },
    { key: 'top_reason', label: 'Top reason' },
    { key: 'recommended_action', label: 'Recommended action' },
    { key: 'assigned_label', label: 'Label' },
  ]

  return preferred.filter((column) => hasAnyValueForKey(rows, column.key))
}

function buildTrainingReviewColumns(rows: TrainingReviewItem[]): ColumnDef[] {
  const base: ColumnDef[] = [
    { key: 'case_id', label: 'Case ID' },
    { key: 'entity_id', label: 'Entity ID' },
    { key: 'timestamp', label: 'Timestamp' },
    { key: 'event_type', label: 'Event' },
    { key: 'peer_group', label: 'Peer group' },
    { key: 'peer_count', label: 'Peer count' },
    { key: 'risk_score', label: 'Risk' },
    { key: 'peer_mean_risk', label: 'Peer mean' },
    { key: 'peer_z_score', label: 'Peer z-score' },
    { key: 'reason_summary', label: 'Reason' },
    { key: 'assigned_label', label: 'Label' },
  ]

  const filtered = base.filter((column) => {
    if (column.key === 'peer_z_score') {
      return rows.some((row) => asNumber(row.peer_z_score) !== undefined)
    }
    return hasAnyValueForKey(rows, column.key)
  })

  return filtered
}

function syncTableHeaders(body: HTMLElement, headers: string[]): void {
  const table = body.closest('table')
  if (!table) {
    return
  }
  const headRow = table.querySelector('thead tr')
  if (!headRow) {
    return
  }
  headRow.innerHTML = headers.map((header) => `<th>${escapeHtml(header)}</th>`).join('')
}

function renderButtonRow(buttons: Array<{ label: string; attrs: Record<string, string> }>): string {
  return `
    <div style="display:flex;gap:8px;flex-wrap:wrap;">
      ${buttons
        .map((button) => {
          const attrs = Object.entries(button.attrs)
            .map(([key, value]) => `${key}="${escapeHtml(value)}"`)
            .join(' ')
          return `<button type="button" class="secondary-button" ${attrs}>${escapeHtml(button.label)}</button>`
        })
        .join('')}
    </div>
  `
}

function buildTrainingDiagnostics(metadata?: ModelMetadata): TrainingDiagnosticBundle {
  console.log('[Deviation Detector UI] Building training diagnostics')

  if (!metadata || !metadata.model_ready) {
    return {
      statusLabel: 'No trained model available',
      statusSeverity: 'warning',
      items: [
        {
          severity: 'warning',
          title: 'Model not trained',
          detail: 'Upload a training CSV and train the model to generate diagnostics.',
        },
      ],
      recommendations: ['Train the model with representative operational history before presenting results externally.'],
    }
  }

  const metrics = asRecord(metadata.supervised_metrics)
  const quality = asRecord(metadata.data_quality)
  const labels = asRecord(metadata.label_counts)
  const validationSummary = getValidationSummary(metadata)
  const metricBasis = resolveMetricBasis(metadata, validationSummary)

  const rowsTrained = asNumber(metadata.rows_trained)
  const precision = validationSummary.precision ?? asNumber(metrics.precision)
  const recall = validationSummary.recall ?? asNumber(metrics.recall)
  const f1 = validationSummary.f1 ?? asNumber(metrics.f1)
  const rocAuc = validationSummary.roc_auc ?? asNumber(metrics.roc_auc)
  const prAuc = validationSummary.pr_auc ?? asNumber(metrics.pr_auc)
  const predictedPositiveRate = validationSummary.predicted_positive_rate ?? asNumber(metrics.predicted_positive_rate)
  const duplicateRows = asNumber(quality.duplicate_rows) ?? 0
  const invalidTimestamps = asNumber(quality.invalid_timestamps) ?? 0
  const uniqueEventTypes = asNumber(quality.unique_event_types)
  const labeledCases = asNumber(labels.labeled_cases)
  const positiveCases = asNumber(labels.positive_cases)
  const negativeCases = asNumber(labels.negative_cases)
  const dimensions = resolveDetectedDimensions(metadata).filter((item) => isAvailableDimensionEnabled(item))

  const items: DiagnosticItem[] = []
  const recommendations: string[] = []

  if (rowsTrained !== undefined && rowsTrained >= 2000) {
    items.push({
      severity: 'good',
      title: 'Training volume is acceptable',
      detail: `${formatValue(rowsTrained)} rows were used for training.`,
    })
  } else {
    items.push({
      severity: 'warning',
      title: 'Training volume is limited',
      detail: `${formatValue(rowsTrained)} rows were used for training.`,
    })
    recommendations.push('Increase training volume before production rollout.')
  }

  items.push({
    severity: invalidTimestamps > 0 ? 'warning' : 'good',
    title: invalidTimestamps > 0 ? 'Timestamp quality needs review' : 'Timestamp quality is clean',
    detail: invalidTimestamps > 0 ? `${formatValue(invalidTimestamps)} rows contained invalid timestamps.` : 'No invalid timestamps were detected.',
  })

  items.push({
    severity: duplicateRows > 0 ? 'warning' : 'good',
    title: duplicateRows > 0 ? 'Duplicate rows detected' : 'No duplicate rows detected',
    detail: duplicateRows > 0 ? `${formatValue(duplicateRows)} duplicate rows were found in the training set.` : 'The training set does not contain duplicate rows.',
  })

  if (uniqueEventTypes !== undefined) {
    items.push({
      severity: uniqueEventTypes >= 5 ? 'good' : 'warning',
      title: uniqueEventTypes >= 5 ? 'Event-type diversity is acceptable' : 'Event-type diversity is low',
      detail: `${formatValue(uniqueEventTypes)} distinct event types were detected.`,
    })
  }

  if (dimensions.length > 0) {
    items.push({
      severity: 'good',
      title: 'Detected input dimensions',
      detail: dimensions.map((item) => `${getAvailableDimensionName(item)} (${formatCoveragePercent(getAvailableDimensionCoverage(item))})`).join(', '),
    })
  }

  if (labeledCases !== undefined && labeledCases > 0) {
    items.push({
      severity: 'good',
      title: 'Label volume is usable',
      detail: `${formatValue(labeledCases)} labeled cases are available for supervised learning.`,
    })
  }

  if (
    labeledCases !== undefined &&
    labeledCases > 0 &&
    positiveCases !== undefined &&
    negativeCases !== undefined
  ) {
    const positiveRate = positiveCases / labeledCases
    items.push({
      severity: 'good',
      title: 'Label balance',
      detail: `Positive label share is ${(positiveRate * 100).toFixed(2)}% with ${formatValue(positiveCases)} positive and ${formatValue(negativeCases)} negative labels.`,
    })
  }

  if (precision !== undefined) {
    items.push({
      severity: precision >= 0.75 ? 'good' : 'warning',
      title: precision >= 0.75 ? 'Precision is strong' : 'Precision is limited',
      detail: `Validation precision is ${precision.toFixed(4)} on ${metricBasis}.`,
    })
  }

  if (recall !== undefined) {
    items.push({
      severity: recall >= 0.70 ? 'good' : 'warning',
      title: recall >= 0.70 ? 'Recall is strong' : 'Recall is limited',
      detail: `Validation recall is ${recall.toFixed(4)} on ${metricBasis}.`,
    })
  }

  if (f1 !== undefined) {
    items.push({
      severity: f1 >= 0.75 ? 'good' : 'warning',
      title: f1 >= 0.75 ? 'Overall detection quality is strong' : 'Overall detection quality needs review',
      detail: `Validation F1 is ${f1.toFixed(4)} on ${metricBasis}.`,
    })
  }

  if (rocAuc !== undefined) {
    items.push({
      severity: rocAuc >= 0.85 ? 'good' : 'warning',
      title: rocAuc >= 0.85 ? 'Risk ranking quality is strong' : 'Risk ranking quality needs review',
      detail: `Validation ROC AUC is ${rocAuc.toFixed(4)} on ${metricBasis}.`,
    })
  }

  if (prAuc !== undefined) {
    items.push({
      severity: prAuc >= 0.75 ? 'good' : 'warning',
      title: 'Precision-recall quality',
      detail: `Validation PR AUC is ${prAuc.toFixed(4)} on ${metricBasis}.`,
    })
  }

  if (predictedPositiveRate !== undefined) {
    items.push({
      severity: predictedPositiveRate <= 0.25 ? 'good' : 'warning',
      title: predictedPositiveRate <= 0.25 ? 'Predicted positive rate is manageable' : 'Predicted positive rate is high',
      detail: `The model flags ${(predictedPositiveRate * 100).toFixed(2)}% of validation cases on ${metricBasis}.`,
    })
  }

  const criticalCount = items.filter((item) => item.severity === 'critical').length
  const warningCount = items.filter((item) => item.severity === 'warning').length

  const statusSeverity: DiagnosticSeverity = criticalCount > 0 ? 'critical' : warningCount > 0 ? 'warning' : 'good'
  const statusLabel =
    statusSeverity === 'critical'
      ? 'Training has critical issues'
      : statusSeverity === 'warning'
        ? 'Training has review points'
        : 'Training quality looks strong'

  if (recommendations.length === 0) {
    recommendations.push('No major training issues were detected from the available metadata.')
  }

  return {
    statusLabel,
    statusSeverity,
    items,
    recommendations,
  }
}

function renderDiagnosticsHtml(metadata?: ModelMetadata): string {
  const diagnostics = buildTrainingDiagnostics(metadata)
  const statusColor =
    diagnostics.statusSeverity === 'critical'
      ? '#7a1111'
      : diagnostics.statusSeverity === 'warning'
        ? '#6f5600'
        : '#1f1f1f'

  return `
    <section style="display:flex;flex-direction:column;gap:12px;margin-bottom:18px;">
      <div class="meta-row">
        <span>Training diagnostics</span>
        <strong style="color:${statusColor};">${escapeHtml(diagnostics.statusLabel)}</strong>
      </div>
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;">
        ${diagnostics.items
          .map(
            (item) => `
              <article style="${severityStyle(item.severity)}display:flex;flex-direction:column;gap:6px;">
                <strong>${escapeHtml(item.title)}</strong>
                <span>${escapeHtml(item.detail)}</span>
              </article>
            `,
          )
          .join('')}
      </div>
      <article class="result-card">
        <strong style="display:block;margin-bottom:10px;">Recommended next actions</strong>
        <ul style="margin:0;padding-left:18px;display:flex;flex-direction:column;gap:8px;">
          ${diagnostics.recommendations.map((item) => `<li>${escapeHtml(item)}</li>`).join('')}
        </ul>
      </article>
    </section>
  `
}

function renderFeaturePills(metadata?: ModelMetadata): string {
  const metrics = asRecord(metadata?.supervised_metrics)
  const metricKeys = ['precision', 'recall', 'f1', 'predicted_positive_rate', 'metric_basis', 'roc_auc', 'pr_auc']
  const metricEntries = metricKeys
    .filter((key) => metrics[key] !== undefined)
    .map((key) => {
      const value = metrics[key]
      const numeric = asNumber(value)
      return `
        <div class="feature-pill">
          <span>${escapeHtml(prettyKey(key))}</span>
          <strong>${numeric !== undefined ? formatNumber(numeric, 4) : escapeHtml(formatValue(value))}</strong>
        </div>
      `
    })
    .join('')

  const importance = metadata?.feature_importance ?? []
  const importanceEntries = importance
    .slice(0, 5)
    .map(
      (item) => `
        <div class="feature-pill">
          <span>${escapeHtml(item.feature)}</span>
          <strong>${formatNumber(item.importance, 4)}</strong>
        </div>
      `,
    )
    .join('')

  return `${metricEntries}${importanceEntries}`
}

export function setMessage(element: HTMLElement, message: string, isError = false): void {
  console.log('[Deviation Detector UI] setMessage', { message, isError })
  element.textContent = message
  element.style.color = isError ? '#8b0000' : '#5a5a5a'
}

export function renderSummaryCards(element: HTMLElement, summary: Array<{ label: string; value: string }>): void {
  console.log('[Deviation Detector UI] Rendering summary cards', { count: summary.length })
  element.innerHTML = summary
    .map(
      (item) => `
        <article class="summary-card">
          <span class="label">${escapeHtml(item.label)}</span>
          <strong class="value">${escapeHtml(item.value)}</strong>
        </article>
      `,
    )
    .join('')
}

export function renderSchemaTable(element: HTMLElement, fields: SchemaField[]): void {
  console.log('[Deviation Detector UI] Rendering schema table', { count: fields.length })
  syncTableHeaders(element, ['Field', 'Required', 'Type', 'Description'])

  element.innerHTML = fields
    .map(
      (field) => `
        <tr>
          <td>${escapeHtml(field.name)}</td>
          <td>${field.required ? 'Yes' : 'No'}</td>
          <td>${escapeHtml(field.type)}</td>
          <td>${escapeHtml(field.description)}</td>
        </tr>
      `,
    )
    .join('')
}

export function renderRunList(element: HTMLElement, runs: RunSummary[], activeRunId: string | null): void {
  console.log('[Deviation Detector UI] Rendering run list', { count: runs.length, activeRunId })

  if (runs.length === 0) {
    element.innerHTML = '<article class="result-card">No detector runs available yet.</article>'
    return
  }

  element.innerHTML = runs
    .map((run) => {
      const isActive = run.run_id === activeRunId
      return `
        <article class="result-card" style="${isActive ? 'border-width:2px;' : ''}">
          <div style="display:flex;justify-content:space-between;gap:16px;align-items:flex-start;flex-wrap:wrap;">
            <div style="display:flex;flex-direction:column;gap:6px;">
              <strong>${escapeHtml(run.name)}</strong>
              <span>Run ID: ${escapeHtml(run.run_id)}</span>
              <span>Updated: ${escapeHtml(run.updated_at)}</span>
              <span>Feedback: ${escapeHtml(String(run.feedback_count))}</span>
            </div>
            <div style="display:flex;gap:8px;flex-wrap:wrap;">
              <button type="button" class="secondary-button" data-action="select" data-run-id="${escapeHtml(run.run_id)}">${isActive ? 'Opened' : 'Open'}</button>
              <button type="button" class="secondary-button" data-action="delete" data-run-id="${escapeHtml(run.run_id)}">Delete</button>
            </div>
          </div>
        </article>
      `
    })
    .join('')
}

export function renderPreviewTable(element: HTMLElement, rows: ScoredPreviewRow[], metadata?: ModelMetadata): void {
  console.log('[Deviation Detector UI] Rendering preview table', { count: rows.length })

  const columns = buildPreviewColumns(rows, metadata)
  syncTableHeaders(element, columns.map((column) => column.label))

  if (rows.length === 0) {
    element.innerHTML = `<tr><td colspan="${Math.max(columns.length, 1)}">No rows to display yet.</td></tr>`
    return
  }

  element.innerHTML = rows
    .map((row) => {
      const cells = columns
        .map((column) => `<td>${escapeHtml(formatCellValue(column.key, readValue(row, column.key)))}</td>`)
        .join('')
      return `<tr>${cells}</tr>`
    })
    .join('')
}

export function renderCaseTable(element: HTMLElement, rows: CaseSummary[]): void {
  console.log('[Deviation Detector UI] Rendering case table', { count: rows.length })

  const dynamicColumns = buildCaseColumns(rows)
  const columns = [...dynamicColumns, { key: '__actions__', label: 'Feedback' }]
  syncTableHeaders(element, columns.map((column) => column.label))

  if (rows.length === 0) {
    element.innerHTML = `<tr><td colspan="${columns.length}">No suspicious cases available.</td></tr>`
    return
  }

  element.innerHTML = rows
    .map((row, index) => {
      const cells = columns
        .map((column) => {
          if (column.key === '__actions__') {
            return `<td>${renderButtonRow([
              { label: 'Mark normal', attrs: { 'data-case-label': 'normal', 'data-case-index': String(index) } },
              { label: 'Mark fraud', attrs: { 'data-case-label': 'fraud', 'data-case-index': String(index) } },
              { label: 'Needs review', attrs: { 'data-case-label': 'needs_review', 'data-case-index': String(index) } },
            ])}</td>`
          }

          if (column.key === 'priority') {
            const priorityValue = String(row.priority ?? 'medium').trim().toLowerCase() || 'medium'
            return `<td><span class="priority-badge priority-${escapeHtml(priorityValue)}">${escapeHtml(formatCellValue(column.key, readValue(row, column.key)))}</span></td>`
          }

          if (column.key === 'confidence_level') {
            const confidenceValue = String(row.confidence_level ?? 'low').trim().toLowerCase() || 'low'
            const cssValue = confidenceValue.replace(/\s+/g, '_')
            return `<td><span class="confidence-badge confidence-${escapeHtml(cssValue)}">${escapeHtml(formatCellValue(column.key, readValue(row, column.key)))}</span></td>`
          }

          return `<td>${escapeHtml(formatCellValue(column.key, readValue(row, column.key)))}</td>`
        })
        .join('')

      return `<tr>${cells}</tr>`
    })
    .join('')
}

export function renderRouteTable(element: HTMLElement, rows: RouteSummary[]): void {
  console.log('[Deviation Detector UI] Rendering route table', { count: rows.length })

  const headers = ['Route', 'Carrier', 'Location', 'Rows', 'Max risk', 'Anomaly rows']
  syncTableHeaders(element, headers)

  if (rows.length === 0) {
    element.innerHTML = `<tr><td colspan="${headers.length}">No suspicious routes available.</td></tr>`
    return
  }

  if (rows.length === 1 && typeof rows[0].message === 'string' && rows[0].message.trim().length > 0) {
    element.innerHTML = `<tr><td colspan="${headers.length}">${escapeHtml(rows[0].message)}</td></tr>`
    return
  }

  element.innerHTML = rows
    .map(
      (row) => `
        <tr>
          <td>${escapeHtml(formatCellValue('route_code', row.route_code))}</td>
          <td>${escapeHtml(formatCellValue('carrier', row.carrier))}</td>
          <td>${escapeHtml(formatCellValue('location', row.location))}</td>
          <td>${escapeHtml(formatCellValue('rows', row.rows))}</td>
          <td>${escapeHtml(formatCellValue('max_risk_score', row.max_risk_score))}</td>
          <td>${escapeHtml(formatCellValue('anomaly_rows', row.anomaly_rows))}</td>
        </tr>
      `,
    )
    .join('')
}

export function renderTrainingReviewTable(element: HTMLElement, rows: TrainingReviewItem[]): void {
  console.log('[Deviation Detector UI] Rendering training review table', { count: rows.length })

  const dynamicColumns = buildTrainingReviewColumns(rows)
  const columns = [...dynamicColumns, { key: '__actions__', label: 'Feedback' }]
  syncTableHeaders(element, columns.map((column) => column.label))

  if (rows.length === 0) {
    element.innerHTML = `<tr><td colspan="${columns.length}">No training review items available.</td></tr>`
    return
  }

  element.innerHTML = rows
    .map((row, index) => {
      const cells = columns
        .map((column) => {
          if (column.key === '__actions__') {
            return `<td>${renderButtonRow([
              { label: 'Mark normal', attrs: { 'data-training-label': 'normal', 'data-training-index': String(index) } },
              { label: 'Mark fraud', attrs: { 'data-training-label': 'fraud', 'data-training-index': String(index) } },
              { label: 'Needs review', attrs: { 'data-training-label': 'needs_review', 'data-training-index': String(index) } },
            ])}</td>`
          }

          if (column.key === 'peer_group') {
            const rawValue = row.peer_group
            if (!isMeaningfulValue(rawValue)) {
              return '<td>—</td>'
            }

            const parts = String(rawValue)
              .split('|')
              .map((part) => part.trim())
              .filter((part) => {
                const normalized = part.toLowerCase()
                return normalized.length > 0 && normalized !== 'unknown' && normalized !== 'none'
              })

            const cleaned = parts.join(' | ')
            return `<td>${escapeHtml(cleaned.length > 0 ? cleaned : '—')}</td>`
          }

          return `<td>${escapeHtml(formatCellValue(column.key, readValue(row, column.key)))}</td>`
        })
        .join('')

      return `<tr>${cells}</tr>`
    })
    .join('')
}

export function renderFeedbackTable(element: HTMLElement, rows: FeedbackItem[]): void {
  console.log('[Deviation Detector UI] Rendering feedback table', { count: rows.length })

  const headers = ['Created at', 'Case ID', 'Entity ID', 'Timestamp', 'Event', 'Label', 'Note']
  syncTableHeaders(element, headers)

  if (rows.length === 0) {
    element.innerHTML = `<tr><td colspan="${headers.length}">No feedback labels recorded yet.</td></tr>`
    return
  }

  element.innerHTML = rows
    .map(
      (row) => `
        <tr>
          <td>${escapeHtml(formatCellValue('created_at', row.created_at))}</td>
          <td>${escapeHtml(formatCellValue('case_id', row.case_id))}</td>
          <td>${escapeHtml(formatCellValue('entity_id', row.entity_id))}</td>
          <td>${escapeHtml(formatCellValue('timestamp', row.timestamp))}</td>
          <td>${escapeHtml(formatCellValue('event_type', row.event_type))}</td>
          <td>${escapeHtml(formatCellValue('label', row.label))}</td>
          <td>${escapeHtml(formatCellValue('note', row.note))}</td>
        </tr>
      `,
    )
    .join('')
}

export function renderModelMeta(element: HTMLElement, metadata?: ModelMetadata): void {
  console.log('[Deviation Detector UI] Rendering model metadata')

  if (!metadata || !metadata.model_ready) {
    element.innerHTML = '<div class="meta-row"><span>Status</span><strong>No trained model available</strong></div>'
    return
  }

  const validationSummary = getValidationSummary(metadata)
  const metricBasis = resolveMetricBasis(metadata, validationSummary)
  const labelsDetected = resolveLabelsDetected(metadata)
  const binarySupervision = resolveBinarySupervision(metadata)
  const dimensions = resolveDetectedDimensions(metadata)
    .filter((item) => isAvailableDimensionEnabled(item))
    .map((item) => getAvailableDimensionName(item))

  const rows: Array<{ label: string; value: string }> = [
    { label: 'Trained at', value: formatValue(metadata.trained_at) },
    { label: 'Rows trained', value: formatValue(metadata.rows_trained) },
    { label: 'Label mode', value: formatValue(metadata.label_mode) },
    { label: 'Metric basis', value: metricBasis },
    { label: 'Anomaly threshold', value: formatValue(metadata.anomaly_threshold) },
    { label: 'Expected anomaly rate', value: formatValue(metadata.contamination) },
    { label: 'Detected labels', value: labelsDetected ? 'Yes' : 'No' },
    { label: 'Binary supervision', value: binarySupervision ? 'Yes' : 'No' },
    { label: 'Detected dimensions', value: dimensions.length > 0 ? dimensions.join(', ') : '—' },
  ]

  element.innerHTML = rows
    .map(
      (row) => `
        <div class="meta-row">
          <span>${escapeHtml(row.label)}</span>
          <strong>${escapeHtml(row.value)}</strong>
        </div>
      `,
    )
    .join('')
}

export function renderFeatureImportance(element: HTMLElement, metadata?: ModelMetadata): void {
  console.log('[Deviation Detector UI] Rendering feature importance and diagnostics')

  const labelsDetected = resolveLabelsDetected(metadata)
  const binarySupervision = resolveBinarySupervision(metadata)
  const dimensions = resolveDetectedDimensions(metadata).filter((item) => isAvailableDimensionEnabled(item))
  const featurePillsHtml = renderFeaturePills(metadata)

  element.innerHTML = `
    ${renderDiagnosticsHtml(metadata)}
    <section style="display:flex;flex-direction:column;gap:12px;">
      <div class="meta-row">
        <span>Model signals</span>
        <strong>${metadata?.model_ready ? 'Available' : 'Unavailable'}</strong>
      </div>
      <div style="display:flex;flex-wrap:wrap;gap:10px;">
        <div class="feature-pill"><span>Labels detected</span><strong>${labelsDetected ? 'Yes' : 'No'}</strong></div>
        <div class="feature-pill"><span>Binary supervision</span><strong>${binarySupervision ? 'Yes' : 'No'}</strong></div>
        ${featurePillsHtml}
      </div>
      ${
        dimensions.length > 0
          ? `
            <article class="result-card">
              <strong style="display:block;margin-bottom:10px;">Detected input dimensions</strong>
              <div style="display:flex;flex-wrap:wrap;gap:10px;">
                ${dimensions
                  .map(
                    (item) => `
                      <div class="feature-pill">
                        <span>${escapeHtml(getAvailableDimensionName(item))}</span>
                        <strong>${formatCoveragePercent(getAvailableDimensionCoverage(item))}</strong>
                      </div>
                    `,
                  )
                  .join('')}
              </div>
            </article>
          `
          : ''
      }
    </section>
  `
}

export function renderRecordResult(element: HTMLElement, record?: Record<string, unknown>): void {
  console.log('[Deviation Detector UI] Rendering record result', { hasRecord: Boolean(record) })

  if (!record) {
    element.innerHTML = ''
    return
  }

  const entries = Object.entries(record)
    .filter(([, value]) => isMeaningfulValue(value))
    .map(
      ([key, value]) => `
        <div class="meta-row">
          <span>${escapeHtml(prettyKey(key))}</span>
          <strong>${escapeHtml(formatCellValue(key, value))}</strong>
        </div>
      `,
    )
    .join('')

  element.innerHTML = `<article class="result-card">${entries}</article>`
}