import {
  addLabel,
  createRun,
  deleteRun,
  getHealth,
  getLabels,
  getRun,
  getRunStatus,
  getSchema,
  getTrainingReview,
  listRuns,
  scoreCsv,
  scoreRecord,
  trainModel,
} from './api.js'
import {
  renderCaseTable,
  renderFeatureImportance,
  renderFeedbackTable,
  renderModelMeta,
  renderPreviewTable,
  renderRecordResult,
  renderRouteTable,
  renderRunList,
  renderSchemaTable,
  renderSummaryCards,
  renderTrainingReviewTable,
  setMessage,
} from './render.js'
import type {
  CaseSummary,
  FeedbackItem,
  ModelMetadata,
  RouteSummary,
  RunSummary,
  ScoredPreviewRow,
  TrainingReviewItem,
} from './types.js'

const appStatus = document.querySelector<HTMLElement>('#appStatus')!
const activeRunBadge = document.querySelector<HTMLElement>('#activeRunBadge')!
const createRunForm = document.querySelector<HTMLFormElement>('#createRunForm')!
const runNameInput = document.querySelector<HTMLInputElement>('#runName')!
const createRunButton = document.querySelector<HTMLButtonElement>('#createRunButton')!
const runMessage = document.querySelector<HTMLElement>('#runMessage')!
const runList = document.querySelector<HTMLElement>('#runList')!
const trainPanel = document.querySelector<HTMLElement>('#trainPanel')!
const trainingReviewPanel = document.querySelector<HTMLElement>('#trainingReviewPanel')!
const feedbackPanel = document.querySelector<HTMLElement>('#feedbackPanel')!
const scorePanel = document.querySelector<HTMLElement>('#scorePanel')!
const realtimePanel = document.querySelector<HTMLElement>('#realtimePanel')!
const trainForm = document.querySelector<HTMLFormElement>('#trainForm')!
const trainFile = document.querySelector<HTMLInputElement>('#trainFile')!
const contaminationInput = document.querySelector<HTMLInputElement>('#contamination')!
const trainButton = document.querySelector<HTMLButtonElement>('#trainButton')!
const trainMessage = document.querySelector<HTMLElement>('#trainMessage')!
const trainCards = document.querySelector<HTMLElement>('#trainCards')!
const trainingReviewBody = document.querySelector<HTMLElement>('#trainingReviewBody')!
const trainingReviewMessage = document.querySelector<HTMLElement>('#trainingReviewMessage')!
const scoreForm = document.querySelector<HTMLFormElement>('#scoreForm')!
const scoreFile = document.querySelector<HTMLInputElement>('#scoreFile')!
const scoreButton = document.querySelector<HTMLButtonElement>('#scoreButton')!
const scoreMessage = document.querySelector<HTMLElement>('#scoreMessage')!
const scoreCards = document.querySelector<HTMLElement>('#scoreCards')!
const previewBody = document.querySelector<HTMLElement>('#previewBody')!
const caseBody = document.querySelector<HTMLElement>('#caseBody')!
const routeBody = document.querySelector<HTMLElement>('#routeBody')!
const schemaBody = document.querySelector<HTMLElement>('#schemaBody')!
const modelMetaList = document.querySelector<HTMLElement>('#modelMetaList')!
const modelMetrics = document.querySelector<HTMLElement>('#modelMetrics')!
const downloadLatest = document.querySelector<HTMLAnchorElement>('#downloadLatest')!
const recordForm = document.querySelector<HTMLFormElement>('#recordForm')!
const recordInput = document.querySelector<HTMLTextAreaElement>('#recordInput')!
const recordMessage = document.querySelector<HTMLElement>('#recordMessage')!
const recordResult = document.querySelector<HTMLElement>('#recordResult')!
const feedbackBody = document.querySelector<HTMLElement>('#feedbackBody')!
const feedbackMessage = document.querySelector<HTMLElement>('#feedbackMessage')!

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
  customer_segment: 'enterprise',
}

let activeRunId: string | null = localStorage.getItem('flowguard.activeRunId')
let runs: RunSummary[] = []
let latestPreview: ScoredPreviewRow[] = []
let latestCases: CaseSummary[] = []
let latestRoutes: RouteSummary[] = []
let latestMetadata: ModelMetadata | undefined
let latestTrainingReview: TrainingReviewItem[] = []
let latestFeedback: FeedbackItem[] = []

function setLoading(button: HTMLButtonElement, loading: boolean, loadingLabel: string, defaultLabel: string): void {
  button.disabled = loading
  button.textContent = loading ? loadingLabel : defaultLabel
}

function persistActiveRun(): void {
  if (activeRunId) {
    localStorage.setItem('flowguard.activeRunId', activeRunId)
  } else {
    localStorage.removeItem('flowguard.activeRunId')
  }
}

function getActiveRun(): RunSummary | undefined {
  return runs.find((item) => item.run_id === activeRunId)
}

function setPanelVisibility(): void {
  const hasActiveRun = Boolean(activeRunId)
  const activeRun = getActiveRun()
  const modelReady = Boolean(activeRun?.model_ready)

  trainPanel.style.display = hasActiveRun ? 'block' : 'none'
  trainingReviewPanel.style.display = hasActiveRun && modelReady ? 'block' : 'none'
  feedbackPanel.style.display = hasActiveRun && modelReady ? 'block' : 'none'
  scorePanel.style.display = hasActiveRun && modelReady ? 'block' : 'none'
  realtimePanel.style.display = hasActiveRun && modelReady ? 'block' : 'none'

  activeRunBadge.textContent = activeRun
    ? `${activeRun.name} · ${activeRun.model_ready ? 'Trained' : 'Not trained'}`
    : 'No active run'
}

function updateModelStatus(metadata?: ModelMetadata): void {
  console.log('[Deviation Detector UI] updateModelStatus', { hasMetadata: Boolean(metadata) })
  latestMetadata = metadata
  renderModelMeta(modelMetaList, metadata)
  renderFeatureImportance(modelMetrics, metadata)
}

function applyPreview(rows: ScoredPreviewRow[]): void {
  console.log('[Deviation Detector UI] applyPreview', { count: rows.length })
  latestPreview = rows
  renderPreviewTable(previewBody, latestPreview, latestMetadata)
}

function applyCases(cases: CaseSummary[]): void {
  console.log('[Deviation Detector UI] applyCases', { count: cases.length })
  latestCases = cases
  renderCaseTable(caseBody, latestCases)
}

function applyRoutes(routes: RouteSummary[]): void {
  console.log('[Deviation Detector UI] applyRoutes', { count: routes.length })
  latestRoutes = routes
  renderRouteTable(routeBody, latestRoutes)
}

function applyTrainingReview(items: TrainingReviewItem[]): void {
  console.log('[Deviation Detector UI] applyTrainingReview', { count: items.length })
  latestTrainingReview = items
  renderTrainingReviewTable(trainingReviewBody, latestTrainingReview)
}

function applyFeedback(items: FeedbackItem[]): void {
  console.log('[Deviation Detector UI] applyFeedback', { count: items.length })
  latestFeedback = items
  renderFeedbackTable(feedbackBody, latestFeedback)
}

function enableDownload(url?: string): void {
  console.log('[Deviation Detector UI] enableDownload', { url })
  if (url) {
    downloadLatest.href = url
    downloadLatest.classList.remove('disabled')
    downloadLatest.setAttribute('aria-disabled', 'false')
  } else {
    downloadLatest.href = '#'
    downloadLatest.classList.add('disabled')
    downloadLatest.setAttribute('aria-disabled', 'true')
  }
}

function resetRunViews(): void {
  console.log('[Deviation Detector UI] resetRunViews')
  updateModelStatus(undefined)
  applyPreview([])
  applyCases([])
  applyRoutes([])
  applyTrainingReview([])
  applyFeedback([])
  enableDownload(undefined)
  renderSummaryCards(trainCards, [])
  renderSummaryCards(scoreCards, [])
}

async function refreshRuns(selectRunId?: string | null): Promise<void> {
  console.log('[Deviation Detector UI] refreshRuns started', { selectRunId })

  const response = await listRuns()
  runs = response.runs

  if (selectRunId) {
    activeRunId = selectRunId
  } else if (activeRunId && !runs.some((item) => item.run_id === activeRunId)) {
    activeRunId = runs[0]?.run_id ?? null
  } else if (!activeRunId && runs.length > 0) {
    activeRunId = runs[0].run_id
  }

  persistActiveRun()
  renderRunList(runList, runs, activeRunId)
  setPanelVisibility()
}

async function loadActiveRun(): Promise<void> {
  console.log('[Deviation Detector UI] loadActiveRun started', { activeRunId })

  if (!activeRunId) {
    resetRunViews()
    setPanelVisibility()
    return
  }

  const [runResponse, statusResponse, trainingReviewResponse, labelsResponse] = await Promise.all([
    getRun(activeRunId),
    getRunStatus(activeRunId),
    getTrainingReview(activeRunId).catch(() => ({ items: [] })),
    getLabels(activeRunId).catch(() => ({ items: [] })),
  ])

  const updatedRun = runResponse.run
  runs = runs.map((item) => (item.run_id === updatedRun.run_id ? updatedRun : item))
  renderRunList(runList, runs, activeRunId)

  updateModelStatus(statusResponse.metadata)
  applyTrainingReview(trainingReviewResponse.items ?? [])
  applyFeedback(labelsResponse.items ?? [])
  enableDownload(updatedRun.latest_output_file ? `/api/v1/runs/${encodeURIComponent(activeRunId)}/download/latest` : undefined)
  setPanelVisibility()
}

async function saveFeedbackLabel(payload: {
  case_id?: string
  entity_id?: string
  timestamp?: string
  event_type?: string
  label: string
  note?: string
}): Promise<void> {
  console.log('[Deviation Detector UI] saveFeedbackLabel', payload)

  if (!activeRunId) {
    setMessage(feedbackMessage, 'Please create or select a run first.', true)
    return
  }

  try {
    const response = await addLabel(activeRunId, payload)
    setMessage(feedbackMessage, response.message)
    await refreshRuns(activeRunId)
    const labelsResponse = await getLabels(activeRunId)
    applyFeedback(labelsResponse.items)
  } catch (error) {
    const message = error instanceof Error ? error.message : 'Feedback save failed'
    setMessage(feedbackMessage, message, true)
  }
}

async function boot(): Promise<void> {
  console.log('[Deviation Detector UI] Boot sequence started')

  recordInput.value = JSON.stringify(defaultRecordPayload, null, 2)
  applyPreview([])
  applyCases([])
  applyRoutes([])
  applyTrainingReview([])
  applyFeedback([])
  enableDownload(undefined)

  try {
    const [health, schemaResponse] = await Promise.all([getHealth(), getSchema()])
    appStatus.textContent = `${health.status.toUpperCase()} · v${health.version}`
    renderSchemaTable(schemaBody, schemaResponse.schema.reference)
    await refreshRuns(activeRunId)
    await loadActiveRun()
  } catch (error) {
    const message = error instanceof Error ? error.message : 'Application initialization failed'
    appStatus.textContent = 'Offline'
    setMessage(runMessage, message, true)
    setMessage(trainMessage, message, true)
    setMessage(scoreMessage, message, true)
    setMessage(recordMessage, message, true)
  }
}

createRunForm.addEventListener('submit', async (event) => {
  event.preventDefault()
  setLoading(createRunButton, true, 'Creating…', 'Create detector run')
  setMessage(runMessage, 'Creating a new detector run.')

  try {
    const response = await createRun(runNameInput.value.trim())
    runNameInput.value = ''
    await refreshRuns(response.run.run_id)
    await loadActiveRun()
    setMessage(runMessage, response.message)
  } catch (error) {
    const message = error instanceof Error ? error.message : 'Run creation failed'
    setMessage(runMessage, message, true)
  } finally {
    setLoading(createRunButton, false, 'Creating…', 'Create detector run')
  }
})

runList.addEventListener('click', async (event) => {
  const target = event.target as HTMLElement
  const action = target.getAttribute('data-action')
  const runId = target.getAttribute('data-run-id')

  if (!action || !runId) {
    return
  }

  if (action === 'select') {
    activeRunId = runId
    persistActiveRun()
    await refreshRuns(runId)
    await loadActiveRun()
    return
  }

  if (action === 'delete') {
    const run = runs.find((item) => item.run_id === runId)
    const confirmed = window.confirm(`Delete detector run "${run?.name ?? runId}"? This removes its model, files, and feedback.`)
    if (!confirmed) {
      return
    }

    try {
      await deleteRun(runId)
      if (activeRunId === runId) {
        activeRunId = null
      }
      await refreshRuns(null)
      await loadActiveRun()
      setMessage(runMessage, 'Run deleted successfully.')
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Run deletion failed'
      setMessage(runMessage, message, true)
    }
  }
})

trainForm.addEventListener('submit', async (event) => {
  event.preventDefault()

  if (!activeRunId) {
    setMessage(trainMessage, 'Please create or select a detector run first.', true)
    return
  }

  if (!trainFile.files?.[0]) {
    setMessage(trainMessage, 'Please choose a training CSV file.', true)
    return
  }

  const contamination = Number(contaminationInput.value || '0.05')
  setLoading(trainButton, true, 'Training…', 'Train detector')
  setMessage(trainMessage, 'Uploading training file and fitting the selected detector run.')

  try {
    const response = await trainModel(activeRunId, trainFile.files[0], contamination)
    setMessage(trainMessage, response.message)

    const metrics = response.metadata.supervised_metrics ?? {}
    const precision = typeof metrics.precision === 'number' ? metrics.precision.toFixed(4) : '—'
    const recall = typeof metrics.recall === 'number' ? metrics.recall.toFixed(4) : '—'
    const f1 = typeof metrics.f1 === 'number' ? metrics.f1.toFixed(4) : '—'
    const threshold = typeof response.metadata.anomaly_threshold === 'number' ? response.metadata.anomaly_threshold.toFixed(4) : '—'

    renderSummaryCards(trainCards, [
      { label: 'Rows trained', value: String(response.metadata.rows_trained ?? '—') },
      { label: 'Mode', value: String(response.metadata.label_mode ?? '—') },
      { label: 'Threshold', value: threshold },
      { label: 'Precision', value: precision },
      { label: 'Recall', value: recall },
      { label: 'F1', value: f1 },
    ])

    await refreshRuns(activeRunId)
    updateModelStatus(response.metadata)
    applyPreview(response.preview)
    applyCases(response.case_summaries ?? [])
    applyRoutes(response.route_summaries ?? [])
    applyTrainingReview(response.training_review?.items ?? [])
    setMessage(trainingReviewMessage, 'Training outlier review is ready.')
    enableDownload(undefined)
    setPanelVisibility()
  } catch (error) {
    const message = error instanceof Error ? error.message : 'Training failed'
    setMessage(trainMessage, message, true)
  } finally {
    setLoading(trainButton, false, 'Training…', 'Train detector')
  }
})

scoreForm.addEventListener('submit', async (event) => {
  event.preventDefault()

  if (!activeRunId) {
    setMessage(scoreMessage, 'Please create or select a detector run first.', true)
    return
  }

  if (!scoreFile.files?.[0]) {
    setMessage(scoreMessage, 'Please choose a scoring CSV file.', true)
    return
  }

  setLoading(scoreButton, true, 'Scoring…', 'Score dataset')
  setMessage(scoreMessage, 'Scoring the uploaded dataset with the selected detector run.')

  try {
    const response = await scoreCsv(activeRunId, scoreFile.files[0])
    setMessage(scoreMessage, response.message)

    renderSummaryCards(scoreCards, [
      { label: 'Rows scored', value: String(response.rows_scored) },
      { label: 'Anomalies', value: String(response.anomaly_count) },
      { label: 'Anomaly rate', value: response.anomaly_rate.toFixed(4) },
      { label: 'Average risk', value: response.average_risk_score.toFixed(4) },
    ])

    applyPreview(response.preview)
    applyCases(response.case_summaries ?? [])
    applyRoutes(response.route_summaries ?? [])
    enableDownload(response.download_url)
    await refreshRuns(activeRunId)
    await loadActiveRun()
  } catch (error) {
    const message = error instanceof Error ? error.message : 'Scoring failed'
    setMessage(scoreMessage, message, true)
  } finally {
    setLoading(scoreButton, false, 'Scoring…', 'Score dataset')
  }
})

recordForm.addEventListener('submit', async (event) => {
  event.preventDefault()

  if (!activeRunId) {
    setMessage(recordMessage, 'Please create or select a trained detector run first.', true)
    return
  }

  setMessage(recordMessage, 'Scoring the provided event in real time.')
  renderRecordResult(recordResult)

  try {
    const payload = JSON.parse(recordInput.value) as Record<string, unknown>
    const response = await scoreRecord(activeRunId, payload)
    setMessage(recordMessage, response.message)
    renderRecordResult(recordResult, response.record)
  } catch (error) {
    const message = error instanceof Error ? error.message : 'Record scoring failed'
    setMessage(recordMessage, message, true)
  }
})

trainingReviewBody.addEventListener('click', async (event) => {
  const target = event.target as HTMLElement
  const label = target.getAttribute('data-training-label')
  const indexValue = target.getAttribute('data-training-index')

  if (!label || indexValue === null) {
    return
  }

  const index = Number(indexValue)
  const item = latestTrainingReview[index]
  if (!item) {
    return
  }

  await saveFeedbackLabel({
    case_id: item.case_id,
    entity_id: item.entity_id,
    timestamp: item.timestamp,
    event_type: item.event_type,
    label,
    note: 'Training review feedback',
  })
})

caseBody.addEventListener('click', async (event) => {
  const target = event.target as HTMLElement
  const label = target.getAttribute('data-case-label')
  const indexValue = target.getAttribute('data-case-index')

  if (!label || indexValue === null) {
    return
  }

  const index = Number(indexValue)
  const item = latestCases[index]
  if (!item) {
    return
  }

  await saveFeedbackLabel({
    case_id: item.case_id,
    entity_id: item.entity_id,
    label,
    note: 'Case queue feedback',
  })
})

void boot()