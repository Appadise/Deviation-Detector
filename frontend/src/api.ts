import type {
  AddLabelResponse,
  CreateRunResponse,
  DeleteRunResponse,
  HealthResponse,
  LabelsResponse,
  ModelStatusResponse,
  RecordScoreResponse,
  RunResponse,
  RunsResponse,
  SchemaResponse,
  ScoreResponse,
  TrainResponse,
  TrainingReviewResponse,
} from './types.js'

async function parseJson<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const payload = await response.json().catch(() => ({ detail: 'Request failed' }))
    const message = typeof payload.detail === 'string' ? payload.detail : 'Request failed'
    throw new Error(message)
  }
  return response.json() as Promise<T>
}

export async function getHealth(): Promise<HealthResponse> {
  console.log('[Deviation Detector UI] Fetching health status')
  const response = await fetch('/api/v1/health')
  return parseJson<HealthResponse>(response)
}

export async function getSchema(): Promise<SchemaResponse> {
  console.log('[Deviation Detector UI] Fetching schema')
  const response = await fetch('/api/v1/schema')
  return parseJson<SchemaResponse>(response)
}

export async function listRuns(): Promise<RunsResponse> {
  console.log('[Deviation Detector UI] Listing runs')
  const response = await fetch('/api/v1/runs')
  return parseJson<RunsResponse>(response)
}

export async function createRun(name: string): Promise<CreateRunResponse> {
  console.log('[Deviation Detector UI] Creating run')
  const response = await fetch('/api/v1/runs', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ name }),
  })
  return parseJson<CreateRunResponse>(response)
}

export async function getRun(runId: string): Promise<RunResponse> {
  console.log('[Deviation Detector UI] Fetching run', { runId })
  const response = await fetch(`/api/v1/runs/${encodeURIComponent(runId)}`)
  return parseJson<RunResponse>(response)
}

export async function deleteRun(runId: string): Promise<DeleteRunResponse> {
  console.log('[Deviation Detector UI] Deleting run', { runId })
  const response = await fetch(`/api/v1/runs/${encodeURIComponent(runId)}`, {
    method: 'DELETE',
  })
  return parseJson<DeleteRunResponse>(response)
}

export async function getRunStatus(runId: string): Promise<ModelStatusResponse> {
  console.log('[Deviation Detector UI] Fetching run status', { runId })
  const response = await fetch(`/api/v1/runs/${encodeURIComponent(runId)}/status`)
  return parseJson<ModelStatusResponse>(response)
}

export async function getModelStatus(runId: string): Promise<ModelStatusResponse> {
  console.log('[Deviation Detector UI] Fetching model status alias', { runId })
  return getRunStatus(runId)
}

export async function getTrainingReview(runId: string): Promise<TrainingReviewResponse> {
  console.log('[Deviation Detector UI] Fetching training review', { runId })
  const response = await fetch(`/api/v1/runs/${encodeURIComponent(runId)}/training-review`)
  return parseJson<TrainingReviewResponse>(response)
}

export async function getLabels(runId: string): Promise<LabelsResponse> {
  console.log('[Deviation Detector UI] Fetching labels', { runId })
  const response = await fetch(`/api/v1/runs/${encodeURIComponent(runId)}/labels`)
  return parseJson<LabelsResponse>(response)
}

export async function addLabel(
  runId: string,
  payload: {
    case_id?: string
    entity_id?: string
    timestamp?: string
    event_type?: string
    label: string
    note?: string
  },
): Promise<AddLabelResponse> {
  console.log('[Deviation Detector UI] Adding label', { runId, label: payload.label })
  const response = await fetch(`/api/v1/runs/${encodeURIComponent(runId)}/labels`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(payload),
  })
  return parseJson<AddLabelResponse>(response)
}

export async function trainModel(runId: string, file: File, contamination: number): Promise<TrainResponse> {
  console.log('[Deviation Detector UI] Uploading training dataset', { runId })
  const body = new FormData()
  body.append('file', file)
  body.append('contamination', String(contamination))
  const response = await fetch(`/api/v1/runs/${encodeURIComponent(runId)}/train`, {
    method: 'POST',
    body,
  })
  return parseJson<TrainResponse>(response)
}

export async function scoreCsv(runId: string, file: File): Promise<ScoreResponse> {
  console.log('[Deviation Detector UI] Uploading scoring dataset', { runId })
  const body = new FormData()
  body.append('file', file)
  const response = await fetch(`/api/v1/runs/${encodeURIComponent(runId)}/score`, {
    method: 'POST',
    body,
  })
  return parseJson<ScoreResponse>(response)
}

export async function scoreRecord(runId: string, record: Record<string, unknown>): Promise<RecordScoreResponse> {
  console.log('[Deviation Detector UI] Sending single event for scoring', { runId })
  const response = await fetch(`/api/v1/runs/${encodeURIComponent(runId)}/score-record`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ record }),
  })
  return parseJson<RecordScoreResponse>(response)
}