export interface HealthResponse {
  status: string
  title: string
  version: string
  model_ready: boolean
}

export interface SchemaField {
  name: string
  required: boolean
  type: string
  description: string
}

export interface SchemaPayload {
  required_columns: string[]
  optional_columns: string[]
  reference: SchemaField[]
  aliases: Record<string, string[]>
}

export interface FeatureImportanceItem {
  feature: string
  importance: number
}

export interface ValidationSummary {
  metric_basis?: string
  train_cases?: number
  validation_cases?: number
  validation_positive_cases?: number
  validation_negative_cases?: number
  holdout_detected?: boolean
  predicted_positive_rate?: number
  precision?: number
  recall?: number
  f1?: number
  roc_auc?: number
  pr_auc?: number
  threshold_precision?: number
  threshold_recall?: number
  threshold_f1?: number
  threshold_predicted_positive_rate?: number
}

export interface DimensionCoverageItem {
  label?: string
  key?: string
  name?: string
  coverage?: number
}

export interface AvailableDimension {
  key?: string
  label?: string
  name?: string
  coverage?: number
  available?: boolean
  role?: string
  source_columns?: string[]
  examples?: string[]
}

export type DisplayColumn =
  | string
  | {
      key?: string
      label?: string
      name?: string
      visible?: boolean
      priority?: number
    }

export interface LabelSchemaItem {
  name?: string
  count?: number
  normalized?: string
}

export interface LabelProfile {
  source_column?: string
  detected?: boolean
  label_mode?: string
  is_binary?: boolean
  has_labels?: boolean
  binary_supported?: boolean
  positive_labels?: string[]
  negative_labels?: string[]
  positive_label_values?: string[]
  negative_label_values?: string[]
  observed_labels?: LabelSchemaItem[]
  mapped_labels?: Record<string, string>
  raw_unique_count?: number
}

export interface ModelMetadata {
  title?: string
  version?: string
  trained_at?: string
  model_ready?: boolean
  rows_trained?: number
  contamination?: number
  anomaly_threshold?: number
  label_mode?: string
  metric_basis?: string
  data_quality?: Record<string, unknown>
  label_counts?: Record<string, unknown>
  supervised_metrics?: Record<string, number | string | boolean>
  validation_summary?: ValidationSummary
  validation_details?: ValidationSummary
  feature_importance?: FeatureImportanceItem[]
  supported_numeric_features?: string[]
  supported_categorical_features?: string[]
  risk_components?: Record<string, unknown>
  detected_dimensions?: DimensionCoverageItem[]
  detected_labels?: LabelSchemaItem[]
  has_labels?: boolean
  binary_supervision?: boolean
  available_dimensions?: AvailableDimension[]
  display_columns?: DisplayColumn[]
  label_profile?: LabelProfile
}

export interface SchemaResponse {
  schema: SchemaPayload
  model_metadata: ModelMetadata
}

export interface ModelStatusResponse {
  model_ready: boolean
  message?: string
  metadata?: ModelMetadata
}

export interface RunSummary {
  run_id: string
  name: string
  created_at: string
  updated_at: string
  model_ready: boolean
  feedback_count: number
  latest_output_file?: string
  metadata?: ModelMetadata
}

export interface RunsResponse {
  runs: RunSummary[]
}

export interface RunResponse {
  run: RunSummary
}

export interface CreateRunResponse {
  message: string
  run: RunSummary
}

export interface DeleteRunResponse {
  message: string
  run_id: string
}

export interface ScoredPreviewRow {
  timestamp?: string
  case_id?: string
  entity_id?: string
  entity_type?: string
  product_id?: string
  sku?: string
  parcel_id?: string
  order_id?: string
  operator_id?: string
  event_type?: string
  location?: string
  carrier?: string
  route_code?: string
  risk_score?: number
  risk_band?: string
  is_anomaly?: number
  anomaly_type?: string
  confidence_level?: string
  recommended_action?: string
  reason_summary?: string
  assigned_label?: string
  [key: string]: unknown
}

export interface CaseSummary {
  case_id?: string
  entity_id?: string
  entity_type?: string
  parcel_id?: string
  order_id?: string
  priority?: string
  anomaly_type?: string
  max_risk_score?: number
  anomaly_event_count?: number
  route_code?: string
  carrier?: string
  confidence_level?: string
  top_reason?: string
  recommended_action?: string
  assigned_label?: string
  [key: string]: unknown
}

export interface RouteSummary {
  route_code?: string
  carrier?: string
  location?: string
  rows?: number
  max_risk_score?: number
  anomaly_rows?: number
  message?: string
}

export interface FeedbackItem {
  created_at?: string
  case_id?: string
  entity_id?: string
  timestamp?: string
  event_type?: string
  label?: string
  note?: string
}

export interface LabelsResponse {
  items: FeedbackItem[]
}

export interface AddLabelResponse {
  message: string
  item: FeedbackItem
}

export interface TrainingReviewItem {
  case_id?: string
  entity_id?: string
  timestamp?: string
  event_type?: string
  peer_group?: string
  peer_count?: number
  risk_score?: number
  peer_mean_risk?: number
  peer_z_score?: number
  reason_summary?: string
  assigned_label?: string
}

export interface TrainingReviewResponse {
  items: TrainingReviewItem[]
}

export interface TrainResponse {
  message: string
  metadata: ModelMetadata
  preview: ScoredPreviewRow[]
  case_summaries?: CaseSummary[]
  route_summaries?: RouteSummary[]
  training_review?: TrainingReviewResponse
}

export interface ScoreResponse {
  message: string
  rows_scored: number
  anomaly_count: number
  anomaly_rate: number
  average_risk_score: number
  quality: Record<string, unknown>
  preview: ScoredPreviewRow[]
  case_summaries?: CaseSummary[]
  route_summaries?: RouteSummary[]
  download_url?: string
  output_file?: string
}

export interface RecordScoreResponse {
  message: string
  record: Record<string, unknown>
}

export function getAvailableDimensionName(item: AvailableDimension): string {
  return item.label ?? item.name ?? item.key ?? 'Unknown'
}

export function getAvailableDimensionCoverage(item: AvailableDimension): number | undefined {
  return typeof item.coverage === 'number' && Number.isFinite(item.coverage) ? item.coverage : undefined
}

export function isAvailableDimensionEnabled(item: AvailableDimension): boolean {
  if (typeof item.available === 'boolean') {
    return item.available
  }
  const coverage = getAvailableDimensionCoverage(item)
  return typeof coverage === 'number' ? coverage > 0 : false
}

export function getDisplayColumnKey(item: DisplayColumn): string {
  if (typeof item === 'string') {
    return item
  }
  return item.key ?? item.name ?? item.label ?? 'unknown'
}

export function getDisplayColumnLabel(item: DisplayColumn): string {
  if (typeof item === 'string') {
    return item
  }
  return item.label ?? item.name ?? item.key ?? 'Unknown'
}

export function formatCoveragePercent(value: number | undefined): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    return '—'
  }
  return `${(value * 100).toFixed(1)}%`
}