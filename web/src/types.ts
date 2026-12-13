export type Stage = "describe" | "discover" | "validate" | "train" | "deploy" | "improve";
export type Box = [number, number, number, number];
export type ObjectState = "proposed" | "accepted" | "corrected" | "rejected" | "added";

export interface SpecObject {
  name: string;
  label_ru: string;
  description: string;
  /** Words the local open-vocabulary detector searches for. */
  prompts?: string[];
}

export interface SpecEvent {
  type: "zone_entry" | "none";
  subject: string;
  zone_name: string;
  interpretation: string;
  ignore: string[];
  anchor: "bottom_center" | "center";
  min_outside_frames: number;
  min_inside_frames: number;
  cooldown_s: number;
}

export type Task = "detection" | "classification" | "segmentation";

export interface Spec {
  title: string;
  /** detection: boxes around objects; classification: one class per frame (or per zone); segmentation: masks,
   * the model outlines every pixel and the package measures area. */
  task?: Task;
  objects: SpecObject[];
  event: SpecEvent | null;
  expected_output: string;
  question: { text: string; answer_by_action: "draw_zone" | "none" } | null;
  assumptions: string[];
}

export interface Rule {
  object_class: string;
  anchor: "bottom_center" | "center";
  min_outside_frames: number;
  min_inside_frames: number;
  min_motion: number;
  cooldown_s: number;
}

export type RuleType = "zone_entry" | "dwell" | "line_cross" | "count" | "missing" | "proximity";

/** One rule of the project's rule list (backend events.parse_rule fills the defaults). */
export interface RuleDef {
  id: string;
  type: RuleType;
  name: string;
  object_class: string;
  anchor?: "bottom_center" | "center";
  min_outside_frames?: number;
  min_inside_frames?: number;
  min_motion?: number;
  cooldown_s?: number;
  dedupe_radius?: number;
  min_seconds?: number;
  line?: [number, number][];
  direction?: "both" | "forward" | "backward";
  min_count?: number;
  area?: "zone" | "frame";
  confirm_s?: number;
  required_class?: string;
  part?: "top" | "whole";
  other_class?: string;
  max_distance?: number;
  /** proximity: alarm only while the other object moves at least this fast (share of the frame per second; 0: always) */
  other_min_speed?: number;
}

export interface Zone {
  points: [number, number][];
  name: string;
}

export interface Counts {
  frames: number;
  frames_validated: number;
  frames_disputed_open: number;
  frames_proposed: number;
  objects_proposed: number;
  objects_accepted: number;
  objects_corrected: number;
  objects_rejected: number;
  objects_added: number;
  objects_masked: number;
  events: number;
}

export interface VideoState {
  status: "processing" | "ready" | "error";
  filename: string;
  size: number;
  error?: string;
  preview?: boolean;
  source?: string;
  kind?: "images" | "video";
  info?: VideoInfo | PhotosInfo;
  /** Present when the project video was joined from several uploaded clips. */
  clips?: VideoClip[];
}

export interface VideoClip {
  name: string;
  start_frame: number;
  frames: number;
  start_s: number;
  duration_s: number;
  source: { width: number; height: number; fps: number };
}

export interface VideoInfo {
  width: number;
  height: number;
  fps: number;
  frame_count: number;
  duration_s: number;
}

/** What an imported photo set or dataset .zip contained. */
export interface PhotosInfo {
  images: number;
  skipped: number;
  label_format: "yolo" | "coco" | "voc" | null;
  imported_boxes: number;
  labels_reviewed: boolean;
  classes: string[];
}

export type MediaKind = "video" | "images";

export interface Project {
  id: string;
  name: string;
  prompt: string;
  stage: Stage;
  spec: Spec | null;
  spec_version: number;
  zone: Zone | null;
  zone_version: number;
  rule: Rule;
  rules: RuleDef[];
  rule_version: number;
  video: VideoState | null;
  media_kind: MediaKind;
  task: Task;
  /** Classification: the part of the frame that is classified (zone bbox with a margin, or the whole frame). */
  class_region: Box;
  cuts: number[];
  budget_limit_usd: number | null;
  spent_usd: number;
  is_demo: boolean;
  counts: Counts;
  next_action: string;
  thumb_url: string | null;
  created_at: number;
  updated_at: number;
}

export interface Provenance {
  agent: "labeler" | "user" | "detector";
  prompt?: string;
  model?: string;
  key_slot?: number;
  prompt_version?: string;
  spec_version?: number;
  frame_no: number;
  t: number;
  cached?: boolean;
  at: number;
}

export interface LabelObject {
  id: string;
  frame_id: string;
  cls: string;
  box: Box;
  original_box: Box | null;
  source: "claude" | "user" | "detector";
  state: ObjectState;
  confidence: number | null;
  note: string | null;
  provenance: Provenance | null;
  /** Mask polygons normalised 0..1, made from the box by the local segmenter; null = box only. */
  mask: number[][] | null;
  updated_at: number;
}

export interface Revision {
  id: number;
  action: string;
  target: string;
  target_id: string;
  before: Partial<LabelObject> | null;
  after: Partial<LabelObject> | null;
  undone: boolean;
  at: number;
}

export interface Frame {
  id: string;
  frame_no: number;
  t: number;
  width: number;
  height: number;
  status: "pending" | "proposed" | "validated";
  disputed: boolean;
  dispute_reason: string | null;
  note: string | null;
  url: string;
  /** A frame a device sent back (the model was unsure on it): not part of the project's video timeline. */
  origin?: FrameOrigin;
  counts?: { total: number; proposed: number; rejected: number };
  objects?: LabelObject[];
  history?: Revision[];
}

export interface Job {
  id: string;
  project_id: string;
  kind: "ingest" | "label" | "track" | "train" | "package" | "keyframes" | "pipeline" | "prelabel" | "photos" | "masks";
  status: "queued" | "running" | "done" | "failed" | "cancelled" | "interrupted";
  progress: {
    done?: number;
    total?: number;
    step?: string;
    cost_usd?: number;
    cached?: number;
    map50?: number;
    step_id?: string;
    sub?: { done?: number; total?: number; step?: string };
  };
  result: Record<string, unknown> | null;
  error: string | null;
  updated_at: number;
}

export interface Estimate {
  frames_selected: number;
  frames_cached: number;
  frames_to_pay: number;
  per_frame_usd: number;
  estimate_usd: number;
  model: string;
  key_slot: number;
  key_remaining_usd: number;
  project_limit_usd: number | null;
  project_spent_usd: number;
  prelabel: { available: boolean; frames_todo: number; detector_boxes: number; model: string };
  frames_check: number;
  max_usd: number;
  detector_check: { checked: number; exact: number; passed: boolean } | null;
  label_tiles: LabelTilesPlan;
}

export type LabelTilesMode = "auto" | "on" | "off";

/** Whether large frames are labeled in tiles so Claude sees small objects (see backend labeltiles.py). */
export interface LabelTilesPlan {
  mode: LabelTilesMode;
  active: boolean;
  reason: "small_frames" | "on" | "off" | "no_boxes_yet" | "tiny_objects" | "large_objects" | "classification";
  large_frames: number;
  tiles_per_frame: number;
  tiny_share: number | null;
  tile_px: number;
}

export interface Dataset {
  id: string;
  version: number;
  stats: {
    train: number;
    val: number;
    /** Detection and segmentation datasets. */
    task?: Task;
    boxes?: number;
    empty_frames?: number;
    /** Masks: annotations with a mask, and class-index PNGs (images where every box has a mask) per split. */
    masks?: number;
    mask_images?: number;
    mask_images_train?: number;
    mask_images_val?: number;
    /** Classification datasets: crops per class and split; frames without a class are left out. */
    images?: number;
    unlabeled?: number;
    per_class?: Record<string, { train: number; val: number }>;
    corrected: number;
    added: number;
    rejected: number;
    classes: string[];
  };
  created_at: number;
  download_url: string;
}

export interface CvEvent {
  id: string;
  track_id: string | null;
  frame_no: number;
  t: number;
  origin: "rule" | "user_missed";
  verdict: "false_positive" | "confirmed" | "missed" | null;
  zone_version: number;
  rule_version: number;
  /** Which rule fired, its kind and its numbers (seconds, direction, count, other_class, distance...). */
  rule_id: string | null;
  type: RuleType | null;
  detail: Record<string, unknown>;
  thumb_url: string;
}

export interface BudgetStatus {
  slots: { slot: number; env_name: string; configured: boolean; declared_budget_usd: number; spent_usd: number }[];
  roles: Record<string, number>;
  billing: { shared_billing: boolean; shared_pool_usd: number };
  total_spent_usd: number;
  model: string;
  pricing_per_mtok: { input: number; output: number; cache_read: number };
}

export interface TrainRun {
  id: string;
  kind: "train" | "package";
  created_at: number;
  meta: Record<string, unknown>;
}

export type PlanField = "architecture" | "imgsz" | "tiling" | "epochs_max" | "patience";

export interface PlanSettings {
  architecture: string;
  imgsz: number;
  tiling: "auto" | "on" | "off";
  epochs_max: number;
  patience: number;
}

export interface TrainPlan {
  id: string;
  created_at: number;
  status: "proposed" | "approved" | "rejected";
  current: boolean;
  task: Task;
  dataset_version: number;
  source: "claude" | "default";
  proposed: PlanSettings;
  final?: PlanSettings;
  edited?: PlanField[];
  reason: string;
  risks: string[];
  error?: string;
  cost_usd: number;
}

export interface PlanCatalog {
  archs: { id: string; params_m: number; licence: string; about: string }[];
  imgsz: number[];
  tiling: ("auto" | "on" | "off")[];
  default: PlanSettings;
}

export interface PlanSummary {
  id: string;
  source: "claude" | "default";
  proposed: PlanSettings;
  final: PlanSettings | null;
  edited: PlanField[];
  reason: string;
  risks: string[];
}

export interface CompareRun {
  id: string;
  created_at: number;
  task: Task;
  arch: string | null;
  imgsz: number | null;
  dataset_version: number | null;
  current_dataset: boolean;
  same_task: boolean;
  metric: string;
  score: number | null;
  metrics: Record<string, unknown>;
  epochs: number | null;
  duration_s: number | null;
  device: string | null;
  source: "plan" | "default" | "agent";
  package: { version: string; mean_ms: number | null; size_bytes: number | null } | null;
  packaged_latest: boolean;
  best: boolean;
  buildable: boolean;
}

export interface RunsCompare {
  metric: "map50_95" | "balanced_accuracy" | "miou";
  dataset_version: number | null;
  runs: CompareRun[];
  best: string | null;
}

export interface TrainStatus {
  ultralytics_available: boolean;
  can_train: boolean;
  runs: TrainRun[];
  datasets: Dataset[];
  plan: TrainPlan | null;
  compare: RunsCompare;
  catalog: PlanCatalog;
  plan_estimate_usd: number;
}

export type HealthCode =
  | "small_train" | "small_val" | "rare_class" | "imbalance" | "class_missing_val" | "no_empty" | "mostly_empty"
  | "tiny_boxes" | "unreadable" | "val_similar_video" | "val_leak" | "val_leak_few" | "duplicates";

export interface HealthFinding {
  level: "warn" | "info";
  code: HealthCode;
  params: Record<string, unknown>;
}

/** Dataset health check of one version (GET /dataset-health): findings are codes with numbers, worded by the UI. */
export interface DatasetHealth {
  dataset_version: number;
  task: Task;
  media: "images" | "video";
  imgsz: number;
  ok: boolean;
  findings: HealthFinding[];
  summary: {
    train: number;
    val: number;
    classes: Record<string, { train: number; val: number }>;
    empty_images: number;
    tiny_share: number | null;
    tiny_px: number;
    near_duplicates: "kept_together" | "could_not_separate" | null;
    duplicates: { images: number; images_with_duplicate: number; pairs: number; val_with_train_duplicate: number; val_images: number; max_bits: number };
  };
  augmentations: { name: string; value: string }[];
}

export interface CopilotAction {
  label: string;
  action: "show_disputed" | "goto_frame" | "open_stage" | "edit_zone" | "edit_rule" | "start_labeling" | "export_dataset";
  arg: string;
}

export type AgentKind = "label_auditor" | "ml_engineer" | "event_investigator";
export type AgentRunStatus = "queued" | "running" | "waiting_human" | "done" | "failed" | "cancelled" | "interrupted";

export interface PendingApproval {
  title: string;
  detail: string;
  code?: string;
  path?: string;
}

export interface AgentRun {
  id: string;
  project_id: string;
  agent: AgentKind;
  status: AgentRunStatus;
  goal: string;
  model: string;
  effort: string;
  steps_count: number;
  cost_usd: number;
  budget_usd: number;
  max_steps: number;
  key_slot: number;
  result: Record<string, unknown> | null;
  error: string | null;
  pending_approval: PendingApproval | null;
  created_at: number;
  updated_at: number;
}

export type AgentStepKind = "thinking" | "text" | "tool_call" | "tool_result" | "human" | "error" | "system";

export interface AgentStep {
  idx: number;
  kind: AgentStepKind;
  tool: string | null;
  summary: string;
  input: unknown | null;
  output: string | null;
  images: string[];
  is_error: boolean;
  cost_usd: number;
  tokens_in: number;
  tokens_out: number;
  key_slot: number;
  at: number;
}

export type AgentRunDetail = AgentRun & { steps: AgentStep[] };

export interface Finding {
  id: string;
  run_id: string;
  frame_id: string;
  object_id: string | null;
  kind: "flag" | "box_fix";
  reason: string;
  proposed_box: Box | null;
  status: "open" | "applied" | "dismissed";
  created_at: number;
  frame_url: string;
  t: number;
  frame_no: number;
}

export interface ValueMetrics {
  claude_boxes_total: number;
  accepted_without_edit: number;
  corrected: number;
  rejected: number;
  added_by_user: number;
  detector_boxes_total: number;
  detector_accepted: number;
  detector_frames: number;
  acceptance_rate: number | null;
  labeling_cost_usd: number;
  cost_per_frame_usd: number | null;
  claude_latency_ms_per_frame: number | null;
  local_model_ms_per_frame: number | null;
  local_fps: number | null;
  local_cpu: string | null;
  manual_trial: { frames: number; seconds_per_frame: number; mean_iou: number | null; missed: number; extra: number } | null;
  review_seconds_per_frame: number | null;
}

export type PipelineStepId = "spec" | "video" | "zone" | "prelabel" | "label" | "review" | "masks" | "dataset" | "events" | "plan" | "train" | "package";

export interface PipelineStep {
  id: PipelineStepId;
  kind: "auto" | "human";
  status: "done" | "running" | "todo" | "waiting_human";
  stage: Stage;
  detail: { estimate_usd?: number; max_usd?: number; frames_check?: number; frames_to_pay?: number; queue?: number; frames_validated?: number; version?: number | string | null; architecture?: string | null; rejected?: boolean };
}

export interface PipelineStatus {
  steps: PipelineStep[];
  next: PipelineStep | null;
  job: Job | null;
  done: boolean;
}

export interface FrameOrigin {
  device: string;
  camera: string;
  time: string;
  package_version: string;
  reason: { cls: string; conf: number };
}
