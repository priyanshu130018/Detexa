import { api } from './api';

export interface ModelEvaluationSummary {
  model_name?: string;
  model_version?: string;
  dataset?: string;
  split_strategy?: string;
  recommended_model?: string;
  roc_auc?: number;
  pr_auc?: number;
  precision?: number;
  recall?: number;
  f1?: number;
  specificity?: number;
  optimal_threshold?: number;
  threshold?: number;
  confusion_matrix?: number[][];
  tp?: number;
  tn?: number;
  fp?: number;
  fn?: number;
  row_counts?: Record<string, number>;
  fraud_rates?: Record<string, number>;
  date_ranges?: Record<string, Record<string, any>>;
  xgboost_only?: Record<string, any>;
  isolation_forest_only?: Record<string, any>;
  xgb_if_blend_80_20?: Record<string, any>;
  blend_comparison?: Record<string, any>;
  cost_based_thresholds?: {
    cost_missed_fraud_inr: number;
    cost_false_block_inr: number;
    cost_optimal_threshold: number;
    step_up_otp_threshold: number;
    block_threshold: number;
    min_validation_cost_inr: number;
    validation_cost_per_txn_inr: number;
    cost_savings_inr: number;
    tiers?: Record<string, { label: string; action: string; min_score: number; max_score: number; rule: string }>;
  };
}

export interface ScoreDriftBin {
  bin: string;
  expected_pct: number;
  actual_pct: number;
  psi_contribution: number;
}

export interface FeatureDriftItem {
  rank: number;
  feature: string;
  importance?: number | null;
  psi: number | null;
  status: string;
  train_mean: number | null;
  actual_mean: number | null;
  train_missing_rate?: number | null;
  actual_missing_rate?: number | null;
}

export interface DriftReport {
  window_size: number;
  scored_transactions_count: number;
  baseline_train_count: number;
  computed_at: string;
  model_version: string;
  overall_status: string;
  sufficient_sample?: boolean;
  score_drift: {
    psi: number | null;
    status: string;
    train_mean: number | null;
    actual_mean: number | null;
    bin_comparison?: ScoreDriftBin[];
  };
  feature_drift: FeatureDriftItem[];
  thresholds: {
    stable_max: number;
    moderate_max: number;
  };
}

export interface ModelMetadata {
  id: string;
  model_name: string;
  version: string;
  model_version?: string;
  algorithm: string;
  threshold: number;
  is_active: boolean;
  metrics?: Record<string, any>;
  trained_at: string;
  created_at?: string;
}

export interface ReadinessData {
  status: string;
  database: string;
  redis: string;
  models_loaded: boolean;
  timestamp: string;
}

export const systemService = {
  async getHealth(): Promise<{ status: string; app: string; version: string; env: string }> {
    const response = await api.get('/system/health');
    return response.data;
  },

  async getReadiness(): Promise<ReadinessData> {
    const response = await api.get<ReadinessData>('/system/readiness');
    return response.data;
  },

  async getModels(): Promise<ModelMetadata[]> {
    const response = await api.get<ModelMetadata[]>('/system/models');
    return response.data;
  },

  async getEvaluation(): Promise<ModelEvaluationSummary> {
    const response = await api.get<ModelEvaluationSummary>('/system/evaluation');
    return response.data;
  },

  async getDrift(windowSize = 10000): Promise<DriftReport> {
    const response = await api.get<DriftReport>('/system/drift', {
      params: { window_size: windowSize },
    });
    return response.data;
  },
};
