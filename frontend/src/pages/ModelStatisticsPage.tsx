import React, { useEffect, useState, useCallback } from 'react';
import {
  Cpu,
  Sliders,
  RefreshCw,
  Search,
  FileCode,
  Activity,
} from 'lucide-react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
} from 'recharts';
import { systemService, ModelMetadata, ModelEvaluationSummary, DriftReport } from '../services/system.service';
import { featureService, FeatureSchemaMetadata, FeatureDefinitionItem } from '../services/feature.service';
import { decisionService } from '../services/decision.service';
import { DecisionStats } from '../types';
import { LoadingSpinner } from '../components/common/LoadingSpinner';
import { DecisionBadge } from '../components/common/DecisionBadge';

const formatNum = (val: number | undefined | null, digits: number): string =>
  typeof val === 'number' && Number.isFinite(val) ? val.toFixed(digits) : 'N/A';

const formatPct = (val: number | undefined | null, digits = 1): string =>
  typeof val === 'number' && Number.isFinite(val) ? `${(val * 100).toFixed(digits)}%` : 'N/A';

export const ModelStatisticsPage: React.FC = () => {
  const [models, setModels] = useState<ModelMetadata[]>([]);
  const [evaluation, setEvaluation] = useState<ModelEvaluationSummary | null>(null);
  const [drift, setDrift] = useState<DriftReport | null>(null);
  const [schemaMeta, setSchemaMeta] = useState<FeatureSchemaMetadata | null>(null);
  const [, setDecisionStats] = useState<DecisionStats | null>(null);
  const [rulesPolicy, setRulesPolicy] = useState<Record<string, any> | null>(null);
  const [loading, setLoading] = useState(true);
  const [featureSearch, setFeatureSearch] = useState('');
  const [selectedGroup, setSelectedGroup] = useState<string>('all');

  const fetchStats = useCallback(async () => {
    try {
      setLoading(true);
      const [modelsData, evalData, driftData, schemaData, decStatsData, policyData] = await Promise.all([
        systemService.getModels().catch(() => []),
        systemService.getEvaluation().catch(() => null),
        systemService.getDrift().catch(() => null),
        featureService.getSchemaMetadata().catch(() => null),
        decisionService.getDecisionStats().catch(() => null),
        decisionService.getRulesPolicy().catch(() => null),
      ]);

      setModels(modelsData || []);
      setEvaluation(evalData);
      setDrift(driftData);
      setSchemaMeta(schemaData);
      setDecisionStats(decStatsData);
      setRulesPolicy(policyData);
    } catch (err) {
      console.error('Error fetching model stats:', err);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchStats();
  }, [fetchStats]);

  if (loading) {
    return <LoadingSpinner size="lg" text="Loading ML model registry and evaluation metrics..." />;
  }

  const activeModel = models.find((m) => !m.model_name.toLowerCase().includes('behavior') && m.is_active) || models[0];
  const metrics = activeModel?.metrics || {};

  const rocAuc: number | undefined = evaluation?.roc_auc ?? metrics.roc_auc ?? metrics.auc_roc;
  const prAuc: number | undefined = evaluation?.pr_auc ?? metrics.pr_auc ?? metrics.auc_pr;
  const precisionVal: number | undefined = evaluation?.precision ?? metrics.precision;
  const recallVal: number | undefined = evaluation?.recall ?? metrics.recall;
  const f1Val: number | undefined = evaluation?.f1 ?? metrics.f1 ?? metrics.f1_score;
  const optimalThreshold: number | undefined =
    evaluation?.optimal_threshold ?? evaluation?.threshold ?? metrics.optimal_threshold ?? activeModel?.threshold;
  const trainedModelFeatures: number | undefined =
    metrics.total_features ?? schemaMeta?.total_features;

  const modelName = evaluation?.model_name || activeModel?.model_name || 'No Active Model';
  const modelVersion = evaluation?.model_version || activeModel?.version || activeModel?.model_version || 'N/A';
  const algorithm = activeModel?.algorithm || evaluation?.dataset || 'XGBoost Classifier (IEEE-CIS)';
  const testRowCount = evaluation?.row_counts?.test;
  const blend = evaluation?.xgb_if_blend_80_20;
  const ifOnly = evaluation?.isolation_forest_only;

  // Normalize schema groups from /features/schema/metadata
  const rawGroups = schemaMeta?.groups || {};
  const normalizedGroups: Record<string, { count: number; features: string[] }> = {};
  Object.entries(rawGroups).forEach(([groupName, groupVal]) => {
    if (Array.isArray(groupVal)) {
      normalizedGroups[groupName] = {
        count: groupVal.length,
        features: groupVal.map((item: FeatureDefinitionItem) => item.name),
      };
    } else if (groupVal && Array.isArray(groupVal.features)) {
      normalizedGroups[groupName] = {
        count: groupVal.count ?? groupVal.features.length,
        features: groupVal.features,
      };
    }
  });

  const allFeaturesWithCategory = Object.entries(normalizedGroups).flatMap(([cat, g]) =>
    g.features.map((f: string) => ({ name: f, category: cat }))
  );

  const filteredFeatures = allFeaturesWithCategory.filter((f) => {
    const matchesSearch = f.name.toLowerCase().includes(featureSearch.toLowerCase());
    const matchesGroup = selectedGroup === 'all' || f.category === selectedGroup;
    return matchesSearch && matchesGroup;
  });

  const totalCanonFeatures = schemaMeta?.total_features ?? allFeaturesWithCategory.length;
  const challengeThresh = rulesPolicy?.fraud_threshold ?? 0.6;
  const blockThresh = rulesPolicy?.high_risk_threshold ?? 0.85;

  return (
    <div className="space-y-8 pb-16">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-2xl lg:text-3xl font-extrabold text-black dark:text-white tracking-tight flex items-center gap-3">
            <Cpu className="w-8 h-8 text-blue-600 dark:text-blue-400" />
            ML Model Registry & Evaluation Metrics
          </h1>
          <p className="text-sm text-black/60 dark:text-white/60 mt-1">
            Held-out IEEE-CIS time-split test metrics from <code className="font-mono text-xs">evaluation_results.json</code> and runtime feature schema
          </p>
        </div>
        <button
          onClick={fetchStats}
          className="inline-flex items-center gap-2 px-3.5 py-2 rounded-xl text-xs font-semibold bg-white dark:bg-black border border-black/10 dark:border-white/10 text-black dark:text-white hover:bg-black/5 dark:hover:bg-white/5 shadow-sm transition cursor-pointer"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          <span>Refresh Metadata</span>
        </button>
      </div>

      {/* Top Banner: Active Production Model Card */}
      <div className="bg-white dark:bg-black border border-black/10 dark:border-white/10 rounded-2xl p-6 shadow-sm space-y-6">
        <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4 border-b border-black/10 dark:border-white/10 pb-4">
          <div>
            <div className="flex items-center gap-2.5 flex-wrap">
              <h2 className="text-xl font-bold text-black dark:text-white">{modelName}</h2>
              <span className="px-2.5 py-0.5 rounded-full text-xs font-bold bg-blue-600/10 text-blue-600 dark:text-blue-400 border border-blue-600/30">
                Active Evaluation Artifact
              </span>
            </div>
            <p className="text-xs text-black/60 dark:text-white/60 mt-1 font-mono">
              Engine: <span className="text-blue-600 dark:text-blue-400 font-semibold">{algorithm}</span> • Version: <span className="text-black dark:text-white">{modelVersion}</span>
            </p>
            {evaluation?.split_strategy && (
              <p className="text-[11px] text-black/50 dark:text-white/50 mt-1">
                {evaluation.split_strategy}
                {typeof testRowCount === 'number' ? ` (${testRowCount.toLocaleString()} held-out test rows)` : ''}
              </p>
            )}
          </div>

          <div className="flex items-center gap-3">
            <div className="text-right">
              <span className="text-[10px] uppercase font-bold text-black/40 dark:text-white/40">Optimal Val Threshold</span>
              <div className="text-2xl font-black text-blue-600 dark:text-blue-400 font-mono">
                {formatNum(optimalThreshold, 4)}
              </div>
              <span className="text-[10px] text-black/40 dark:text-white/40">Tuned on val split only</span>
            </div>
          </div>
        </div>

        {/* Model Evaluation Metric Badges (Strictly from evaluation_results.json) */}
        <div className="grid grid-cols-2 sm:grid-cols-6 gap-3">
          <div className="p-3.5 rounded-xl bg-black/5 dark:bg-white/5 border border-black/10 dark:border-white/10 text-center">
            <span className="text-[10px] uppercase font-bold text-black/60 dark:text-white/60">ROC - AUC</span>
            <div className="text-xl font-black text-blue-600 dark:text-blue-400 mt-0.5">
              {formatNum(rocAuc, 4)}
            </div>
            <span className="text-[10px] text-black/40 dark:text-white/40">Held-out test</span>
          </div>

          <div className="p-3.5 rounded-xl bg-black/5 dark:bg-white/5 border border-black/10 dark:border-white/10 text-center">
            <span className="text-[10px] uppercase font-bold text-black/60 dark:text-white/60">PR - AUC</span>
            <div className="text-xl font-black text-blue-600 dark:text-blue-400 mt-0.5">
              {formatNum(prAuc, 4)}
            </div>
            <span className="text-[10px] text-black/40 dark:text-white/40">Precision-Recall</span>
          </div>

          <div className="p-3.5 rounded-xl bg-black/5 dark:bg-white/5 border border-black/10 dark:border-white/10 text-center">
            <span className="text-[10px] uppercase font-bold text-black/60 dark:text-white/60">Precision</span>
            <div className="text-xl font-black text-blue-600 dark:text-blue-400 mt-0.5">
              {formatPct(precisionVal, 2)}
            </div>
            <span className="text-[10px] text-black/40 dark:text-white/40">Test positive rate</span>
          </div>

          <div className="p-3.5 rounded-xl bg-black/5 dark:bg-white/5 border border-black/10 dark:border-white/10 text-center">
            <span className="text-[10px] uppercase font-bold text-black/60 dark:text-white/60">Recall</span>
            <div className="text-xl font-black text-blue-600 dark:text-blue-400 mt-0.5">
              {formatPct(recallVal, 2)}
            </div>
            <span className="text-[10px] text-black/40 dark:text-white/40">Fraud coverage</span>
          </div>

          <div className="p-3.5 rounded-xl bg-black/5 dark:bg-white/5 border border-black/10 dark:border-white/10 text-center">
            <span className="text-[10px] uppercase font-bold text-black/60 dark:text-white/60">F1 Score</span>
            <div className="text-xl font-black text-blue-600 dark:text-blue-400 mt-0.5">
              {formatNum(f1Val, 4)}
            </div>
            <span className="text-[10px] text-black/40 dark:text-white/40">Harmonic mean</span>
          </div>

          <div className="p-3.5 rounded-xl bg-black/5 dark:bg-white/5 border border-black/10 dark:border-white/10 text-center">
            <span className="text-[10px] uppercase font-bold text-black/60 dark:text-white/60">Model Inputs</span>
            <div className="text-xl font-black text-blue-600 dark:text-blue-400 mt-0.5">
              {trainedModelFeatures ?? 'N/A'}
            </div>
            <span className="text-[10px] text-black/40 dark:text-white/40">Trained columns</span>
          </div>
        </div>

        {/* XGBoost vs IF Blend Comparison (when present in evaluation_results.json) */}
        {(blend || ifOnly) && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs pt-2 border-t border-black/10 dark:border-white/10">
            {blend && (
              <div className="p-3.5 rounded-xl bg-black/5 dark:bg-white/5 border border-black/10 dark:border-white/10 flex justify-between items-center">
                <div>
                  <span className="font-bold text-black dark:text-white">XGBoost + Isolation Forest (80/20 Blend)</span>
                  <p className="text-black/60 dark:text-white/60 text-[11px] mt-0.5">
                    ROC-AUC: {formatNum(blend.roc_auc, 4)} • PR-AUC: {formatNum(blend.pr_auc, 4)} • F1: {formatNum(blend.f1, 4)}
                  </p>
                </div>
              </div>
            )}
            {ifOnly && (
              <div className="p-3.5 rounded-xl bg-black/5 dark:bg-white/5 border border-black/10 dark:border-white/10 flex justify-between items-center">
                <div>
                  <span className="font-bold text-black dark:text-white">Isolation Forest Standalone</span>
                  <p className="text-black/60 dark:text-white/60 text-[11px] mt-0.5">
                    ROC-AUC: {formatNum(ifOnly.test_roc_auc, 4)} • PR-AUC: {formatNum(ifOnly.test_pr_auc, 4)} • {ifOnly.fitted_on || 'Legitimate rows only'}
                  </p>
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Decision Rules Policy & Arbitration */}
      <div className="bg-white dark:bg-black border border-black/10 dark:border-white/10 rounded-2xl p-6 shadow-sm space-y-5">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 border-b border-black/10 dark:border-white/10 pb-3">
          <div>
            <h3 className="text-base font-bold text-black dark:text-white flex items-center gap-2">
              <Sliders className="w-4 h-4 text-blue-600 dark:text-blue-400" />
              Configured Decision Rules & Policy Thresholds
            </h3>
            <p className="text-xs text-black/60 dark:text-white/60 mt-0.5">
              Dynamic rule arbitration evaluated in real-time alongside ML scoring
            </p>
          </div>
          <span className="text-[10px] font-mono bg-black/5 dark:bg-white/5 text-black/60 dark:text-white/60 px-2 py-1 rounded border border-black/10 dark:border-white/10">
            Loaded from policy endpoint & env config
          </span>
        </div>

        {/* Threshold Bands */}
        <div className="grid grid-cols-1 sm:grid-cols-4 gap-3">
          <div className="p-3 rounded-xl bg-blue-600/10 border border-blue-600/20 text-center">
            <span className="text-[10px] uppercase font-bold text-blue-600 dark:text-blue-400">ALLOW Band</span>
            <div className="text-base font-bold text-black dark:text-white mt-0.5">Score &lt; 0.30</div>
            <span className="text-[10px] text-black/60 dark:text-white/60">Zero frictionless pass</span>
          </div>

          <div className="p-3 rounded-xl bg-blue-600/10 border border-blue-600/20 text-center">
            <span className="text-[10px] uppercase font-bold text-blue-600 dark:text-blue-400">CHALLENGE Band</span>
            <div className="text-base font-bold text-black dark:text-white mt-0.5">0.30 &le; Score &lt; {challengeThresh}</div>
            <span className="text-[10px] text-black/60 dark:text-white/60">Trigger MFA Step-Up</span>
          </div>

          <div className="p-3 rounded-xl bg-red-600/10 border border-red-600/20 text-center">
            <span className="text-[10px] uppercase font-bold text-red-600 dark:text-red-400">REVIEW Band</span>
            <div className="text-base font-bold text-black dark:text-white mt-0.5">{challengeThresh} &le; Score &lt; {blockThresh}</div>
            <span className="text-[10px] text-black/60 dark:text-white/60">Flag for manual triage</span>
          </div>

          <div className="p-3 rounded-xl bg-red-600/10 border border-red-600/20 text-center">
            <span className="text-[10px] uppercase font-bold text-red-600 dark:text-red-400">BLOCK Band</span>
            <div className="text-base font-bold text-black dark:text-white mt-0.5">Score &ge; {blockThresh}</div>
            <span className="text-[10px] text-black/60 dark:text-white/60">Immediate hard decline</span>
          </div>
        </div>

        {/* Rules Table */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
          <div className="p-3 rounded-xl bg-black/5 dark:bg-white/5 border border-black/10 dark:border-white/10 flex justify-between items-center">
            <div>
              <span className="font-bold text-black dark:text-white">RULE_VELOCITY</span>
              <p className="text-black/60 dark:text-white/60 text-[11px]">Burst velocity ceiling (1m &gt; 3 or 5m &gt; 8 txns)</p>
            </div>
            <DecisionBadge decision="BLOCK" size="sm" />
          </div>

          <div className="p-3 rounded-xl bg-black/5 dark:bg-white/5 border border-black/10 dark:border-white/10 flex justify-between items-center">
            <div>
              <span className="font-bold text-black dark:text-white">RULE_AUTH_FAIL</span>
              <p className="text-black/60 dark:text-white/60 text-[11px]">PIN/CVV failure streak &gt; 3 in 5m</p>
            </div>
            <DecisionBadge decision="CHALLENGE" size="sm" />
          </div>

          <div className="p-3 rounded-xl bg-black/5 dark:bg-white/5 border border-black/10 dark:border-white/10 flex justify-between items-center">
            <div>
              <span className="font-bold text-black dark:text-white">RULE_DEVICE_HOP</span>
              <p className="text-black/60 dark:text-white/60 text-[11px]">New unrecognized hardware fingerprint</p>
            </div>
            <DecisionBadge decision="CHALLENGE" size="sm" />
          </div>

          <div className="p-3 rounded-xl bg-black/5 dark:bg-white/5 border border-black/10 dark:border-white/10 flex justify-between items-center">
            <div>
              <span className="font-bold text-black dark:text-white">RULE_GRAPH_COLLUSION</span>
              <p className="text-black/60 dark:text-white/60 text-[11px]">Shared device &gt; 3 accounts with confirmed fraud</p>
            </div>
            <DecisionBadge decision="BLOCK" size="sm" />
          </div>
        </div>

        {evaluation?.cost_based_thresholds && (
          <div className="pt-4 border-t border-black/10 dark:border-white/10 space-y-3">
            <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
              <div>
                <h4 className="text-sm font-bold text-black dark:text-white">
                  Cost-Based Three-Tier Thresholds (Validation-Optimized)
                </h4>
                <p className="text-[11px] text-black/60 dark:text-white/60">
                  Missed Fraud Cost: ₹{evaluation.cost_based_thresholds.cost_missed_fraud_inr.toLocaleString()} • False Block Cost: ₹{evaluation.cost_based_thresholds.cost_false_block_inr.toLocaleString()}
                </p>
              </div>
              <span className="text-[11px] font-mono text-blue-600 dark:text-blue-400">
                Min Cost: ₹{evaluation.cost_based_thresholds.min_validation_cost_inr.toLocaleString()} (₹{evaluation.cost_based_thresholds.validation_cost_per_txn_inr.toFixed(2)}/txn)
              </span>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
              <div className="p-3 rounded-xl bg-emerald-600/10 border border-emerald-600/20 text-center">
                <span className="text-[10px] uppercase font-bold text-emerald-600 dark:text-emerald-400">Tier 1: Approve</span>
                <div className="text-sm font-bold text-black dark:text-white mt-0.5 font-mono">
                  Score &lt; {formatNum(evaluation.cost_based_thresholds.step_up_otp_threshold, 4)}
                </div>
              </div>
              <div className="p-3 rounded-xl bg-amber-500/10 border border-amber-500/20 text-center">
                <span className="text-[10px] uppercase font-bold text-amber-600 dark:text-amber-400">Tier 2: Step-Up OTP</span>
                <div className="text-sm font-bold text-black dark:text-white mt-0.5 font-mono">
                  {formatNum(evaluation.cost_based_thresholds.step_up_otp_threshold, 4)} &le; Score &lt; {formatNum(evaluation.cost_based_thresholds.block_threshold, 4)}
                </div>
              </div>
              <div className="p-3 rounded-xl bg-red-600/10 border border-red-600/20 text-center">
                <span className="text-[10px] uppercase font-bold text-red-600 dark:text-red-400">Tier 3: Block</span>
                <div className="text-sm font-bold text-black dark:text-white mt-0.5 font-mono">
                  Score &ge; {formatNum(evaluation.cost_based_thresholds.block_threshold, 4)}
                </div>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Feature & Score Drift Monitor (PSI) */}
      <div className="bg-white dark:bg-black border border-black/10 dark:border-white/10 rounded-2xl p-6 shadow-sm space-y-5">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 border-b border-black/10 dark:border-white/10 pb-3">
          <div>
            <h3 className="text-base font-bold text-black dark:text-white flex items-center gap-2">
              <Activity className="w-4 h-4 text-blue-600 dark:text-blue-400" />
              Feature &amp; Score Drift Monitor (PSI)
            </h3>
            <p className="text-xs text-black/60 dark:text-white/60 mt-0.5">
              Population Stability Index between training baseline ({drift?.baseline_train_count?.toLocaleString() ?? 0} rows) and latest {drift?.scored_transactions_count?.toLocaleString() ?? 0} / {(drift?.window_size ?? 10000).toLocaleString()} scored transactions
            </p>
          </div>
          <span
            className={`px-2.5 py-1 rounded-full text-xs font-bold uppercase ${
              drift?.overall_status === 'significant_drift'
                ? 'bg-red-600/15 text-red-600 dark:text-red-400 border border-red-600/30'
                : drift?.overall_status === 'moderate_drift'
                ? 'bg-amber-500/15 text-amber-600 dark:text-amber-400 border border-amber-500/30'
                : drift?.overall_status === 'stable'
                ? 'bg-emerald-600/15 text-emerald-600 dark:text-emerald-400 border border-emerald-600/30'
                : 'bg-black/10 dark:bg-white/10 text-black/60 dark:text-white/60'
            }`}
          >
            {drift?.overall_status?.replace('_', ' ') ?? 'unavailable'}
          </span>
        </div>

        {drift ? (
          <div className="space-y-5">
            {/* Score PSI Summary + Distribution Comparison */}
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
              <div className="p-4 rounded-xl bg-black/5 dark:bg-white/5 border border-black/10 dark:border-white/10 space-y-2">
                <span className="text-[10px] uppercase font-bold text-black/60 dark:text-white/60">Score Distribution PSI</span>
                <div className="text-2xl font-black font-mono text-blue-600 dark:text-blue-400">
                  {drift.score_drift.psi !== null ? drift.score_drift.psi.toFixed(4) : 'N/A'}
                </div>
                <div className="text-xs text-black/60 dark:text-white/60 space-y-0.5">
                  <div>Status: <strong className="uppercase">{drift.score_drift.status.replace('_', ' ')}</strong></div>
                  <div>Train Mean Score: <strong className="font-mono">{formatNum(drift.score_drift.train_mean, 4)}</strong></div>
                  <div>Latest Mean Score: <strong className="font-mono">{formatNum(drift.score_drift.actual_mean, 4)}</strong></div>
                </div>
                <p className="text-[10px] text-black/50 dark:text-white/50 pt-1">
                  PSI &lt; {drift.thresholds.stable_max}: Stable • {drift.thresholds.stable_max}–{drift.thresholds.moderate_max}: Moderate • &ge; {drift.thresholds.moderate_max}: Significant
                </p>
              </div>

              {drift.score_drift.bin_comparison && drift.score_drift.bin_comparison.length > 0 && (
                <div className="lg:col-span-2 p-4 rounded-xl bg-black/5 dark:bg-white/5 border border-black/10 dark:border-white/10">
                  <span className="text-[10px] uppercase font-bold text-black/60 dark:text-white/60 block mb-2">
                    Score Distribution: Train (%) vs Latest Scored (%)
                  </span>
                  <div className="h-40 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={drift.score_drift.bin_comparison} margin={{ top: 5, right: 10, left: -20, bottom: 0 }}>
                        <XAxis dataKey="bin" tick={{ fontSize: 9 }} />
                        <YAxis tick={{ fontSize: 10 }} />
                        <Tooltip />
                        <Legend wrapperStyle={{ fontSize: '11px' }} />
                        <Bar dataKey="expected_pct" name="Train %" fill="#3b82f6" />
                        <Bar dataKey="actual_pct" name="Latest %" fill="#ef4444" />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}
            </div>

            {/* Top-10 Features PSI Table */}
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left border-collapse">
                <thead>
                  <tr className="border-b border-black/10 dark:border-white/10 text-black/60 dark:text-white/60 uppercase text-[10px]">
                    <th className="py-2 pr-3">Rank</th>
                    <th className="py-2 pr-3">Feature</th>
                    <th className="py-2 pr-3">PSI</th>
                    <th className="py-2 pr-3">Status</th>
                    <th className="py-2 pr-3">Train Mean</th>
                    <th className="py-2 pr-3">Latest Mean</th>
                    <th className="py-2">Missing (Train / Latest)</th>
                  </tr>
                </thead>
                <tbody>
                  {drift.feature_drift.map((item) => (
                    <tr key={item.feature} className="border-b border-black/5 dark:border-white/5">
                      <td className="py-2 pr-3 font-mono text-black/60 dark:text-white/60">#{item.rank}</td>
                      <td className="py-2 pr-3 font-mono font-semibold text-black dark:text-white">{item.feature}</td>
                      <td className="py-2 pr-3 font-mono font-bold text-blue-600 dark:text-blue-400">
                        {item.psi !== null ? item.psi.toFixed(4) : 'N/A'}
                      </td>
                      <td className="py-2 pr-3">
                        <span
                          className={`px-2 py-0.5 rounded text-[10px] font-bold uppercase ${
                            item.status === 'significant_drift'
                              ? 'bg-red-600/15 text-red-600 dark:text-red-400'
                              : item.status === 'moderate_drift'
                              ? 'bg-amber-500/15 text-amber-600 dark:text-amber-400'
                              : item.status === 'stable'
                              ? 'bg-emerald-600/15 text-emerald-600 dark:text-emerald-400'
                              : 'bg-black/10 dark:bg-white/10 text-black/60 dark:text-white/60'
                          }`}
                        >
                          {item.status.replace('_', ' ')}
                        </span>
                      </td>
                      <td className="py-2 pr-3 font-mono">{formatNum(item.train_mean, 4)}</td>
                      <td className="py-2 pr-3 font-mono">{formatNum(item.actual_mean, 4)}</td>
                      <td className="py-2 font-mono">
                        {formatPct(item.train_missing_rate, 1)} / {formatPct(item.actual_missing_rate, 1)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ) : (
          <div className="py-6 text-center text-xs text-black/50 dark:text-white/50">
            Drift report unavailable. Ensure drift_baseline.json is generated and backend is reachable.
          </div>
        )}
      </div>

      {/* Canonical Runtime Feature Schema Dictionary */}
      <div className="bg-white dark:bg-black border border-black/10 dark:border-white/10 rounded-2xl p-6 shadow-sm space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 border-b border-black/10 dark:border-white/10 pb-3">
          <div>
            <div className="flex items-center gap-2">
              <h3 className="text-base font-bold text-black dark:text-white flex items-center gap-2">
                <FileCode className="w-4 h-4 text-blue-600 dark:text-blue-400" />
                Canonical Feature Schema Dictionary ({totalCanonFeatures} Runtime Vector Features)
              </h3>
              <span className="text-[10px] font-mono bg-blue-600/10 text-blue-600 dark:text-blue-400 px-2 py-0.5 rounded border border-blue-600/20">
                {schemaMeta?.schema_version || modelVersion}
              </span>
            </div>
            <p className="text-xs text-black/60 dark:text-white/60 mt-0.5">
              Unified schema loaded live from <code className="font-mono">/api/v1/features/schema/metadata</code>
            </p>
          </div>

          <div className="flex items-center gap-2 flex-wrap">
            <div className="relative">
              <Search className="w-3.5 h-3.5 absolute left-2.5 top-2.5 text-black/40 dark:text-white/40" />
              <input
                type="text"
                value={featureSearch}
                onChange={(e) => setFeatureSearch(e.target.value)}
                placeholder="Search feature name..."
                className="bg-white dark:bg-black border border-black/20 dark:border-white/20 rounded-xl pl-8 pr-3 py-1.5 text-xs text-black dark:text-white placeholder:text-black/40 dark:placeholder:text-white/40 focus:outline-none focus:border-blue-600"
              />
            </div>

            <select
              value={selectedGroup}
              onChange={(e) => setSelectedGroup(e.target.value)}
              className="bg-white dark:bg-black border border-black/20 dark:border-white/20 rounded-xl px-3 py-1.5 text-xs text-black dark:text-white focus:outline-none focus:border-blue-600"
            >
              <option value="all">All Groups ({totalCanonFeatures})</option>
              {Object.entries(normalizedGroups).map(([groupKey, groupObj]) => (
                <option key={groupKey} value={groupKey}>
                  {groupKey} ({groupObj.count})
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* Feature Tags Grid */}
        {filteredFeatures.length > 0 ? (
          <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-2.5">
            {filteredFeatures.map((feat) => (
              <div
                key={`${feat.category}-${feat.name}`}
                className="p-2.5 rounded-xl border border-black/10 dark:border-white/10 text-xs font-mono font-semibold flex items-center justify-between gap-2 shadow-sm bg-black/5 dark:bg-white/5 text-black dark:text-white"
              >
                <span className="truncate">{feat.name}</span>
                <span className="text-[9px] uppercase text-blue-600 dark:text-blue-400 tracking-wider">
                  {feat.category.split('_')[0]}
                </span>
              </div>
            ))}
          </div>
        ) : (
          <div className="py-6 text-center text-xs text-black/50 dark:text-white/50">
            No feature definitions available from backend metadata endpoint.
          </div>
        )}
      </div>
    </div>
  );
};
