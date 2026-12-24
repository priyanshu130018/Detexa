import { api } from './api';

export interface FeatureDefinitionItem {
  name: string;
  group: string;
  dtype: string;
  default_value: number;
  description: string;
}

export interface FeatureSchemaMetadata {
  schema_version: string;
  total_features: number;
  group_counts?: Record<string, number>;
  feature_names?: string[];
  groups: Record<string, FeatureDefinitionItem[] | { count: number; features: string[] }>;
}

export interface HotFeaturesResponse {
  user_key: string;
  features: Record<string, any>;
  ml_features: Record<string, number>;
}

export const featureService = {
  async getHotFeatures(userKey: string, params?: Record<string, any>): Promise<HotFeaturesResponse> {
    const response = await api.get<HotFeaturesResponse>(`/features/${userKey}`, { params });
    return response.data;
  },

  async getUserSummary(userKey: string): Promise<Record<string, any>> {
    const response = await api.get(`/features/${userKey}/summary`);
    return response.data;
  },

  async getSchemaMetadata(): Promise<FeatureSchemaMetadata> {
    const response = await api.get<FeatureSchemaMetadata>('/features/schema/metadata');
    return response.data;
  },

  async getUnifiedVector(userKey: string, params?: Record<string, any>): Promise<Record<string, any>> {
    const response = await api.get(`/features/vector/${userKey}`, { params });
    return response.data;
  },

  async getHealth(): Promise<Record<string, any>> {
    const response = await api.get('/features/health/status');
    return response.data;
  },
};
