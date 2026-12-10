export type ScanRole = 'k0' | 'k1' | 'k2' | 'k3' | 'flat' | 'calib0' | 'calib90';
export const PRIMARY_ROLES: ScanRole[] = ['k0', 'k1', 'k2', 'k3'];
export const OPTIONAL_ROLES: ScanRole[] = ['flat', 'calib0', 'calib90'];

export type LightSideMode = 'auto' | 'left' | 'right';
export type RejectionMode = 'none' | 'drop_brightest' | 'drop_brightest_and_darkest';
export type RoughnessMethod = 'compare' | 'ggx' | 'beckmann' | 'ward';
export type BaselineStatistic = 'median' | 'mode' | 'mean';

export interface PipelineConfig {
  io: {
    input_is_srgb: boolean;
    luma_weights: [number, number, number];
    black_level: number | null;
    black_percentile: number;
    flat_field_blur_sigma: number;
  };
  light: {
    side: LightSideMode;
    az0_deg: number;
    el_deg: number;
    source: 'seed' | 'config';
  };
  align: {
    rigid: {
      nominal_step_deg: number;
      ecc_refine: boolean;
      feature_refine: boolean;
      feature_gate_frac: number;
      feature_min_inliers: number;
      feature_count: number;
      feature_iters: number;
    };
    nonrigid: {
      enabled: boolean;
      proxy: 'mask_dt' | 'veins' | 'mask_dt+veins';
      vein_highpass_sigma: number;
      flow_downscale: number;
      flow_smooth_sigma: number;
      max_warp_px: number;
    };
    mask: {
      close_radius: number;
      open_radius: number;
      keep_largest: boolean;
      detect_interior_holes: boolean;
      min_valid_samples: number;
    };
  };
  multi_object: {
    enabled: boolean;
    min_component_fraction: number;
    max_objects: number;
    detection_max_dimension: number;
    max_match_cost: number;
    crop_margin_fraction: number;
    atlas_size: 2048 | 4096 | 8192;
    gutter_fraction: number;
  };
  solve: {
    rejection: RejectionMode;
    min_surviving: number;
    ridge_lambda: number;
    misreg: {
      enabled: boolean;
      flush_deg: number;
      hard_rel: number;
      improve_deg: number;
      fill_flush_deg: number;
      fill_rel: number;
      ref_sigma: number;
      albedo_floor: number;
      fill_dilate_px: number;
    };
  };
  roughness: {
    enabled: boolean;
    method: RoughnessMethod;
    baseline: number;
    baseline_statistic: BaselineStatistic;
    detail_strength: number;
    max_deviation: number;
    consensus_agreement: number;
    min_roughness: number;
    max_roughness: number;
    estimation_scale: number;
    candidates: number;
    saturation: number;
    min_n_dot_l: number;
    noise_floor: number;
    min_confidence: number;
    min_support_fraction: number;
    spatial_sigma: number;
    geometry_sigma: number;
    bits: 8 | 16;
    write_raw_qa: boolean;
  };
  integrate: {
    enabled: boolean;
    highpass_sigma: number;
  };
  output: {
    normal_bits: 8 | 16;
    edge: {
      trim_px: number;
      smooth_px: number;
      pad_px: number;
    };
    alpha: {
      enabled: boolean;
      feather_px: number;
    };
    albedo_linear: boolean;
    albedo_srgb: boolean;
    smooth: {
      normals_bilateral: boolean;
      bilateral_d: number;
      bilateral_sigma_color: number;
      bilateral_sigma_space: number;
    };
  };
  runtime: {
    scale: number;
    auto_crop: boolean;
  };
}

export const DEFAULT_CONFIG: PipelineConfig = {
  io: {
    input_is_srgb: true,
    luma_weights: [0.2126, 0.7152, 0.0722],
    black_level: 0.0,
    black_percentile: 1.0,
    flat_field_blur_sigma: 0.0,
  },
  light: {
    side: 'auto',
    az0_deg: 90.0,
    el_deg: 30.0,
    source: 'seed',
  },
  align: {
    rigid: {
      nominal_step_deg: 90.0,
      ecc_refine: true,
      feature_refine: true,
      feature_gate_frac: 0.015,
      feature_min_inliers: 12,
      feature_count: 1500,
      feature_iters: 3,
    },
    nonrigid: {
      enabled: true,
      proxy: 'mask_dt+veins',
      vein_highpass_sigma: 6.0,
      flow_downscale: 0.25,
      flow_smooth_sigma: 2.0,
      max_warp_px: 160,
    },
    mask: {
      close_radius: 5,
      open_radius: 3,
      keep_largest: true,
      detect_interior_holes: false,
      min_valid_samples: 3,
    },
  },
  multi_object: {
    enabled: false,
    min_component_fraction: 0.001,
    max_objects: 32,
    detection_max_dimension: 1200,
    max_match_cost: 3.0,
    crop_margin_fraction: 0.12,
    atlas_size: 2048,
    gutter_fraction: 0.04,
  },
  solve: {
    rejection: 'drop_brightest',
    min_surviving: 3,
    ridge_lambda: 1e-6,
    misreg: {
      enabled: true,
      flush_deg: 12.0,
      hard_rel: 0.7,
      improve_deg: 5.0,
      fill_flush_deg: 20.0,
      fill_rel: 0.5,
      ref_sigma: 6.0,
      albedo_floor: 0.02,
      fill_dilate_px: 1,
    },
  },
  roughness: {
    enabled: true,
    method: 'compare',
    baseline: 0.7,
    baseline_statistic: 'median',
    detail_strength: 0.25,
    max_deviation: 0.08,
    consensus_agreement: 0.06,
    min_roughness: 0.02,
    max_roughness: 1.0,
    estimation_scale: 0.5,
    candidates: 24,
    saturation: 0.995,
    min_n_dot_l: 0.03,
    noise_floor: 0.002,
    min_confidence: 0.04,
    min_support_fraction: 0.02,
    spatial_sigma: 8.0,
    geometry_sigma: 0.08,
    bits: 16,
    write_raw_qa: true,
  },
  integrate: {
    enabled: true,
    highpass_sigma: 0.0,
  },
  output: {
    normal_bits: 16,
    edge: {
      trim_px: 6,
      smooth_px: 3,
      pad_px: 0,
    },
    alpha: {
      enabled: true,
      feather_px: 0.0,
    },
    albedo_linear: true,
    albedo_srgb: true,
    smooth: {
      normals_bilateral: false,
      bilateral_d: 5,
      bilateral_sigma_color: 0.05,
      bilateral_sigma_space: 3.0,
    },
  },
  runtime: {
    scale: 0.5,
    auto_crop: true,
  },
};

export interface ResidualStat {
  scan: number;
  mean: number;
  p95: number;
  max: number;
}

export interface OutputFileEntry {
  name: string;
  kind: 'png' | 'txt' | 'json';
  bytes: number;
  width?: number;
  height?: number;
  bits?: number;
  data: Uint8Array;
  /** Optional 8-bit RGBA preview PNG when primary is 16-bit for fast browser<img> display */
  previewData?: Uint8Array;
}

export interface RunSummary {
  az0: number;
  el: number;
  thetas: number[];
  residual_means: number[];
  residual: ResidualStat[];
  valid_px: number;
  width: number;
  height: number;
  light_side: 'left' | 'right';
  light_side_mode: LightSideMode;
  light_side_confidence: number;
  light_side_suggested: 'left' | 'right';
  light_side_warning: string | null;
  object_count?: number;
  atlas_size?: number;
  duration_ms: number;
}

export interface DecodedInputImage {
  role: ScanRole;
  name: string;
  width: number;
  height: number;
  bitsPerChannel: 8 | 16;
  /** Interleaved RGB float32 in [0, 1] (pre-gamma / native sRGB normalized) or Uint8/Uint16 */
  rgba8?: Uint8ClampedArray;
  rgb16?: Uint16Array;
}
