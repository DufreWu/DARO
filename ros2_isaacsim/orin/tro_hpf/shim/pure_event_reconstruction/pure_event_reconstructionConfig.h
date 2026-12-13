// Defaults of cfg/pure_event_reconstruction.cfg (upstream, commit 49c2244).
#pragma once
namespace pure_event_reconstruction {
struct pure_event_reconstructionConfig {
  bool Auto_detect_contrast_thresholds = false;
  bool Auto_adjust_dynamic_range = true;
  double Cutoff_frequency = 0.06;
  double Cutoff_frequency_per_event_component = 0.06;
  double Contrast_threshold_OFF = -0.1;
  double Contrast_threshold_ON = 0.1;
  double Intensity_min = -0.5;
  double Intensity_max = 1.5;
  double Spatial_filter_sigma = 0;
  bool Bilateral_filter = false;
  bool Color_display = false;
};
}
