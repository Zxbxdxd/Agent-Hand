"""Fixed, descriptive protocol. No automatic adaptation after a failed validation case."""
from .. import DIGITS
from ..common import digest

DESIGN = dict(schema="revo2-passive-stop/1", study="digit_obstruction_only", arms="absent",
              body_control="absent", robot_output=False, model_api=False, render=False, simulation_only=True,
              hand="inventory_bound_revo2_pair", step_s=.0025, duration_s=1.30,
              controller="rsi_revo2.control.HandController", drive_count=6,
              load_free_training_fractions=[.32, .48, .64], test_fractions=[.40, .56],
              sides=["left","right"], test_fixtures=[None,*DIGITS], stop_radius_m=.005,
              stop_coordinate="pad_marker_at_72_percent_of_test_target", final_window_ms=100,
              max_sample_gap_ms=3, threshold="max(0.012 rad, 3 * maximum training deviation)",
              minimum_threshold_rad=.012, off_ratio=.6, continuous_ms=40, limit_margin_rad=.005,
              label="native stop contact on this digit in every sample of the final window",
              negative_label="no stop contact on this digit in the entire final window",
              intermittent="unscored", empty_trials=4, passive_stop_trials=20,
              validation_units="one finger x one fresh fixture", validation_units_n=120,
              trial_level_comparison="descriptive only", false_grip_expected=0, false_release_expected=0,
              deploy_to_field=False, field_thresholds=None, confirmation_required_for_new_experiment=True)
PIN = digest(DESIGN)
