import json

from eac.jobs import build_manifest
from eac.schema import validate_result_dir


def test_gpu_manifest_contains_ordered_jobs_and_resource_notes():
    manifest = build_manifest(profile="single_4090", result_dir="/tmp/sn-results")

    job_ids = [job["id"] for job in manifest["jobs"]]
    assert job_ids[:4] == ["cpu_preflight", "e0_metric_sanity", "kv_capacity_sanity", "kv_capacity_scan_head_share"]
    assert "kv_capacity_policy" in job_ids
    assert "kv_capacity_analysis" in job_ids
    assert "--require-gpu" not in manifest["jobs"][0]["command"]
    assert "e3_production_diagnosis" in job_ids
    assert "e6_robustness_stats" == job_ids[-1]
    assert manifest["profile"] == "single_4090"
    assert manifest["resources"]["min_vram_gb"] == 24
    assert all("command" in job and job["command"] for job in manifest["jobs"])


def test_schema_validator_accepts_quick_redesign_outputs(tmp_path):
    result_dir = tmp_path / "redesign"
    result_dir.mkdir()
    payloads = {
        "e0_metric_sanity.json": {"experiment": "E0_metric_sanity", "null_controls": {"mha": {"sn_abs_mean": 0.0}}, "alpha_results": []},
        "e1_controlled_validation.json": {"experiment": "E1_controlled_validation", "rows": [], "summary": {"sn_recovery_auc": 1.0}},
        "e2_matched_causal.json": {"experiment": "E2_matched_causal_validation", "rows": [], "summary": {"sn_degradation_spearman": {"rho": 0.9}}},
        "e3_production_diagnosis.json": {"experiment": "E3_production_diagnosis", "rows": [], "summary": {"n_mha_controls": 2}},
        "e4_architecture_decision.json": {"experiment": "E4_architecture_decision", "policy_rows": [], "summary": {"success": True}},
        "e5_related_methods.json": {"experiment": "E5_related_methods", "method_families": []},
        "e6_robustness_stats.json": {"experiment": "E6_robustness_stats", "acceptance_gates": {}, "statistics": {}},
        "kv_capacity_sanity.json": {"experiment": "KV_capacity_sanity", "rows": [], "layer_needs": [], "policy_rows": [], "summary": {}, "acceptance_gates": {}},
        "kv_capacity_scan_hf.json": {"experiment": "KV_capacity_scan_hf", "rows": [], "layer_needs": [], "summary": {}},
        "kv_capacity_policy.json": {"experiment": "KV_capacity_policy", "policy_rows": [], "summary": {}},
        "kv_capacity_analysis.json": {"experiment": "KV_capacity_analysis", "single_edit_prediction": {}, "policy_gain": {}, "acceptance_gates": {}},
    }
    for name, payload in payloads.items():
        (result_dir / name).write_text(json.dumps(payload))

    report = validate_result_dir(str(result_dir), track="full")

    assert report["ok"] is True
    assert report["missing_files"] == []
    assert report["schema_errors"] == []


def test_schema_validator_can_check_legacy_track_without_eac_files(tmp_path):
    result_dir = tmp_path / "legacy"
    result_dir.mkdir()
    payloads = {
        "e0_metric_sanity.json": {"experiment": "E0_metric_sanity", "null_controls": {}, "alpha_results": []},
        "e1_controlled_validation.json": {"experiment": "E1_controlled_validation", "rows": [], "summary": {}},
        "e2_matched_causal.json": {"experiment": "E2_matched_causal_validation", "rows": [], "summary": {}},
        "e3_production_diagnosis.json": {"experiment": "E3_production_diagnosis", "rows": [], "summary": {}},
        "e4_architecture_decision.json": {"experiment": "E4_architecture_decision", "policy_rows": [], "summary": {}},
        "e5_related_methods.json": {"experiment": "E5_related_methods", "method_families": []},
        "e6_robustness_stats.json": {"experiment": "E6_robustness_stats", "acceptance_gates": {}, "statistics": {}},
    }
    for name, payload in payloads.items():
        (result_dir / name).write_text(json.dumps(payload))

    report = validate_result_dir(str(result_dir), track="legacy")

    assert report["ok"] is True
    assert all(not name.startswith("kv_capacity") for name in report["expected_files"])


def test_schema_validator_can_check_cpu_only_eac_sanity(tmp_path):
    result_dir = tmp_path / "eac_cpu"
    result_dir.mkdir()
    (result_dir / "kv_capacity_sanity.json").write_text(json.dumps({
        "experiment": "KV_capacity_sanity",
        "rows": [],
        "layer_needs": [],
        "policy_rows": [],
        "summary": {},
        "acceptance_gates": {},
    }))

    report = validate_result_dir(str(result_dir), track="eac_cpu")

    assert report["ok"] is True
    assert report["expected_files"] == ["kv_capacity_sanity.json"]
