from pathlib import Path
import unittest

from fsg_rl.configuration import ConfigurationError, resolve_policy_paths, validate_config
from main import load_config


ROOT = Path(__file__).resolve().parents[1]


class ConfigurationTests(unittest.TestCase):
    def test_explicit_local_paths_resolve_relative_to_config_but_hub_ids_do_not(self):
        policy = {
            "model_name_or_path": "org/model",
            "adapter_name_or_path": "../outputs/adapter",
            "reference_adapter_name_or_path": "org/reference",
        }
        resolve_policy_paths(policy, ROOT / "config")
        self.assertEqual(policy["model_name_or_path"], "org/model")
        self.assertEqual(policy["adapter_name_or_path"], str(ROOT / "outputs/adapter"))
        self.assertEqual(policy["reference_adapter_name_or_path"], "org/reference")

    def test_grpo_templates_use_local_paths_and_require_an_explicit_teacher_endpoint(self):
        for path in (ROOT / "config").glob("grpo_*.json"):
            with self.subTest(config=path.name):
                config = load_config(path)
                self.assertEqual(config["sandbox"]["backend"], "docker")
                self.assertFalse(config["sandbox"].get("allow_unsafe_subprocess"))
                data = Path(config["dataset"]["algorithm_problem_dataset_path"])
                self.assertIn(ROOT / "data", data.parents)
                for key in ("adapter_name_or_path", "reference_adapter_name_or_path"):
                    self.assertIn(ROOT / "outputs", Path(config["policy"][key]).parents)
                if config["teacher"]["enabled"]:
                    with self.assertRaisesRegex(ConfigurationError, "teacher.api.base_url"):
                        validate_config(config, "train")
                    config["teacher"]["api"]["base_url"] = "https://teacher.invalid/v1"
                validate_config(config, "train")
