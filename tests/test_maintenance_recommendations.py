
import unittest

from backend.explainability.maintenance_recommendations import (
    generate_maintenance_recommendations,
)


class TestMaintenanceRecommendations(unittest.TestCase):

    def setUp(self):

        self.feature_names = [
            "num__Torque [Nm]",
            "num__Tool wear [min]",
            "num__Rotational speed [rpm]",
            "num__Air temperature [K]",
        ]

        self.shap_values = [
            5.21,
            1.05,
            0.93,
            -0.59,
        ]

    def test_positive_contributors_generate_recommendations(self):

        recommendations = generate_maintenance_recommendations(
            self.shap_values,
            self.feature_names,
            top_n=3,
        )

        self.assertEqual(len(recommendations), 3)

        self.assertEqual(
            recommendations[0]["feature"],
            "Torque [Nm]",
        )

    def test_negative_contributors_are_ignored(self):

        recommendations = generate_maintenance_recommendations(
            [-0.5, -1.2, -0.8, -0.3],
            self.feature_names,
        )

        self.assertEqual(len(recommendations), 1)

        self.assertIn("message", recommendations[0])

    def test_unknown_features_are_ignored(self):

        feature_names = [
            "num__Torque [Nm]",
            "num__Unknown Feature",
        ]

        shap_values = [2.5, 5.0]

        recommendations = generate_maintenance_recommendations(
            shap_values,
            feature_names,
        )

        self.assertEqual(len(recommendations), 1)

        self.assertEqual(
            recommendations[0]["feature"],
            "Torque [Nm]",
        )

    def test_mismatched_input_lengths_raise_error(self):

        with self.assertRaises(ValueError):

            generate_maintenance_recommendations(
                [1.5, 2.0],
                ["num__Torque [Nm]"],
            )

    def test_multiple_machine_rows_raise_error(self):

        with self.assertRaises(ValueError):

            generate_maintenance_recommendations(
                [[1.0, 2.0], [3.0, 4.0]],
                ["Torque [Nm]", "Tool wear [min]"],
            )

    def test_top_n_limits_recommendations(self):

        recommendations = generate_maintenance_recommendations(
            self.shap_values,
            self.feature_names,
            top_n=2,
        )

        self.assertEqual(len(recommendations), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
