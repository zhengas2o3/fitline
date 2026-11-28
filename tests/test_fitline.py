import io
import json
import math
import os
import tempfile
import unittest
from contextlib import redirect_stdout

from fitline.cli import main
from fitline.core import FitError, compare_models, fit_curve


class TestFitLine(unittest.TestCase):
    def test_linear_and_poly(self) -> None:
        pts = [(x, 3.0 * x + 2.0) for x in range(1, 6)]
        res = fit_curve(pts, "linear")
        self.assertAlmostEqual(res.params["slope"], 3.0, places=6)
        self.assertAlmostEqual(res.params["intercept"], 2.0, places=6)
        self.assertAlmostEqual(res.r_squared, 1.0, places=6)
        self.assertAlmostEqual(res.predict(10.0), 32.0, places=6)

        qpts = [(x, 2.0 * x * x - x + 5.0) for x in (-2, -1, 0, 1, 2, 3)]
        qres = fit_curve(qpts, "poly", degree=2)
        self.assertAlmostEqual(qres.params["c2"], 2.0, places=6)
        self.assertAlmostEqual(qres.params["c1"], -1.0, places=6)
        self.assertAlmostEqual(qres.params["c0"], 5.0, places=6)

    def test_exp_log_and_power(self) -> None:
        epts = [(x, 2.5 * math.exp(0.4 * x)) for x in (0, 1, 2, 3, 4)]
        eres = fit_curve(epts, "exp")
        self.assertAlmostEqual(eres.params["a"], 2.5, places=5)
        self.assertAlmostEqual(eres.params["b"], 0.4, places=5)

        ppts = [(x, 4.0 * (x**1.5)) for x in (1, 2, 3, 4, 5)]
        pres = fit_curve(ppts, "power")
        self.assertAlmostEqual(pres.params["a"], 4.0, places=5)
        self.assertAlmostEqual(pres.params["b"], 1.5, places=5)

        ranked = compare_models(ppts)
        self.assertEqual(ranked[0].model, "power")

    def test_domain_errors(self) -> None:
        with self.assertRaises(FitError):
            fit_curve([(0, 1), (1, 2)], "log")
        with self.assertRaises(FitError):
            fit_curve([(1, -1), (2, 2)], "exp")

    def test_cli_json_csv(self) -> None:
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8") as tmp:
            tmp.write("x,y\n1,5\n2,8\n3,11\n4,14\n")
            path = tmp.name
        try:
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = main(["--json", "predict", "5", "--file", path, "--x-col", "x", "--y-col", "y"])
            self.assertEqual(code, 0)
            data = json.loads(buf.getvalue())
            self.assertAlmostEqual(data["predictions"][0]["y_pred"], 17.0, places=5)
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
