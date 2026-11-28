# fitline

Offline least-squares curve fitting from CSV, JSON or stdin `(x, y)` pairs. Supports `linear`, `poly` (any degree), `exp` (`a * exp(b*x)`), `log` (`a + b * ln(x)`), and `power` (`a * x^b`) models with `R²`, `RMSE`, `MAE`, model comparison and predictions. Zero dependencies.

## Install

```bash
pip install .
```

Or run without installing:

```bash
python3 -m fitline --help
```

## Usage

### Fit a model from CSV or stdin

```bash
printf "1,2.1\n2,3.9\n3,6.2\n4,7.8\n" | fitline fit --model linear
fitline fit data.csv --x-col temp --y-col pressure --model poly --degree 2
```

### Compare candidate models automatically

```bash
fitline compare data.csv --x-col x --y-col y
```

### Predict new values

```bash
fitline predict 5 10 --file data.csv --x-col x --y-col y --model exp
```

All commands support `--json`.

## Run tests

```bash
python3 -m unittest discover -s tests
```

## License

MIT
