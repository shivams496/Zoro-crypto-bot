"""Train and evaluate a four-hour LSTM classifier on shared chronological splits."""
import argparse
import json
from pathlib import Path

import numpy as np

from zoro.artifacts import BINANCE_USDT, YAHOO_USD, LSTM_SCHEMA, write_manifest
from zoro.config import config
from zoro.lstm_model import FEATURES, SEQUENCE_LEN
from zoro.training_data import calendar_splits, describe_partition, load_training_data

HORIZON = config.LSTM_HORIZON


def make_sequences(feat: np.ndarray, close_raw: np.ndarray):
    """Anchor the label at the last input candle and keep both endpoints in the split."""
    rows = max(0, len(feat) - SEQUENCE_LEN - HORIZON + 1)
    anchor = SEQUENCE_LEN - 1
    samples = np.empty((rows, SEQUENCE_LEN, len(FEATURES)), dtype=np.float32)
    for i in range(rows):
        samples[i] = feat[i:i + SEQUENCE_LEN]
    targets = close_raw[anchor + HORIZON:anchor + HORIZON + rows] > close_raw[anchor:anchor + rows]
    return samples, targets.astype(np.float32)


def samples_by_coin(partition):
    samples = {
        symbol: make_sequences(frame[FEATURES].to_numpy(dtype=np.float32), frame["Close"].to_numpy())
        for symbol, frame in partition.items()
    }
    if any(len(y) == 0 for _, y in samples.values()):
        raise ValueError("Each coin and partition need at least 64 usable hourly candles")
    return samples


def pool(samples):
    return tuple(np.concatenate(values) for values in zip(*samples.values()))


def train(frames, sources, output_dir, epochs, seed, market_source="unknown"):
    import tensorflow as tf
    from sklearn.metrics import accuracy_score, balanced_accuracy_score
    from sklearn.preprocessing import MinMaxScaler

    tf.keras.utils.set_random_seed(seed)
    partitions = calendar_splits(frames, 0.70, 0.85)
    training, validation, test = map(samples_by_coin, partitions)
    scaler = MinMaxScaler().fit(
        np.concatenate([frame[FEATURES].to_numpy(dtype=np.float32) for frame in partitions[0].values()])
    )
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(SEQUENCE_LEN, len(FEATURES))),
        tf.keras.layers.Rescaling(scaler.scale_.tolist(), offset=scaler.min_.tolist(),
                                  name="training_minmax"),
        tf.keras.layers.LSTM(128, return_sequences=True),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.LSTM(64),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

    options = tf.data.Options()
    options.threading.private_threadpool_size = 2

    def dataset(values, shuffle=False):
        data = tf.data.Dataset.from_tensor_slices(values)
        if shuffle:
            data = data.shuffle(len(values[1]), seed=seed)
        return data.batch(128).with_options(options)

    train_data = pool(training)
    history = model.fit(
        dataset(train_data, shuffle=True), validation_data=dataset(pool(validation)), epochs=epochs, shuffle=False,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
        ], verbose=2,
    )
    baseline_label = int(train_data[1].mean() > 0.5)

    def metrics(values):
        x, y = values
        probabilities = np.concatenate([
            np.asarray(model(x[start:start + 256], training=False)).ravel()
            for start in range(0, len(y), 256)
        ])
        if not np.isfinite(probabilities).all():
            raise RuntimeError("LSTM produced non-finite predictions")
        predictions = probabilities > 0.5
        return {
            "samples": len(y), "up_fraction": float(y.mean()),
            "accuracy": accuracy_score(y, predictions),
            "balanced_accuracy": balanced_accuracy_score(y, predictions) if len(np.unique(y)) == 2 else None,
            "training_majority_accuracy": float(np.mean(y == baseline_label)),
        }

    report = {
        "seed": seed, "epochs_run": len(history.epoch),
        "selected_epoch": int(np.argmin(history.history["val_loss"])) + 1,
        "features": FEATURES, "sequence_hours": SEQUENCE_LEN, "horizon_hours": HORIZON,
        "training_majority_label": baseline_label, "source_files": sources,
        "partitions": dict(zip(("train", "validation", "test"), map(describe_partition, partitions))),
        "validation": metrics(pool(validation)), "test": metrics(pool(test)),
        "test_by_coin": {symbol: metrics(values) for symbol, values in test.items()},
    }
    artifact = output_dir / "lstm-hourly-v1.keras"
    model.save(artifact)
    write_manifest(artifact, LSTM_SCHEMA, market_source)
    (output_dir / "lstm-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Directory with one hourly OHLCV CSV per coin")
    parser.add_argument("--market-source", choices=(BINANCE_USDT, YAHOO_USD), help="Provider and quote for CSV inputs")
    parser.add_argument("--output-dir", type=Path, required=True, help="A new directory for this run")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.market_source and args.data_dir is None:
        parser.error("--market-source applies to CSV inputs")
    market_source = (args.market_source or "unknown") if args.data_dir else YAHOO_USD
    frames, sources = load_training_data(args.data_dir, period="180d")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    train(frames, sources, args.output_dir, args.epochs, args.seed, market_source)


if __name__ == "__main__":
    main()
