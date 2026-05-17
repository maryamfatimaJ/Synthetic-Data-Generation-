import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import layers, Model


# =========================================================
# PAGE CONFIG & THEME
# =========================================================
st.set_page_config(page_title="VAE Synthetic Data Generation", page_icon="", layout="wide")

st.markdown(
    """
    <style>
    .main { background-color: #0f172a; }
    .stMetric { background-color: #1e293b; padding: 15px; border-radius: 10px; border: 1px solid #334155; }
    div[data-testid="stExpander"] { border: 1px solid #38bdf8; }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# SESSION STATE
# =========================================================
def _init_state():
    defaults = {
        "vae_model": None,
        "decoder": None,
        "preprocessor": None,
        "history": None,
        "synthetic_df": None,
        "latent_dim": 8,
        # NEW: store per-column schema override selection from UI.
        "schema_overrides": {},
        # NEW: store generation/validation warnings for synthetic output tab.
        "synthetic_warnings": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


_init_state()


# =========================================================
# SCHEMA DETECTION
# =========================================================
def detect_schema(df: pd.DataFrame) -> dict:
    """
    Automatically split the dataset into:
    - continuous_float: float columns
    - integer_numeric: integer-valued numeric columns that should stay integers
    - binary: columns with only {0, 1}
    - categorical: object/category/string columns

    For the heart disease dataset, the integer-valued medical features
    are handled as integer_numeric so they are preserved as integers
    after decoding.
    """
    continuous_float = []
    integer_numeric = []
    binary = []
    categorical = []

    for col in df.columns:
        series = df[col].dropna()
        if series.empty:
            continue

        if pd.api.types.is_bool_dtype(series):
            binary.append(col)
            continue

        if pd.api.types.is_object_dtype(series) or pd.api.types.is_categorical_dtype(series):
            categorical.append(col)
            continue

        if pd.api.types.is_numeric_dtype(series):
            unique_values = set(series.unique())
            if unique_values.issubset({0, 1, 0.0, 1.0}):
                binary.append(col)
            elif pd.api.types.is_integer_dtype(series):
                integer_numeric.append(col)
            else:
                continuous_float.append(col)
        else:
            categorical.append(col)

    return {
        "continuous_float": continuous_float,
        "integer_numeric": integer_numeric,
        "binary": binary,
        "categorical": categorical,
    }


# =========================================================
# PREPROCESSOR
# =========================================================
class TabularPreprocessor:
    """
    Converts a mixed-type dataframe into the model input matrix.

    Encoding strategy:
    - continuous_float  -> per-column min-max scaling
    - integer_numeric    -> per-column min-max scaling; round after inverse
    - binary             -> pass through as 0/1 floats
    - categorical       -> one-hot per column
    """

    def __init__(self, schema: dict):
        self.schema = schema
        self.cont_stats = {}
        self.int_stats = {}
        self.cat_encoders = {}
        self.cat_sizes = {}
        self.column_slices = {}
        self.input_dim = 0
        self.original_columns = []

    @staticmethod
    def _scale_series(series: pd.Series) -> tuple[np.ndarray, float, float]:
        values = series.astype(float).to_numpy()
        min_value = float(np.min(values))
        max_value = float(np.max(values))
        span = max(max_value - min_value, 1e-8)
        scaled = (values - min_value) / span
        return scaled.astype(np.float32), min_value, max_value

    @staticmethod
    def _inverse_scale(values: np.ndarray, min_value: float, max_value: float) -> np.ndarray:
        span = max(max_value - min_value, 1e-8)
        return values * span + min_value

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        self.original_columns = list(df.columns)
        parts = []
        cursor = 0

        for col in self.schema["continuous_float"]:
            scaled, min_value, max_value = self._scale_series(df[col])
            self.cont_stats[col] = {"min": min_value, "max": max_value}
            parts.append(scaled.reshape(-1, 1))
            self.column_slices[col] = (cursor, cursor + 1)
            cursor += 1

        for col in self.schema["integer_numeric"]:
            scaled, min_value, max_value = self._scale_series(df[col])
            self.int_stats[col] = {
                "min": min_value,
                "max": max_value,
                "dtype": str(df[col].dtype),
            }
            parts.append(scaled.reshape(-1, 1))
            self.column_slices[col] = (cursor, cursor + 1)
            cursor += 1

        for col in self.schema["binary"]:
            values = df[col].astype(float).to_numpy(dtype=np.float32).reshape(-1, 1)
            parts.append(values)
            self.column_slices[col] = (cursor, cursor + 1)
            cursor += 1

        for col in self.schema["categorical"]:
            codes, uniques = pd.factorize(df[col].astype(str))
            self.cat_encoders[col] = {"classes": list(uniques)}
            self.cat_sizes[col] = len(uniques)
            one_hot = np.eye(len(uniques), dtype=np.float32)[codes]
            parts.append(one_hot)
            self.column_slices[col] = (cursor, cursor + len(uniques))
            cursor += len(uniques)

        if not parts:
            raise ValueError("No usable columns found after schema detection.")

        X = np.concatenate(parts, axis=1).astype(np.float32)
        self.input_dim = X.shape[1]
        return X

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        parts = []
        for col in self.schema["continuous_float"]:
            stats = self.cont_stats[col]
            span = max(stats["max"] - stats["min"], 1e-8)
            scaled = ((df[col].astype(float).to_numpy() - stats["min"]) / span).astype(np.float32)
            parts.append(scaled.reshape(-1, 1))

        for col in self.schema["integer_numeric"]:
            stats = self.int_stats[col]
            span = max(stats["max"] - stats["min"], 1e-8)
            scaled = ((df[col].astype(float).to_numpy() - stats["min"]) / span).astype(np.float32)
            parts.append(scaled.reshape(-1, 1))

        for col in self.schema["binary"]:
            parts.append(df[col].astype(float).to_numpy(dtype=np.float32).reshape(-1, 1))

        for col in self.schema["categorical"]:
            classes = self.cat_encoders[col]["classes"]
            mapping = {value: idx for idx, value in enumerate(classes)}
            codes = df[col].astype(str).map(mapping).fillna(0).astype(int).to_numpy()
            parts.append(np.eye(len(classes), dtype=np.float32)[codes])

        return np.concatenate(parts, axis=1).astype(np.float32)

    def inverse_transform(self, X: np.ndarray, categorical_temperature: float = 0.7) -> pd.DataFrame:
        result = {}
        cursor = 0

        for col in self.schema["continuous_float"]:
            # NEW: keep range-safe decoding for continuous values.
            scaled = np.clip(X[:, cursor], 0.0, 1.0)
            stats = self.cont_stats[col]
            decoded = self._inverse_scale(scaled, stats["min"], stats["max"])
            decoded = np.clip(decoded, stats["min"], stats["max"])
            result[col] = decoded.astype(np.float32)
            cursor += 1

        for col in self.schema["integer_numeric"]:
            # NEW: add small Gaussian noise before rounding for less deterministic integer collapse.
            scaled = np.clip(X[:, cursor], 0.0, 1.0)
            stats = self.int_stats[col]
            decoded = self._inverse_scale(scaled, stats["min"], stats["max"])
            noise_std = max((stats["max"] - stats["min"]) * 0.01, 1e-6)
            decoded = decoded + np.random.normal(loc=0.0, scale=noise_std, size=decoded.shape)
            decoded = np.rint(decoded)
            decoded = np.clip(decoded, stats["min"], stats["max"])
            result[col] = decoded.astype(int)
            cursor += 1

        for col in self.schema["binary"]:
            # NEW: probabilistic Bernoulli sampling for binary features.
            probs = np.clip(X[:, cursor], 0.0, 1.0)
            result[col] = np.random.binomial(1, probs).astype(int)
            cursor += 1

        for col in self.schema["categorical"]:
            # NEW: temperature-scaled probabilistic sampling for categorical features.
            size = self.cat_sizes[col]
            block = np.clip(X[:, cursor : cursor + size], 1e-8, 1.0)
            safe_temperature = max(float(categorical_temperature), 1e-6)
            scaled_probs = np.power(block, 1.0 / safe_temperature)
            scaled_probs = scaled_probs / np.sum(scaled_probs, axis=1, keepdims=True)
            idx = np.array([np.random.choice(size, p=row_probs) for row_probs in scaled_probs])
            classes = self.cat_encoders[col]["classes"]
            result[col] = np.array([classes[i] for i in idx])
            cursor += size

        ordered = {}
        for col in self.original_columns:
            if col in result:
                ordered[col] = result[col]
        return pd.DataFrame(ordered)


# =========================================================
# VAE BUILDING BLOCKS
# =========================================================
class KLAnnealingCallback(tf.keras.callbacks.Callback):
    def __init__(self, kl_weight_var: tf.Variable, total_epochs: int):
        super().__init__()
        self.kl_weight_var = kl_weight_var
        self.anneal_epochs = max(1, total_epochs // 2)

    def on_epoch_begin(self, epoch, logs=None):
        weight = float(min(1.0, epoch / self.anneal_epochs))
        self.kl_weight_var.assign(weight)


def build_vae(preprocessor: TabularPreprocessor, latent_dim: int):
    schema = preprocessor.schema
    input_dim = preprocessor.input_dim

    # NEW: dynamic model capacity for small input feature spaces.
    use_compact_architecture = input_dim < 20
    encoder_units = [64, 32] if use_compact_architecture else [256, 128, 64]
    decoder_units = [32, 64] if use_compact_architecture else [64, 128, 256]

    encoder_inputs = layers.Input(shape=(input_dim,), name="encoder_input")
    x = layers.Dense(encoder_units[0], activation="relu")(encoder_inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.15)(x)
    x = layers.Dense(encoder_units[1], activation="relu")(x)
    x = layers.BatchNormalization()(x)
    if not use_compact_architecture:
        x = layers.Dropout(0.10)(x)
        x = layers.Dense(encoder_units[2], activation="relu")(x)
        x = layers.BatchNormalization()(x)
    z_mean = layers.Dense(latent_dim, name="z_mean")(x)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)

    def sampling(args):
        z_mean, z_log_var = args
        epsilon = tf.random.normal(shape=tf.shape(z_mean))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon

    z = layers.Lambda(sampling, name="z")([z_mean, z_log_var])
    encoder = Model(encoder_inputs, [z_mean, z_log_var, z], name="encoder")

    decoder_inputs = layers.Input(shape=(latent_dim,), name="decoder_input")
    d = layers.Dense(decoder_units[0], activation="relu")(decoder_inputs)
    d = layers.BatchNormalization()(d)
    d = layers.Dropout(0.10)(d)
    d = layers.Dense(decoder_units[1], activation="relu")(d)
    d = layers.BatchNormalization()(d)
    if not use_compact_architecture:
        d = layers.Dropout(0.10)(d)
        d = layers.Dense(decoder_units[2], activation="relu")(d)
        d = layers.BatchNormalization()(d)

    outputs = []
    for _ in schema["continuous_float"]:
        outputs.append(layers.Dense(1, activation="linear")(d))
    for _ in schema["integer_numeric"]:
        outputs.append(layers.Dense(1, activation="linear")(d))
    for _ in schema["binary"]:
        outputs.append(layers.Dense(1, activation="sigmoid")(d))
    for col in schema["categorical"]:
        outputs.append(layers.Dense(preprocessor.cat_sizes[col], activation="softmax")(d))

    if not outputs:
        raise ValueError("Decoder has no outputs. Check schema detection.")

    decoder_output = outputs[0] if len(outputs) == 1 else layers.Concatenate(name="decoder_output")(outputs)
    decoder = Model(decoder_inputs, decoder_output, name="decoder")

    kl_weight = tf.Variable(0.0, trainable=False, dtype=tf.float32, name="kl_weight")

    class VAE(Model):
        def __init__(self, encoder, decoder, preprocessor, kl_weight):
            super().__init__()
            self.encoder = encoder
            self.decoder = decoder
            self.preprocessor = preprocessor
            self.kl_weight = kl_weight
            self.loss_tracker = tf.keras.metrics.Mean(name="loss")
            self.recon_tracker = tf.keras.metrics.Mean(name="recon_loss")
            self.kl_tracker = tf.keras.metrics.Mean(name="kl_loss")

        @property
        def metrics(self):
            return [self.loss_tracker, self.recon_tracker, self.kl_tracker]

        def _reconstruction_loss(self, x_true, x_pred):
            losses = []
            cursor = 0

            # NEW: column-group reconstruction weights for balanced optimization.
            weights = {
                "continuous": 1.0,
                "integer": 0.8,
                "binary": 1.2,
                "categorical": 1.5,
            }

            for _ in self.preprocessor.schema["continuous_float"]:
                mse = tf.reduce_mean(tf.square(x_true[:, cursor] - x_pred[:, cursor]))
                losses.append(weights["continuous"] * mse)
                cursor += 1

            for _ in self.preprocessor.schema["integer_numeric"]:
                mse = tf.reduce_mean(tf.square(x_true[:, cursor] - x_pred[:, cursor]))
                losses.append(weights["integer"] * mse)
                cursor += 1

            for _ in self.preprocessor.schema["binary"]:
                bce = tf.reduce_mean(
                    tf.keras.losses.binary_crossentropy(
                        x_true[:, cursor : cursor + 1],
                        x_pred[:, cursor : cursor + 1],
                    )
                )
                losses.append(weights["binary"] * bce)
                cursor += 1

            for col in self.preprocessor.schema["categorical"]:
                size = self.preprocessor.cat_sizes[col]
                cce = tf.reduce_mean(
                    tf.keras.losses.categorical_crossentropy(
                        x_true[:, cursor : cursor + size],
                        x_pred[:, cursor : cursor + size],
                    )
                )
                losses.append(weights["categorical"] * cce)
                cursor += size

            return tf.add_n(losses) if losses else tf.constant(0.0, dtype=tf.float32)

        def _compute_losses(self, data, training=False):
            z_mean, z_log_var, z = self.encoder(data, training=training)
            reconstruction = self.decoder(z, training=training)
            recon_loss = self._reconstruction_loss(data, reconstruction)
            kl_loss = -0.5 * tf.reduce_mean(
                tf.reduce_sum(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=1)
            )
            total_loss = recon_loss + self.kl_weight * kl_loss
            return total_loss, recon_loss, kl_loss

        def train_step(self, data):
            with tf.GradientTape() as tape:
                total_loss, recon_loss, kl_loss = self._compute_losses(data, training=True)

            gradients = tape.gradient(total_loss, self.trainable_variables)
            self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))
            self.loss_tracker.update_state(total_loss)
            self.recon_tracker.update_state(recon_loss)
            self.kl_tracker.update_state(kl_loss)
            return {
                "loss": self.loss_tracker.result(),
                "recon_loss": self.recon_tracker.result(),
                "kl_loss": self.kl_tracker.result(),
                "kl_weight": self.kl_weight,
            }

        def test_step(self, data):
            total_loss, recon_loss, kl_loss = self._compute_losses(data, training=False)
            self.loss_tracker.update_state(total_loss)
            self.recon_tracker.update_state(recon_loss)
            self.kl_tracker.update_state(kl_loss)
            return {
                "loss": self.loss_tracker.result(),
                "recon_loss": self.recon_tracker.result(),
                "kl_loss": self.kl_tracker.result(),
                "kl_weight": self.kl_weight,
            }

    vae = VAE(encoder, decoder, preprocessor, kl_weight)
    vae.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3))
    return vae, encoder, decoder, kl_weight


def generate_samples(decoder, preprocessor, latent_dim, n_samples, temperature: float = 1.0):
    # NEW: temperature-scaled latent sampling for diversity control.
    latent = np.random.normal(size=(n_samples, latent_dim)).astype(np.float32) * float(temperature)
    decoded = decoder.predict(latent, verbose=0)
    return preprocessor.inverse_transform(decoded)


# NEW: post-generation validation/sanitization to make outputs production-safer.
def validate_synthetic_data(df: pd.DataFrame, schema: dict, preprocessor: TabularPreprocessor) -> tuple[pd.DataFrame, list[str]]:
    validated = df.copy()
    warnings_list = []

    for col in schema["continuous_float"]:
        if col not in validated.columns or col not in preprocessor.cont_stats:
            continue
        stats = preprocessor.cont_stats[col]
        before = pd.to_numeric(validated[col], errors="coerce")
        after = before.clip(lower=stats["min"], upper=stats["max"])
        clipped_count = int(((before < stats["min"]) | (before > stats["max"])).fillna(False).sum())
        validated[col] = after
        if clipped_count > 0:
            warnings_list.append(f"Continuous column '{col}': clipped {clipped_count} values to training range.")

    for col in schema["integer_numeric"]:
        if col not in validated.columns or col not in preprocessor.int_stats:
            continue
        stats = preprocessor.int_stats[col]
        values = pd.to_numeric(validated[col], errors="coerce")
        values = values.round().clip(lower=stats["min"], upper=stats["max"])
        validated[col] = values.astype("Int64")

    for col in schema["binary"]:
        if col not in validated.columns:
            continue
        values = pd.to_numeric(validated[col], errors="coerce")
        validated[col] = values.round().clip(lower=0, upper=1).astype("Int64")

    for col in schema["categorical"]:
        if col not in validated.columns or col not in preprocessor.cat_encoders:
            continue
        valid_classes = [str(v) for v in preprocessor.cat_encoders[col]["classes"]]
        values_as_str = validated[col].astype(str)
        invalid_mask = ~values_as_str.isin(valid_classes)
        invalid_count = int(invalid_mask.sum())
        if invalid_count > 0:
            replacement = valid_classes[0] if valid_classes else "unknown"
            values_as_str.loc[invalid_mask] = replacement
            warnings_list.append(
                f"Categorical column '{col}': replaced {invalid_count} invalid values with '{replacement}'."
            )
        validated[col] = values_as_str

    # NEW: fill remaining missing values by feature type after all constraints are applied.
    missing_before = int(validated.isna().sum().sum())
    if missing_before > 0:
        for col in validated.columns:
            if validated[col].isna().any():
                if col in schema["continuous_float"] or col in schema["integer_numeric"]:
                    fill_value = validated[col].median()
                    fill_value = 0 if pd.isna(fill_value) else fill_value
                    validated[col] = validated[col].fillna(fill_value)
                else:
                    mode_series = validated[col].mode(dropna=True)
                    fill_value = mode_series.iloc[0] if not mode_series.empty else "unknown"
                    validated[col] = validated[col].fillna(fill_value)
        warnings_list.append(f"Filled {missing_before} missing values during synthetic validation.")

    for col in schema["integer_numeric"] + schema["binary"]:
        if col in validated.columns:
            validated[col] = pd.to_numeric(validated[col], errors="coerce").fillna(0).astype(int)

    return validated, warnings_list


def set_seed(seed: int = 42):
    np.random.seed(seed)
    tf.random.set_seed(seed)


# =========================================================
# VISUALIZATION HELPERS
# =========================================================
def plot_numeric_distributions(real_df: pd.DataFrame, synth_df: pd.DataFrame, numeric_columns: list[str]):
    columns = numeric_columns[:4]
    if not columns:
        return None
    fig, axes = plt.subplots(1, len(columns), figsize=(5 * len(columns), 4))
    if len(columns) == 1:
        axes = [axes]
    for ax, col in zip(axes, columns):
        sns.kdeplot(real_df[col].dropna(), ax=ax, label="Real", fill=True, alpha=0.25)
        sns.kdeplot(synth_df[col].dropna(), ax=ax, label="Synthetic", fill=True, alpha=0.25)
        ax.set_title(col)
        ax.legend()
    plt.tight_layout()
    return fig


def plot_discrete_distributions(real_df: pd.DataFrame, synth_df: pd.DataFrame, columns: list[str]):
    columns = columns[:4]
    if not columns:
        return None
    fig, axes = plt.subplots(1, len(columns), figsize=(5 * len(columns), 4))
    if len(columns) == 1:
        axes = [axes]
    for ax, col in zip(axes, columns):
        real_counts = real_df[col].astype(str).value_counts(normalize=True).sort_index()
        synth_counts = synth_df[col].astype(str).value_counts(normalize=True).reindex(real_counts.index, fill_value=0)
        x = np.arange(len(real_counts))
        ax.bar(x - 0.2, real_counts.values, 0.4, label="Real")
        ax.bar(x + 0.2, synth_counts.values, 0.4, label="Synthetic")
        ax.set_xticks(x)
        ax.set_xticklabels(real_counts.index, rotation=45, ha="right")
        ax.set_title(col)
        ax.legend()
    plt.tight_layout()
    return fig


def plot_correlation_heatmaps(real_df: pd.DataFrame, synth_df: pd.DataFrame):
    real_num = real_df.select_dtypes(include=[np.number])
    synth_num = synth_df.select_dtypes(include=[np.number])
    if real_num.empty or synth_num.empty:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    sns.heatmap(real_num.corr(), cmap="RdBu", center=0, ax=axes[0])
    axes[0].set_title("Real Correlation")
    sns.heatmap(synth_num.corr(), cmap="RdBu", center=0, ax=axes[1])
    axes[1].set_title("Synthetic Correlation")
    plt.tight_layout()
    return fig


# =========================================================
# STREAMLIT UI
# =========================================================
st.title("VAE Synthetic Data Generation")
st.sidebar.header("Hyperparameters")
latent_dim = st.sidebar.slider("Latent Space Size", 2, 32, 8)
epochs = st.sidebar.number_input("Epochs", min_value=20, max_value=500, value=80)
batch_size = st.sidebar.selectbox("Batch Size", [16, 32, 64, 128], index=1)
uploaded_file = st.sidebar.file_uploader("Upload Dataset (CSV)", type="csv")


if uploaded_file:
    raw_df = pd.read_csv(uploaded_file).dropna().reset_index(drop=True)
    # NEW: enforce minimum dataset size before training workflow proceeds.
    if raw_df.shape[0] < 100:
        st.error("Dataset has fewer than 100 rows. Please upload a larger CSV for stable VAE training.")
        st.stop()
    elif raw_df.shape[0] < 500:
        st.warning("Dataset has fewer than 500 rows. Training may be less stable; consider more data.")

    schema = detect_schema(raw_df)

    tab1, tab2, tab3 = st.tabs(["Data Profile", "Training", "Synthetic Output"])

    with tab1:
        st.subheader("Dataset Profile")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows", raw_df.shape[0])
        c2.metric("Features", raw_df.shape[1])
        c3.metric("Integer Features", len(schema["integer_numeric"]))
        c4.metric("Continuous Float", len(schema["continuous_float"]))
        st.dataframe(raw_df.head(10), use_container_width=True)

        with st.expander("Detected Schema"):
            st.write("**Continuous float columns:**", schema["continuous_float"] or "—")
            st.write("**Integer numeric columns:**", schema["integer_numeric"] or "—")
            st.write("**Binary columns:**", schema["binary"] or "—")
            st.write("**Categorical columns:**", schema["categorical"] or "—")

        # NEW: minimal schema override UI persisted in session_state.
        with st.expander("Override Schema"):
            override_options = ["auto", "continuous", "integer", "binary", "categorical"]
            if "schema_overrides" not in st.session_state:
                st.session_state.schema_overrides = {}
            for col in raw_df.columns:
                current_selection = st.session_state.schema_overrides.get(col, "auto")
                current_index = override_options.index(current_selection) if current_selection in override_options else 0
                selection = st.selectbox(
                    f"{col}",
                    override_options,
                    index=current_index,
                    key=f"schema_override_{col}",
                )
                st.session_state.schema_overrides[col] = selection

    with tab2:
        st.subheader("Model Training")

        if st.button("Train Model"):
            try:
                set_seed(42)
                preprocessor = TabularPreprocessor(schema)
                X = preprocessor.fit_transform(raw_df)
                batch_size_value = min(int(batch_size), len(X))
                vae, encoder, decoder, kl_weight = build_vae(preprocessor, latent_dim)

                callbacks = [
                    KLAnnealingCallback(kl_weight, int(epochs)),
                    tf.keras.callbacks.ReduceLROnPlateau(
                        monitor="val_loss",
                        patience=8,
                        factor=0.5,
                        min_lr=1e-5,
                        verbose=0,
                    ),
                    tf.keras.callbacks.TerminateOnNaN(),
                ]

                progress_bar = st.progress(0)
                status_text = st.empty()
                history_tracker = {
                    "loss": [],
                    "val_loss": [],
                    "recon_loss": [],
                    "val_recon_loss": [],
                    "kl_loss": [],
                    "val_kl_loss": [],
                    "kl_weight": [],
                    "lr": [],
                }

                class StreamlitProgress(tf.keras.callbacks.Callback):
                    def on_epoch_end(self, epoch, logs=None):
                        logs = logs or {}
                        history_tracker["loss"].append(float(logs.get("loss", np.nan)))
                        history_tracker["val_loss"].append(float(logs.get("val_loss", np.nan)))
                        history_tracker["recon_loss"].append(float(logs.get("recon_loss", np.nan)))
                        history_tracker["val_recon_loss"].append(float(logs.get("val_recon_loss", np.nan)))
                        history_tracker["kl_loss"].append(float(logs.get("kl_loss", np.nan)))
                        history_tracker["val_kl_loss"].append(float(logs.get("val_kl_loss", np.nan)))
                        history_tracker["kl_weight"].append(float(kl_weight.numpy()))
                        history_tracker["lr"].append(float(tf.keras.backend.get_value(self.model.optimizer.learning_rate)))
                        progress_bar.progress(int(((epoch + 1) / int(epochs)) * 100))
                        status_text.text(
                            f"Epoch {epoch + 1}/{int(epochs)} | loss={logs.get('loss', 0):.4f} | "
                            f"val_loss={logs.get('val_loss', 0):.4f} | kl_w={kl_weight.numpy():.3f}"
                        )

                vae.fit(
                    X,
                    epochs=int(epochs),
                    batch_size=batch_size_value,
                    validation_split=0.15,
                    shuffle=True,
                    verbose=0,
                    callbacks=callbacks + [StreamlitProgress()],
                )

                st.session_state.vae_model = vae
                st.session_state.decoder = decoder
                st.session_state.preprocessor = preprocessor
                st.session_state.history = history_tracker
                st.session_state.latent_dim = int(latent_dim)
                st.session_state.synthetic_df = None
                # NEW: clear old generation warnings after retraining.
                st.session_state.synthetic_warnings = []

                st.success("Training complete")
                history_df = pd.DataFrame(history_tracker)
                st.subheader("Training History")
                st.line_chart(history_df[["loss", "val_loss", "recon_loss", "val_recon_loss", "kl_loss", "val_kl_loss"]])
                st.subheader("KL Annealing and Learning Rate")
                st.line_chart(history_df[["kl_weight", "lr"]])

            except Exception as exc:
                st.error(f"Training failed: {exc}")
                st.exception(exc)

    with tab3:
        if st.session_state.decoder is None:
            st.info("Train the model in the Training tab first.")
        else:
            num_to_gen = st.slider("Samples to Generate", 10, 2000, 200)

            if st.button("Generate Synthetic Data"):
                try:
                    synth_df = generate_samples(
                        st.session_state.decoder,
                        st.session_state.preprocessor,
                        st.session_state.latent_dim,
                        int(num_to_gen),
                    )
                    # NEW: run validation layer after decoding.
                    validated_df, warnings_list = validate_synthetic_data(
                        synth_df,
                        schema,
                        st.session_state.preprocessor,
                    )
                    st.session_state.synthetic_df = validated_df
                    st.session_state.synthetic_warnings = warnings_list
                except Exception as exc:
                    st.error(f"Generation failed: {exc}")
                    st.exception(exc)

            if st.session_state.synthetic_df is not None:
                synth_df = st.session_state.synthetic_df
                # NEW: surface synthetic validation warnings to the user.
                for warning_message in st.session_state.get("synthetic_warnings", []):
                    st.warning(warning_message)

                st.subheader("Generated Samples")
                st.dataframe(synth_df.head(20), use_container_width=True)

                numeric_cols = schema["continuous_float"] + schema["integer_numeric"]
                discrete_cols = schema["binary"] + schema["categorical"]

                fig1 = plot_numeric_distributions(raw_df, synth_df, numeric_cols)
                if fig1 is not None:
                    st.subheader("KDE Comparison")
                    st.pyplot(fig1)

                fig2 = plot_discrete_distributions(raw_df, synth_df, discrete_cols)
                if fig2 is not None:
                    st.subheader("Real vs Synthetic Distributions")
                    st.pyplot(fig2)

                fig3 = plot_correlation_heatmaps(raw_df, synth_df)
                if fig3 is not None:
                    st.subheader("Correlation Heatmaps")
                    st.pyplot(fig3)

                csv_bytes = synth_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download Synthetic CSV",
                    data=csv_bytes,
                    file_name="synthetic_data.csv",
                    mime="text/csv",
                )
else:
    st.warning("Upload a CSV file in the sidebar to begin.")
