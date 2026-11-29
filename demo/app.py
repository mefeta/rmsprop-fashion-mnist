"""Streamlit dashboard for the final project demonstration.

Run from the project root:   .venv/bin/streamlit run demo/app.py      (then open http://localhost:8501)

It loads only precomputed results (experiments/runs/, reproduction/runs/, results/) and the saved final model
(models/final_model.pt). Nothing is trained here, and configurations that were never run are not shown.
Sections marked "mathematical illustration" show formulas, not experimental data.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import torch  # noqa: E402

from src.analysis import load_metrics, load_runs  # noqa: E402
from src.data import CLASS_NAMES, load_raw, normalize  # noqa: E402
from src.model import FashionCNN, count_parameters  # noqa: E402

FIGURES = ROOT / "results" / "figures"
TABLES = ROOT / "results" / "tables"
MODEL_PATH = ROOT / "models" / "final_model.pt"
SEED_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
SECTIONS = ["A. Project overview", "B. RMSprop and β2", "C. Experiment explorer", "D. Results comparison",
            "E. Prediction demo", "F. Conclusions", "G. Reproduction (ResNet-18, CIFAR)"]

st.set_page_config(page_title="RMSprop β2 on Fashion-MNIST", layout="wide")


@st.cache_data
def runs_table() -> pd.DataFrame:
    df = load_runs()
    return df if df.empty else df[df["status"].isin(["completed", "diverged"])]


@st.cache_resource
def final_model():
    if not MODEL_PATH.exists():
        return None, None
    state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model = FashionCNN()
    model.load_state_dict(state["model"])
    return model.eval(), state["meta"]


@st.cache_data
def test_images():
    images, labels = load_raw(train=False, download=False)
    return images.numpy(), labels.numpy()


def show_figure(name: str, caption: str) -> None:
    path = FIGURES / f"{name}.png"
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(f"Figure {name} has not been generated yet (run `bash scripts/generate_results.sh`).")


def show_table(name: str) -> None:
    path = TABLES / f"{name}.csv"
    if path.exists():
        st.dataframe(pd.read_csv(path), hide_index=True, width="stretch")
    else:
        st.info(f"Table {name} has not been generated yet.")


# ----------------------------------------------------------------------------- sections
def overview() -> None:
    st.title("Investigating RMSprop Hyperparameter Convergence on Fashion-MNIST")
    st.markdown(
        "**Paper:** Naichen Shi, Dawei Li, Mingyi Hong, Ruoyu Sun. *RMSprop Converges with Proper Hyper-Parameter.* "
        "ICLR 2021. [OpenReview](https://openreview.net/forum?id=3UDSdyIcBDA) · "
        "[original code](https://github.com/soundsinteresting/RMSprop)\n\n"
        "**Objective:** (1) reproduce the paper's CIFAR-10 experiment with ResNet-18 (section G), and "
        "(2) additional analysis: a CIFAR-100 prediction (section G) and a study of how RMSprop's second-moment "
        "parameter β2 affects training on a new dataset, Fashion-MNIST, together with batch size and learning rate "
        "(sections B–F).\n\n"
        "**Datasets:** the paper used MNIST and CIFAR-10; we reproduce CIFAR-10 and add CIFAR-100 and Fashion-MNIST.")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Dataset")
        st.markdown("Fashion-MNIST: 28 × 28 grayscale clothing images in 10 classes. The official 60,000 "
                    "training images are split into 50,000 training and 10,000 validation images (stratified, "
                    "seed 0). The 10,000 official test images are used only after model selection.")
        show_figure("fig01_dataset_samples", "Random training images per class")
    with col2:
        st.subheader("Model")
        st.markdown("Small CNN: conv 3×3 (16) → ReLU → max-pool → conv 3×3 (32) → ReLU → max-pool → "
                    f"fully connected 1568→64 → ReLU → fully connected 64→10 (logits). "
                    f"**{count_parameters(FashionCNN()):,} parameters.** No dropout, batch norm or weight decay, "
                    "so only the optimizer settings change between runs.")
        show_figure("fig02_class_distribution", "Every class is equally frequent in every split")
        st.subheader("Experiment stages")
        show_table("table_coverage")


def rmsprop_section() -> None:
    st.title("RMSprop and the role of β2")
    st.latex(r"v_t = \beta_2\, v_{t-1} + (1-\beta_2)\, g_t^2, \qquad "
             r"x_{t+1} = x_t - \frac{\eta}{\sqrt{v_t} + \epsilon}\, g_t \qquad (v_0 = 0)")
    st.markdown("Each weight gets its own step size η / (√v + ε): weights with large recent gradients take "
                "smaller steps. **β2** decides how long the memory of past squared gradients is (about "
                "1/(1 − β2) updates). In PyTorch, β2 is called `alpha`. Adam with β1 = 0 is the same update with "
                "bias correction, v̂ = v / (1 − β2ᵗ). That is what the paper's code used.")
    st.warning("Mathematical illustration: the plots below are computed from the formulas, not from experiments.")
    beta2 = st.slider("β2", min_value=0.5, max_value=0.9995, value=0.99, step=0.0005, format="%.4f")
    k = np.arange(0, 3000)
    weights = (1 - beta2) * beta2 ** k
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"**Weight of a squared gradient that is k updates old** (memory ≈ {1 / (1 - beta2):,.0f} updates)")
        st.line_chart(pd.DataFrame({"k": k, "weight": weights}).set_index("k"), height=260)
    with col2:
        t = np.arange(1, 3000)
        ratio = 1 / np.sqrt(1 - beta2 ** t)
        st.markdown(f"**RMSprop step ÷ Adam(β1 = 0) step** (no bias correction; first step ≈ {ratio[0]:.1f}× larger)")
        st.line_chart(pd.DataFrame({"update t": t, "ratio": ratio}).set_index("update t"), height=260)


def explorer() -> None:
    st.title("Experiment explorer (recorded runs only)")
    df = runs_table()
    if df.empty:
        st.info("No finished runs yet.")
        return
    cols = st.columns(5)
    optimizer = cols[0].selectbox("optimizer", sorted(df["optimizer"].unique()))
    part = df[df["optimizer"] == optimizer]
    beta_values = sorted(part["beta2"].dropna().unique())
    beta2 = cols[1].selectbox("β2", beta_values, format_func=lambda v: f"{v:g}") if beta_values else None
    if beta2 is not None:
        part = part[part["beta2"] == beta2]
    batch = cols[2].selectbox("batch size", sorted(part["batch_size"].unique()))
    part = part[part["batch_size"] == batch]
    lr = cols[3].selectbox("learning rate", sorted(part["lr"].unique()), format_func=lambda v: f"{v:g}")
    part = part[part["lr"] == lr]
    combos = sorted({(s, int(e)) for s, e in zip(part["schedule"], part["epochs"])})
    schedule, epochs = cols[4].selectbox("schedule, epochs", combos, format_func=lambda c: f"{c[0]}, {c[1]}")
    part = part[(part["schedule"] == schedule) & (part["epochs"] == epochs)].sort_values("seed")
    st.caption(f"{len(part)} recorded run(s): " + ", ".join(part["run_id"]))
    metric = st.radio("curve", ["val_acc", "train_loss", "val_loss", "probe_loss", "probe_grad_norm"], horizontal=True)
    curves = {}
    for run_id, seed in zip(part["run_id"], part["seed"]):
        m = load_metrics(run_id)
        m = m[m["kind"] == "epoch"].set_index("epoch")[metric]
        curves[f"seed {int(seed)}"] = m
    if curves:
        st.line_chart(pd.DataFrame(curves), color=SEED_COLORS[:len(curves)], height=320)
    shown = ["seed", "status", "best_val_acc", "final_val_acc", "final_train_loss", "final_probe_grad_norm",
             "epochs_to_val_90", "unstable", "outcome", "train_time_s"]
    st.dataframe(part[[c for c in shown if c in part]], hide_index=True, width="stretch")
    done = part[part["status"] == "completed"]
    if len(done) > 1:
        st.markdown(f"**Best validation accuracy:** {100 * done['best_val_acc'].mean():.2f}% "
                    f"± {100 * done['best_val_acc'].std(ddof=1):.2f} (mean ± SD over {len(done)} seeds)")


def comparison() -> None:
    st.title("Results comparison")
    st.markdown("All numbers come from `results/tables/` (generated from the raw run records).")
    tabs = st.tabs(["β2 × batch size", "optimizers", "learning rate", "RMSprop vs Adam β1=0", "equal updates"])
    with tabs[0]:
        show_table("table_rmsprop_beta2_batch")
        show_figure("fig08_heatmap_batch_beta2", "Best validation accuracy, batch size × β2")
    with tabs[1]:
        show_table("table_optimizers_fixed_lr")
        show_figure("fig10_optimizer_comparison", "Optimizer comparison")
    with tabs[2]:
        show_table("table_lr_sweep")
        show_figure("fig09_heatmap_lr_beta2", "Learning rate × β2")
    with tabs[3]:
        show_table("table_rmsprop_vs_adam_b1zero")
        show_figure("fig16_early_transient", "Early training: RMSprop vs Adam with β1 = 0")
    with tabs[4]:
        show_table("table_equal_updates")
        show_figure("fig20_equal_updates", "Equal epochs vs equal updates")
    df = runs_table()
    if not df.empty:
        st.subheader("Stability outcomes (pre-registered categories)")
        st.dataframe(df.groupby("outcome").size().rename("runs").reset_index(), hide_index=True)


def prediction() -> None:
    st.title("Prediction demo (final model)")
    model, meta = final_model()
    if model is None:
        st.info("The final model is created by `python -m src.evaluate` after model selection.")
        return
    st.markdown(f"Model **{meta['run_id']}** ({meta['config_key']}), best epoch {meta['best_epoch']}: "
                f"validation accuracy {100 * meta['val_acc']:.2f}%, test accuracy {100 * meta['test_acc']:.2f}%.")
    images, labels = test_images()
    if "test_index" not in st.session_state:
        st.session_state.test_index = 0

    def pick_random_image() -> None:
        # Runs before the next rerun draws the widget; changing a widget's value after it is drawn is not allowed.
        st.session_state.test_index = int(np.random.default_rng().integers(len(images)))

    col_a, col_b = st.columns([3, 1])
    index = col_a.number_input("test image index (0–9,999)", 0, len(images) - 1, key="test_index")
    col_b.button("random image", on_click=pick_random_image)
    x = normalize(torch.from_numpy(images[index:index + 1]), meta["normalization"]["mean"], meta["normalization"]["std"])
    with torch.no_grad():
        probs = model(x).softmax(dim=1)[0].numpy()
    pred = int(probs.argmax())
    col1, col2 = st.columns([1, 2])
    with col1:
        st.image(images[index], caption=f"test image {index}", width=220, clamp=True)
        st.markdown(f"**True class:** {CLASS_NAMES[labels[index]]}  \n**Predicted:** {CLASS_NAMES[pred]} "
                    f"({100 * probs[pred]:.1f}%)  \n" + ("✅ correct" if pred == labels[index] else "❌ incorrect"))
    with col2:
        st.bar_chart(pd.DataFrame({"class": list(CLASS_NAMES), "probability": probs}).set_index("class"),
                     horizontal=True, height=320)
    show_figure("fig13_confusion_matrix", "Test-set confusion matrix of the final model")


def conclusions() -> None:
    st.title("Conclusions")
    path = ROOT / "docs" / "results_analysis.md"
    if path.exists():
        st.markdown(path.read_text())
    else:
        st.info("docs/results_analysis.md has not been written yet.")


def reproduction() -> None:
    st.title("Reproduction: ResNet-18 on CIFAR-10, and CIFAR-100")
    st.markdown("Trained on Colab in the setting of the paper's released code (Adam with β1 = 0, lr 1e-3/√epoch, "
                "BatchNorm in evaluation mode, 1000-way output), 20 epochs instead of 100. Raw records: "
                "`reproduction/runs/`; details: `reproduction/README.md`. Values are mean ± SD over seeds "
                "(number of seeds in brackets).")
    keys_path = ROOT / "results" / "summaries" / "reproduction_key_numbers.json"
    if keys_path.exists():
        keys = json.loads(keys_path.read_text())
        st.markdown(f"**CIFAR-100 prediction** (CIFAR-100 needs a larger β2): verdict with seed 0 only "
                    f"**{keys['repro-verdict-seed0']}**, with seed means **{keys['repro-verdict-mean']}**.")
    tabs = st.tabs(["Table 3 (epoch 10)", "Table 2 (final)", "thresholds", "CIFAR-100", "curves"])
    with tabs[0]:
        show_table("table_repro_table3")
    with tabs[1]:
        show_table("table_repro_table2")
        show_figure("fig21_repro_cifar10_vs_paper", "Ours after 20 epochs vs the paper's Table 2 after 100 epochs")
    with tabs[2]:
        show_table("table_repro_thresholds")
    with tabs[3]:
        show_table("table_repro_cifar100")
        show_figure("fig22_cifar100_vs_cifar10", "CIFAR-100 vs CIFAR-10, with each row's 90%-of-best cutoff")
    with tabs[4]:
        show_figure("fig23_repro_bs8_curves", "CIFAR-10, batch size 8: training accuracy per epoch")


PAGES = dict(zip(SECTIONS, [overview, rmsprop_section, explorer, comparison, prediction, conclusions, reproduction]))
choice = st.sidebar.radio("Section", SECTIONS, key="section")
st.sidebar.caption("Precomputed results only; nothing is trained during the demo.")
PAGES[choice]()
