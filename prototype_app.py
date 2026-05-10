import base64
import json
import shutil
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from prototype_runner import (
    DEFAULT_BACKBONE_MODEL,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_SPARSE_DIRECT_MODEL,
    DEFAULT_TRAJECTORY_FILE,
    PROJECT_ROOT,
    PredictionConfig,
    PredictionError,
    format_agent_token,
    get_cuda_devices,
    read_trajectory_info,
    run_sparse_direct_prediction,
)


st.set_page_config(
    page_title="Sparse-Direct v2 轨迹预测原型",
    layout="wide",
)


def project_relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path.resolve())


def load_preview(path: Path, max_rows: int = 200) -> pd.DataFrame:
    return pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        names=["frame", "agent_id", "x", "y", "z"],
        engine="python",
        nrows=max_rows,
    )


def save_uploaded_file(uploaded_file) -> Path:
    cache_key = f"{uploaded_file.name}:{uploaded_file.size}"
    cached = st.session_state.get("uploaded_trajectory")
    if cached and cached.get("key") == cache_key and Path(cached.get("path", "")).exists():
        return Path(cached["path"])

    upload_dir = PROJECT_ROOT / "output" / "prototype_uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(uploaded_file.name).name
    target = upload_dir / f"{int(time.time())}_{safe_name}"
    with target.open("wb") as file_obj:
        shutil.copyfileobj(uploaded_file, file_obj)
    st.session_state["uploaded_trajectory"] = {"key": cache_key, "path": str(target)}
    return target


def render_metric_cards(metrics):
    legacy = metrics.get("legacy_sparse_direct")
    sparse_direct = metrics.get("sparse_direct")
    col_a, col_b, col_c, col_d = st.columns(4)

    if sparse_direct:
        col_a.metric("Sparse-Direct v2 ADE", f"{sparse_direct.get('ade', 0.0):.4f}")
        col_b.metric("Sparse-Direct v2 FDE", f"{sparse_direct.get('fde', 0.0):.4f}")
    else:
        col_a.metric("Sparse-Direct v2 ADE", "N/A")
        col_b.metric("Sparse-Direct v2 FDE", "N/A")

    if legacy:
        col_c.metric("Legacy ADE", f"{legacy.get('ade', 0.0):.4f}")
        col_d.metric("Legacy FDE", f"{legacy.get('fde', 0.0):.4f}")
    else:
        col_c.metric("Legacy ADE", "N/A")
        col_d.metric("Legacy FDE", "N/A")


def build_metrics_table(metrics) -> pd.DataFrame:
    rows = []
    for name, values in metrics.items():
        if values is None:
            rows.append({"branch": name, "ADE": None, "FDE": None})
            continue
        rows.append(
            {
                "branch": name,
                "ADE": values.get("ade"),
                "FDE": values.get("fde"),
            }
        )
    return pd.DataFrame(rows)


def render_animated_gif(gif_path: Path, caption: str) -> None:
    gif_bytes = gif_path.read_bytes()
    encoded = base64.b64encode(gif_bytes).decode("ascii")
    st.markdown(
        f"""
        <figure style="margin: 0;">
          <img
            src="data:image/gif;base64,{encoded}"
            alt="{caption}"
            style="width: 100%; max-width: 1200px; border-radius: 6px;"
          />
          <figcaption style="color: #9ca3af; font-size: 0.9rem; margin-top: 0.4rem;">
            {caption}
          </figcaption>
        </figure>
        """,
        unsafe_allow_html=True,
    )
    st.download_button(
        "下载动态 GIF",
        data=gif_bytes,
        file_name=gif_path.name,
        mime="image/gif",
    )


st.title("Sparse-Direct v2 轨迹预测原型系统")
cuda_devices = get_cuda_devices()

with st.sidebar:
    st.header("参数设置")
    model_path_text = st.text_input("Backbone 权重", value=project_relative(DEFAULT_BACKBONE_MODEL))
    sparse_direct_model_text = st.text_input("Sparse-Direct v2 权重", value=project_relative(DEFAULT_SPARSE_DIRECT_MODEL))
    if cuda_devices:
        device = st.selectbox(
            "GPU device",
            list(range(len(cuda_devices))),
            format_func=lambda index: f"{index}: {cuda_devices[index]}",
        )
    else:
        st.error("当前 Python 环境未检测到 CUDA，Sparse-Direct 推理需要 GPU。")
        device = 0

    st.divider()
    n_values = st.slider("Best of N", min_value=1, max_value=100, value=20, step=1)
    max_frames_to_record = st.slider("GIF 最大帧数", min_value=10, max_value=300, value=120, step=10)
    gif_fps = st.slider("GIF FPS", min_value=1, max_value=12, value=4, step=1)

    st.divider()
    sparse_random_rate = st.slider("随机缺失率", min_value=0.0, max_value=0.9, value=0.1, step=0.05)
    sparse_burst_rate = st.slider("连续缺失触发率", min_value=0.0, max_value=0.9, value=0.05, step=0.05)
    burst_col_a, burst_col_b = st.columns(2)
    sparse_min_burst = burst_col_a.number_input("最小连续缺失", min_value=1, max_value=50, value=2, step=1)
    sparse_max_burst = burst_col_b.number_input("最大连续缺失", min_value=1, max_value=50, value=6, step=1)

    st.divider()
    seed_col_a, seed_col_b = st.columns(2)
    sparse_eval_seed = seed_col_a.number_input("稀疏种子", value=23, step=1)
    viz_seed = seed_col_b.number_input("预测种子", value=7, step=1)
    view_col_a, view_col_b = st.columns(2)
    elev = view_col_a.number_input("视角 elev", value=24.0, step=1.0)
    azim = view_col_b.number_input("视角 azim", value=-58.0, step=1.0)
    focus_range = st.number_input("动态视窗范围", min_value=0.5, value=3.5, step=0.5)
    headlight_steps = st.slider("未来高亮步数", min_value=1, max_value=12, value=4, step=1)

st.subheader("数据导入")
source_mode = st.radio("轨迹来源", ["使用样例数据", "上传轨迹文件"], horizontal=True)
uploaded_path = None

if source_mode == "上传轨迹文件":
    uploaded_file = st.file_uploader("上传 frame id x y z 文本", type=["txt", "csv"])
    if uploaded_file is not None:
        uploaded_path = save_uploaded_file(uploaded_file)
        trajectory_path = uploaded_path
    else:
        trajectory_path = DEFAULT_TRAJECTORY_FILE
else:
    trajectory_path_text = st.text_input("样例轨迹文件", value=project_relative(DEFAULT_TRAJECTORY_FILE))
    trajectory_path = Path(trajectory_path_text)
    if not trajectory_path.is_absolute():
        trajectory_path = PROJECT_ROOT / trajectory_path

try:
    trajectory_info = read_trajectory_info(trajectory_path)
except Exception as exc:
    st.error(str(exc))
    st.stop()

agent_options = trajectory_info.agent_ids
default_agent_index = agent_options.index(2.0) if 2.0 in agent_options else 0
agent_id = st.selectbox(
    "Agent ID",
    agent_options,
    index=default_agent_index,
    format_func=format_agent_token,
)

summary_a, summary_b, summary_c, summary_d = st.columns(4)
summary_a.metric("轨迹行数", trajectory_info.row_count)
summary_b.metric("Agent 数", len(trajectory_info.agent_ids))
summary_c.metric("当前 Agent 点数", trajectory_info.point_counts[float(agent_id)])
summary_d.metric("帧范围", f"{trajectory_info.frame_min:g} - {trajectory_info.frame_max:g}")

st.dataframe(load_preview(trajectory_info.path), use_container_width=True, hide_index=True)

run_col, path_col = st.columns([1, 3])
run_clicked = run_col.button("运行 Sparse-Direct v2 预测", type="primary", use_container_width=True)
path_col.caption(f"当前文件：{project_relative(trajectory_info.path)}")

if run_clicked:
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = DEFAULT_OUTPUT_ROOT / f"{trajectory_info.path.stem}_agent_{format_agent_token(float(agent_id))}_{timestamp}"
    config = PredictionConfig(
        trajectory_file=trajectory_info.path,
        agent_id=float(agent_id),
        model_path=Path(model_path_text),
        sparse_direct_model_path=Path(sparse_direct_model_text),
        output_dir=output_dir,
        device=int(device),
        n_values=int(n_values),
        sparse_random_rate=float(sparse_random_rate),
        sparse_burst_rate=float(sparse_burst_rate),
        sparse_min_burst=int(sparse_min_burst),
        sparse_max_burst=int(sparse_max_burst),
        sparse_eval_seed=int(sparse_eval_seed),
        viz_seed=int(viz_seed),
        max_frames_to_record=int(max_frames_to_record),
        gif_fps=int(gif_fps),
        elev=float(elev),
        azim=float(azim),
        focus_range=float(focus_range),
        headlight_steps=int(headlight_steps),
    )

    with st.spinner("正在运行稀疏轨迹直接预测..."):
        try:
            result = run_sparse_direct_prediction(config)
        except PredictionError as exc:
            st.error(str(exc))
            if exc.command:
                st.code(" ".join(exc.command), language="bash")
            if exc.stderr:
                st.text_area("stderr", exc.stderr, height=180)
            if exc.stdout:
                st.text_area("stdout", exc.stdout, height=180)
            st.stop()
        except Exception as exc:
            st.error(str(exc))
            st.stop()

    st.session_state["prediction_result"] = result

result = st.session_state.get("prediction_result")
if result:
    st.subheader("结果可视化")
    metrics = result.summary.get("metrics", {})
    render_metric_cards(metrics)

    missing_indices = result.summary.get("missing_indices", [])
    result_cols = st.columns(4)
    result_cols[0].metric("缺失点数", len(missing_indices))
    result_cols[1].metric("播放帧数", result.summary.get("playback_frames", 0))
    result_cols[2].metric("起始索引", result.summary.get("playback_start_index", 0))
    result_cols[3].metric("结束索引", result.summary.get("playback_end_index", 0))

    if metrics:
        st.dataframe(build_metrics_table(metrics), use_container_width=True, hide_index=True)

    if result.gif_path and result.gif_path.exists():
        render_animated_gif(result.gif_path, "Legacy Sparse Direct vs Sparse-Direct Causal v2")
    else:
        st.warning("未找到动态预测 GIF。")

    st.subheader("输出文件")
    st.code(str(result.output_dir), language="text")
    with st.expander("summary JSON"):
        st.json(result.summary)
    with st.expander("运行命令"):
        st.code(" ".join(result.command), language="bash")
    if result.stderr:
        with st.expander("stderr"):
            st.text(result.stderr)
    if result.stdout:
        with st.expander("stdout"):
            st.text(result.stdout)
