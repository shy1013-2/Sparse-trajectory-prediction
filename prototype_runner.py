import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_TRAJECTORY_FILE = PROJECT_ROOT / "dataset" / "3Dscene1" / "test" / "3D_scene01_test01.txt"
DEFAULT_BACKBONE_MODEL = PROJECT_ROOT / "saved_models" / "lbebm3D_scene1.pt"
DEFAULT_SPARSE_DIRECT_MODEL = PROJECT_ROOT / "saved_models" / "sparse_direct_scene1_v2.pt"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "output" / "prototype_sparse_direct"


@dataclass(frozen=True)
class TrajectoryInfo:
    path: Path
    agent_ids: List[float]
    row_count: int
    frame_min: float
    frame_max: float
    point_counts: Dict[float, int]


@dataclass(frozen=True)
class PredictionConfig:
    trajectory_file: Path
    agent_id: float
    model_path: Path = DEFAULT_BACKBONE_MODEL
    sparse_direct_model_path: Path = DEFAULT_SPARSE_DIRECT_MODEL
    output_dir: Path = DEFAULT_OUTPUT_ROOT
    device: int = 0
    n_values: int = 20
    state_layers: int = 3
    lstm_layers: int = 1
    sparse_random_rate: float = 0.1
    sparse_burst_rate: float = 0.05
    sparse_min_burst: int = 2
    sparse_max_burst: int = 6
    sparse_eval_seed: int = 23
    viz_seed: int = 7
    max_frames_to_record: int = 120
    gif_fps: int = 4
    elev: float = 24.0
    azim: float = -58.0
    focus_range: float = 3.5
    headlight_steps: int = 4
    timeout_seconds: int = 1800


@dataclass(frozen=True)
class PredictionResult:
    output_dir: Path
    summary_path: Path
    gif_path: Optional[Path]
    summary: Dict[str, Any]
    command: List[str]
    stdout: str
    stderr: str


class PredictionError(RuntimeError):
    def __init__(
        self,
        message: str,
        command: Optional[List[str]] = None,
        stdout: str = "",
        stderr: str = "",
    ):
        super().__init__(message)
        self.command = command or []
        self.stdout = stdout
        self.stderr = stderr


def get_cuda_devices() -> List[str]:
    try:
        import torch
    except ImportError:
        return []

    if not torch.cuda.is_available():
        return []
    return [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]


def resolve_project_path(path_like: Path | str) -> Path:
    path = Path(path_like).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def format_agent_token(agent_id: float) -> str:
    agent_value = float(agent_id)
    if agent_value.is_integer():
        return str(int(agent_value))
    return str(agent_value).replace(".", "_")


def read_trajectory_info(path_like: Path | str) -> TrajectoryInfo:
    path = resolve_project_path(path_like)
    if not path.exists():
        raise FileNotFoundError(f"Trajectory file not found: {path}")

    agent_counts: Dict[float, int] = {}
    frame_min: Optional[float] = None
    frame_max: Optional[float] = None
    row_count = 0

    with path.open("r", encoding="utf-8") as file_obj:
        for line_number, line in enumerate(file_obj, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            if len(parts) < 5:
                raise ValueError(f"Line {line_number} must contain frame id x y z.")
            try:
                frame = float(parts[0])
                agent_id = float(parts[1])
                float(parts[2])
                float(parts[3])
                float(parts[4])
            except ValueError as exc:
                raise ValueError(f"Line {line_number} contains non-numeric trajectory data.") from exc

            row_count += 1
            agent_counts[agent_id] = agent_counts.get(agent_id, 0) + 1
            frame_min = frame if frame_min is None else min(frame_min, frame)
            frame_max = frame if frame_max is None else max(frame_max, frame)

    if row_count == 0:
        raise ValueError(f"Trajectory file is empty: {path}")

    return TrajectoryInfo(
        path=path,
        agent_ids=sorted(agent_counts.keys()),
        row_count=row_count,
        frame_min=frame_min if frame_min is not None else 0.0,
        frame_max=frame_max if frame_max is not None else 0.0,
        point_counts=agent_counts,
    )


def validate_config(config: PredictionConfig) -> PredictionConfig:
    trajectory_file = resolve_project_path(config.trajectory_file)
    model_path = resolve_project_path(config.model_path)
    sparse_direct_model_path = resolve_project_path(config.sparse_direct_model_path)
    output_dir = resolve_project_path(config.output_dir)

    missing = []
    if not trajectory_file.exists():
        missing.append(f"trajectory_file={trajectory_file}")
    if not model_path.exists():
        missing.append(f"model_path={model_path}")
    if not sparse_direct_model_path.exists():
        missing.append(f"sparse_direct_model_path={sparse_direct_model_path}")
    if missing:
        raise FileNotFoundError("Required file not found: " + "; ".join(missing))

    info = read_trajectory_info(trajectory_file)
    if float(config.agent_id) not in info.point_counts:
        available = ", ".join(format_agent_token(agent_id) for agent_id in info.agent_ids)
        raise ValueError(f"Agent {config.agent_id} not found in {trajectory_file}. Available agents: {available}")
    if config.sparse_min_burst > config.sparse_max_burst:
        raise ValueError("sparse_min_burst must be less than or equal to sparse_max_burst.")
    if config.max_frames_to_record < 1:
        raise ValueError("max_frames_to_record must be at least 1.")
    if config.n_values < 1:
        raise ValueError("n_values must be at least 1.")
    cuda_devices = get_cuda_devices()
    if not cuda_devices:
        raise RuntimeError("CUDA is not available in this Python environment. Sparse-Direct inference requires GPU.")
    if config.device < 0 or config.device >= len(cuda_devices):
        available = ", ".join(f"{index}: {name}" for index, name in enumerate(cuda_devices))
        raise ValueError(f"GPU device {config.device} is not available. Available GPU devices: {available}")

    return PredictionConfig(
        trajectory_file=trajectory_file,
        agent_id=float(config.agent_id),
        model_path=model_path,
        sparse_direct_model_path=sparse_direct_model_path,
        output_dir=output_dir,
        device=config.device,
        n_values=config.n_values,
        state_layers=config.state_layers,
        lstm_layers=config.lstm_layers,
        sparse_random_rate=config.sparse_random_rate,
        sparse_burst_rate=config.sparse_burst_rate,
        sparse_min_burst=config.sparse_min_burst,
        sparse_max_burst=config.sparse_max_burst,
        sparse_eval_seed=config.sparse_eval_seed,
        viz_seed=config.viz_seed,
        max_frames_to_record=config.max_frames_to_record,
        gif_fps=config.gif_fps,
        elev=config.elev,
        azim=config.azim,
        focus_range=config.focus_range,
        headlight_steps=config.headlight_steps,
        timeout_seconds=config.timeout_seconds,
    )


def build_sparse_direct_command(config: PredictionConfig) -> List[str]:
    config = validate_config(config)
    return [
        sys.executable,
        str(PROJECT_ROOT / "visualize_sparse_pipeline.py"),
        "--visualize_sparse_pipeline",
        "--sparse_direct_mode",
        "--trajectory_file",
        str(config.trajectory_file),
        "--agent_id",
        str(config.agent_id),
        "--model_path",
        str(config.model_path),
        "--sparse_direct_model_path",
        str(config.sparse_direct_model_path),
        "--viz_output_dir",
        str(config.output_dir),
        "--device",
        str(config.device),
        "--lstm_layers",
        str(config.lstm_layers),
        "--state_layers",
        str(config.state_layers),
        "--n_values",
        str(config.n_values),
        "--sparse_random_rate",
        str(config.sparse_random_rate),
        "--sparse_burst_rate",
        str(config.sparse_burst_rate),
        "--sparse_min_burst",
        str(config.sparse_min_burst),
        "--sparse_max_burst",
        str(config.sparse_max_burst),
        "--fixed_sparse_test",
        "true",
        "--sparse_eval_seed",
        str(config.sparse_eval_seed),
        "--viz_seed",
        str(config.viz_seed),
        "--max_frames_to_record",
        str(config.max_frames_to_record),
        "--gif_fps",
        str(config.gif_fps),
        "--elev",
        str(config.elev),
        "--azim",
        str(config.azim),
        "--focus_range",
        str(config.focus_range),
        "--headlight_steps",
        str(config.headlight_steps),
    ]


def run_sparse_direct_prediction(config: PredictionConfig) -> PredictionResult:
    config = validate_config(config)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    command = build_sparse_direct_command(config)

    try:
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            text=True,
            capture_output=True,
            timeout=config.timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise PredictionError(
            f"Prediction timed out after {config.timeout_seconds} seconds.",
            command=command,
            stdout=exc.stdout or "",
            stderr=exc.stderr or "",
        ) from exc

    if completed.returncode != 0:
        raise PredictionError(
            f"Prediction command failed with exit code {completed.returncode}.",
            command=command,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )

    agent_token = format_agent_token(config.agent_id)
    summary_path = config.output_dir / f"agent_{agent_token}_sparse_direct_summary.json"
    if not summary_path.exists():
        raise PredictionError(
            f"Prediction finished, but summary JSON was not found: {summary_path}",
            command=command,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )

    with summary_path.open("r", encoding="utf-8") as file_obj:
        summary = json.load(file_obj)

    gif_path = summary.get("gif_path")
    resolved_gif_path = resolve_project_path(gif_path) if gif_path else None
    return PredictionResult(
        output_dir=config.output_dir,
        summary_path=summary_path,
        gif_path=resolved_gif_path,
        summary=summary,
        command=command,
        stdout=completed.stdout,
        stderr=completed.stderr,
    )
