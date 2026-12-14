"""Quickstart example demonstrating DepthCore Python SDK."""

from __future__ import annotations

from pathlib import Path

from depthcore import (
    CameraIntrinsics,
    DepthEffects,
    DepthEstimator,
    DepthRefiner,
    PointCloudGenerator,
)


def main() -> None:
    image_path = Path("benchmarks/assets/nyu_sample_000.png")
    out_dir = Path("outputs/quickstart")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Run neural monocular depth estimation
    estimator = DepthEstimator(model="depth-anything-v2-small", device="auto")
    try:
        result = estimator.predict(image_path)
    finally:
        estimator.unload()

    result.save_depth(out_dir / "depth.npy")
    result.save_visualization(out_dir / "depth_inferno.png", colormap="inferno")

    # 2. Edge-aware spatial refinement
    refined = DepthRefiner.refine(
        result.depth,
        image=result.image,
        method="edge_aware",
        strength=0.5,
    )

    # 3. Approximate pinhole camera intrinsics (explicitly marked approximate)
    h, w = result.shape
    intrinsics = CameraIntrinsics.from_fov(width=w, height=h, fov_x_deg=60.0)

    # 4. Generate non-metric relative RGB point cloud
    cloud = PointCloudGenerator.from_depth(
        depth=refined,
        image=result.image,
        intrinsics=intrinsics,
        is_metric=result.is_metric,
        stride=2,
        voxel_size=None,
    )
    cloud.save(out_dir / "scene.ply")

    # 5. Depth-based visual effect
    bokeh = DepthEffects.background_blur(
        result.image,
        refined,
        focal_depth=0.25,
        direction=result.direction_convention,
    )
    from PIL import Image

    Image.fromarray(bokeh).save(out_dir / "bokeh.png")
    print(f"Saved depth, point cloud ({cloud.num_points} pts), and bokeh outputs to {out_dir}")


if __name__ == "__main__":
    main()
