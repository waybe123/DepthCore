# Camera Geometry & 3D Point Cloud Reconstruction

## Pinhole Camera Model

DepthCore models perspective cameras with a standard pinhole intrinsic matrix $K$:

$$
K = \begin{bmatrix}
f_x & 0 & c_x \\
0 & f_y & c_y \\
0 & 0 & 1
\end{bmatrix}
$$

where $(f_x, f_y)$ are focal lengths in pixels and $(c_x, c_y)$ is the principal point in pixels.

### 3D-to-2D Projection

Given a 3D point $(X, Y, Z)^T$ in camera coordinates ($Z > 0$):

$$
u = f_x \frac{X}{Z} + c_x, \qquad v = f_y \frac{Y}{Z} + c_y
$$

### 2D-to-3D Back-Projection

Given a pixel $(u, v)$ with depth $Z(u, v) > 0$:

$$
X = \frac{(u - c_x) Z}{f_x}, \qquad Y = \frac{(v - c_y) Z}{f_y}, \qquad Z = Z(u, v)
$$

## Resolution Scaling

When an image of size $(W, H)$ is resized to $(W', H')$, DepthCore scales intrinsics proportionally via `CameraIntrinsics.scale(new_width, new_height)`:

$$
f_x' = f_x \frac{W'}{W}, \quad f_y' = f_y \frac{H'}{H}, \quad c_x' = c_x \frac{W'}{W}, \quad c_y' = c_y \frac{H'}{H}
$$

## Metric vs. Relative Reconstruction Disclaimer

- **Calibrated Intrinsics + Metric Depth**: Produces metric 3D coordinates in meters (subject to model metric accuracy and calibration quality).
- **Approximate FOV Intrinsics (`CameraIntrinsics.from_fov`)**: Explicitly sets `is_approximate=True`. Physical scale and aspect measurements are not guaranteed.
- **Relative / Inverse Depth Models**: Outputs affine-invariant disparity or relative depth (`is_metric=False`). Point clouds reconstructed directly from relative depth capture qualitative 3D structure up to an unknown scale/shift and **must not** be interpreted as metric 3D reconstructions.
