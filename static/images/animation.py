# To create a looping GIF, we precompute one period of the wave equation with Mur's absorbing boundary conditions, and then animate it smoothly over that period.
# Adapted from the wave equation example in https://scipython.com/blog/the-two-dimensional-wave-equation/
# Create the GIF via Docker with the manim:
# docker run --rm -it --user="$(id -u):$(id -g)" -v "./static/images:/manim" manimcommunity/manim manim -ql --format=gif animation.py MurAbsorbingBoundary3D
import manim as mnm
import numpy as np


class WaveEqn2D:
    def __init__(self, nx=80, ny=80, c=0.2, h=1.0, dt=1.0, use_mur_abc=True):
        self.nx = nx
        self.ny = ny
        self.c = c
        self.h = h
        self.dt = dt
        self.use_mur_abc = use_mur_abc

        self.alpha = self.c * self.dt / self.h
        self.alpha2 = self.alpha ** 2

        # u[0] = next, u[1] = current, u[2] = previous
        self.u = np.zeros((3, ny, nx), dtype=np.float64)

    def update(self):
        u, nx, ny = self.u, self.nx, self.ny

        u[2] = u[1].copy()
        u[1] = u[0].copy()

        # interior update (5-point stencil)
        u[0, 1:ny-1, 1:nx-1] = self.alpha2 * (
            u[1, 0:ny-2, 1:nx-1]
            + u[1, 2:ny, 1:nx-1]
            + u[1, 1:ny-1, 0:nx-2]
            + u[1, 1:ny-1, 2:nx]
            - 4 * u[1, 1:ny-1, 1:nx-1]
        ) + 2 * u[1, 1:ny-1, 1:nx-1] - u[2, 1:ny-1, 1:nx-1]

        if self.use_mur_abc:
            kappa = (1 - self.alpha) / (1 + self.alpha)

            # top & bottom
            u[0, 0, 1:nx-1] = (
                u[1, 1, 1:nx-1]
                - kappa * (u[0, 1, 1:nx-1] - u[1, 0, 1:nx-1])
            )
            u[0, ny-1, 1:nx-1] = (
                u[1, ny-2, 1:nx-1]
                + kappa * (u[1, ny-1, 1:nx-1] - u[0, ny-2, 1:nx-1])
            )

            # left & right
            u[0, 1:ny-1, 0] = (
                u[1, 1:ny-1, 1]
                - kappa * (u[0, 1:ny-1, 1] - u[1, 1:ny-1, 0])
            )
            u[0, 1:ny-1, nx-1] = (
                u[1, 1:ny-1, nx-2]
                + kappa * (u[1, 1:ny-1, nx-1] - u[0, 1:ny-1, nx-2])
            )

            # corners
            u[0, 0, 0] = 0.5 * (u[0, 0, 1] + u[0, 1, 0])
            u[0, 0, nx-1] = 0.5 * (u[0, 0, nx-2] + u[0, 1, nx-1])
            u[0, ny-1, 0] = 0.5 * (u[0, ny-2, 0] + u[0, ny-1, 1])
            u[0, ny-1, nx-1] = 0.5 * (u[0, ny-2, nx-1] + u[0, ny-1, nx-2])
        else:
            u[0, 0, :] = 0
            u[0, ny-1, :] = 0
            u[0, :, 0] = 0
            u[0, :, nx-1] = 0


class MurAbsorbingBoundary3D(mnm.ThreeDScene):
    def construct(self):
        nx = ny = 80
        A = 80

        # Discrete drive period in simulation steps
        T_steps = 50
        freq = 2 * np.pi / T_steps   # sin(2π n / T_steps)

        # Physical wavelength λ = c * T (with h = 1)
        c = 0.2
        wavelength = c * T_steps
        half_extent = 2 * wavelength        # show ±2 λ
        span = 2 * half_extent              # total width = 4 λ

        z_scale = 0.02  # slightly reduced for visual stability

        sim = WaveEqn2D(nx=nx, ny=ny, c=c, h=1, dt=1, use_mur_abc=True)

        # --- Precompute steady-state over one period ---
        transient_periods = 5
        total_steps = transient_periods * T_steps + T_steps

        states = []
        for n in range(total_steps):
            phase = n % T_steps
            sim.u[0, ny // 2, nx // 2] = A * np.sin(freq * phase)
            sim.update()

            if n >= transient_periods * T_steps:
                states.append(sim.u[0].copy())

        # states[k] : k = 0 .. T_steps-1 (one period)
        phase_tracker = mnm.ValueTracker(0.0)  # runs 0 .. T_steps

        # Static camera to avoid rotation artifacts
        self.set_camera_orientation(phi=60 * mnm.DEGREES, theta=-45 * mnm.DEGREES, zoom=1.0)
        self.camera.frame_center = mnm.ORIGIN

        def surface_point(i, j):
            i_idx = int(i)
            j_idx = int(j)

            # map indices to physical coordinates over [-half_extent, half_extent]
            x = (i_idx / (nx - 1)) * span - half_extent
            y = (j_idx / (ny - 1)) * span - half_extent

            # time interpolation between precomputed states
            phase = phase_tracker.get_value()          # continuous 0..T_steps
            base = np.floor(phase)
            k0 = int(base) % T_steps
            k1 = (k0 + 1) % T_steps
            alpha = phase - base

            z0 = states[k0][j_idx, i_idx]
            z1 = states[k1][j_idx, i_idx]
            z = z_scale * ((1 - alpha) * z0 + alpha * z1)

            return np.array([x, y, z])

        surface = mnm.always_redraw(
            lambda: mnm.Surface(
                surface_point,
                u_range=[0, nx - 1],
                v_range=[0, ny - 1],
                resolution=(nx, ny),
                color=mnm.WHITE,
            ).set_style(
                fill_opacity=0.0,   # no fill
                stroke_opacity=1.0, # full wireframe
                stroke_width=0.6,
            )
        )

        self.add(surface)

        # One smooth period for a looping GIF
        duration = 4.0  # seconds
        self.play(
            phase_tracker.animate.set_value(T_steps),
            run_time=duration,
            rate_func=mnm.linear,
        )

        # brief wait to flush last frame (Manim quirk)
        self.wait(1e-6)