import numpy as np
import matplotlib.pyplot as plt


def com_height(t):
    """
    Piecewise COM body height trajectory.

    Args:
        t: scalar or numpy array, time [s]

    Returns:
        h: scalar or numpy array, body height [m]
    """
    t = np.asarray(t)

    g = 9.81
    omega = np.pi / 0.3

    # Segment boundary times
    t0 = 0.0
    t1 = 0.3

    omega2 = 1.084 / 0.24
    t2 = t1 + (np.pi / 2.0) / omega2

    t3 = t2 + 2.0 * 1.084 / g

    # cos3 parameters
    A3 = 0.10827
    m3 = 0.50827
    phi3 = 1.27335
    T3 = (np.pi - phi3) / omega
    t4 = t3 + T3

    t5 = t4 + 0.3
    t6 = t5 + 1.0

    h = np.zeros_like(t, dtype=float)

    # 1. cos function 1
    mask = (t >= t0) & (t <= t1)
    h[mask] = 0.42 + 0.12 * np.cos(omega * t[mask])

    # 2. cos function 2
    mask = (t > t1) & (t <= t2)
    h[mask] = (
        0.3
        + 0.24 * (1.0 - np.cos(omega2 * (t[mask] - t1)))
    )

    # 3. ballistic quadratic phase
    mask = (t > t2) & (t <= t3)
    dt = t[mask] - t2
    h[mask] = 0.54 + 1.084 * dt - 0.5 * g * dt**2

    # 4. cos function 3
    mask = (t > t3) & (t <= t4)
    h[mask] = (
        m3
        + A3 * np.cos(omega * (t[mask] - t3) + phi3)
    )

    # 5. cos function 4
    mask = (t > t4) & (t <= t5)
    h[mask] = 0.47 - 0.07 * np.cos(omega * (t[mask] - t4))

    # 6. hold
    mask = (t > t5) & (t <= t6)
    h[mask] = 0.54

    return h


def main():
    g = 9.81
    omega = np.pi / 0.3
    omega2 = 1.084 / 0.24

    t1 = 0.3
    t2 = t1 + (np.pi / 2.0) / omega2
    t3 = t2 + 2.0 * 1.084 / g

    phi3 = 1.27335
    t4 = t3 + (np.pi - phi3) / omega
    t5 = t4 + 0.3
    t6 = t5 + 1.0

    t = np.linspace(0.0, t6, 2000)
    h = com_height(t)

    print("Segment boundary times:")
    print(f"t1 = {t1:.5f} s")
    print(f"t2 = {t2:.5f} s")
    print(f"t3 = {t3:.5f} s")
    print(f"t4 = {t4:.5f} s")
    print(f"t5 = {t5:.5f} s")
    print(f"t6 = {t6:.5f} s")

    plt.figure(figsize=(10, 5))
    plt.plot(t, h, linewidth=2)

    # Segment boundary markers
    for tx in [t1, t2, t3, t4, t5, t6]:
        plt.axvline(tx, linestyle="--", linewidth=0.8)

    # Reference height lines
    for hy in [0.3, 0.4, 0.54, 0.6]:
        plt.axhline(hy, linestyle=":", linewidth=0.8)

    plt.xlabel("Time [s]")
    plt.ylabel("Body height [m]")
    plt.title("Piecewise COM Body Height Trajectory")
    plt.grid(True)
    plt.tight_layout()

    plt.savefig("com_height_traj.png", dpi=200)
    print("Saved plot to com_height_traj.png")

    # plt.show()


if __name__ == "__main__":
    main()